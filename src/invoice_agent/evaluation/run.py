"""Run the proof-of-concept evaluation on the synthetic labeled dataset.

Compares the agentic pipeline (extractor + agent + 3-way match + routing) against a rule-based
RPA baseline and a manual status-quo cycle-time assumption. Writes JSON + Markdown to reports/.

    python -m invoice_agent.evaluation.run --n 400 --seed 7 --out reports
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from invoice_agent.agent import build_agent
from invoice_agent.config import Settings
from invoice_agent.evaluation.baseline import RPABaseline
from invoice_agent.evaluation.metrics import (
    FIELDS,
    CycleTimeModel,
    field_matches,
    routing_metrics,
    summarize_cycle,
)
from invoice_agent.extraction import build_extractor
from invoice_agent.models import ExtractionResult, InvoiceStatus, Route
from invoice_agent.pipeline import InvoiceProcessor
from invoice_agent.synthetic.generator import Dataset, build_erp, generate_dataset


def _field_accuracy(pairs: list[tuple[ExtractionResult | None, Any]]) -> dict[str, Any]:
    per_field: dict[str, list[bool]] = {f: [] for f in FIELDS}
    for ext, truth in pairs:
        if ext is None:
            for f in FIELDS:
                per_field[f].append(False)
            continue
        for f, ok in field_matches(ext.invoice, truth).items():
            per_field[f].append(ok)
    acc = {f: round(sum(v) / len(v), 4) for f, v in per_field.items() if v}
    all_vals = [x for v in per_field.values() for x in v]
    return {"overall": round(sum(all_vals) / len(all_vals), 4), "per_field": acc}


def _system_summary(
    ds: Dataset,
    extractions: list[ExtractionResult | None],
    review: list[bool],
    cycle_kind_review: str,
    cycle_model: CycleTimeModel,
    seed: int,
) -> dict[str, Any]:
    n = len(ds.invoices)
    expected = [i.expected_needs_review for i in ds.invoices]
    touchless = n - sum(review)
    false_auto = [
        i.id for i, r in zip(ds.invoices, review, strict=True) if i.expected_needs_review and not r
    ]
    wrong_amount_auto = [
        i.id
        for i, r, e in zip(ds.invoices, review, extractions, strict=True)
        if not r and (e is None or e.invoice.total != i.truth.total)
    ]
    per_scenario: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "routed_to_review": 0})
    for inv, r in zip(ds.invoices, review, strict=True):
        per_scenario[inv.scenario]["n"] += 1
        per_scenario[inv.scenario]["routed_to_review"] += int(r)
    times = []
    for idx, r in enumerate(review):
        rng = random.Random(seed * 100_003 + idx)  # common random numbers across systems
        times.append(cycle_model.sample(cycle_kind_review if r else "touchless", rng))
    return {
        "field_accuracy": _field_accuracy(
            list(zip(extractions, [i.truth for i in ds.invoices], strict=True))
        ),
        "touchless_rate": round(touchless / n, 4),
        "touchless_count": touchless,
        "exception_routing": routing_metrics(expected, review),
        "false_auto_approvals": len(false_auto),
        "false_auto_approval_ids": false_auto,
        "auto_approved_with_wrong_total": len(wrong_amount_auto),
        "auto_approved_with_wrong_total_ids": wrong_amount_auto,
        "per_scenario": dict(sorted(per_scenario.items())),
        "cycle_time": summarize_cycle(times),
    }


def evaluate(n: int = 400, seed: int = 7, settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or Settings(_env_file=None, extractor_mode="offline", agent_mode="policy")
    ds = generate_dataset(n, seed)
    cycle_model = CycleTimeModel()

    # --- agentic pipeline ----------------------------------------------------------------
    processor = InvoiceProcessor(
        build_extractor(settings), build_erp(ds), build_agent(settings), settings
    )
    agent_ext: list[ExtractionResult | None] = []
    agent_review: list[bool] = []
    code_hits: Counter[str] = Counter()
    code_totals: Counter[str] = Counter()
    by_layout: dict[str, list[tuple[ExtractionResult | None, Any]]] = defaultdict(list)
    by_noise: dict[str, list[tuple[ExtractionResult | None, Any]]] = defaultdict(list)
    tool_calls = 0
    sample_reasons: list[dict[str, str]] = []
    for inv in ds.invoices:
        rec = processor.process(inv.document.encode(), "text/plain", inv.id, invoice_id=inv.id)
        agent_ext.append(rec.extraction)
        is_review = rec.status != InvoiceStatus.AUTO_APPROVED
        agent_review.append(is_review)
        tool_calls += len(rec.tool_calls)
        by_layout[inv.layout].append((rec.extraction, inv.truth))
        by_noise[inv.ocr_noise].append((rec.extraction, inv.truth))
        got = {c.value for c in (rec.decision.exception_codes if rec.decision else [])}
        for code in inv.expected_codes:
            code_totals[code.value] += 1
            code_hits[code.value] += int(code.value in got)
        if (
            is_review
            and rec.decision
            and len(sample_reasons) < 8
            and inv.scenario not in {s["scenario"] for s in sample_reasons}
        ):
            sample_reasons.append(
                {"id": inv.id, "scenario": inv.scenario, "reason": rec.decision.reason}
            )

    agent_summary = _system_summary(ds, agent_ext, agent_review, "review", cycle_model, seed)
    agent_summary["exception_code_recall"] = {
        c: round(code_hits[c] / code_totals[c], 4) for c in sorted(code_totals)
    }
    agent_summary["field_accuracy_by_layout"] = {
        k: _field_accuracy(v)["overall"] for k, v in sorted(by_layout.items())
    }
    agent_summary["field_accuracy_by_ocr_noise"] = {
        k: _field_accuracy(v)["overall"] for k, v in sorted(by_noise.items())
    }
    agent_summary["avg_tool_calls_per_invoice"] = round(tool_calls / len(ds.invoices), 2)
    agent_summary["sample_review_reasons"] = sample_reasons

    # --- RPA baseline ---------------------------------------------------------------------
    rpa = RPABaseline(build_erp(ds), settings.high_value_threshold)
    rpa_ext: list[ExtractionResult | None] = []
    rpa_review: list[bool] = []
    for inv in ds.invoices:
        ext = rpa.extract(inv.document)
        rpa_ext.append(ext)
        rpa_review.append(rpa.decide(inv.id, ext).route == Route.HUMAN_REVIEW)
    rpa_summary = _system_summary(ds, rpa_ext, rpa_review, "review_unexplained", cycle_model, seed)

    # --- manual status quo (assumption only) ---------------------------------------------
    manual_times = [
        cycle_model.sample("manual", random.Random(seed * 100_003 + i))
        for i in range(len(ds.invoices))
    ]

    scen = Counter(i.scenario for i in ds.invoices)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": "SYNTHETIC - generated by invoice_agent.synthetic.generator; not real invoices",
        "n_invoices": len(ds.invoices),
        "seed": seed,
        "expected_needs_review": sum(i.expected_needs_review for i in ds.invoices),
        "scenario_counts": dict(sorted(scen.items())),
        "ocr_noise_counts": dict(sorted(Counter(i.ocr_noise for i in ds.invoices).items())),
        "layout_counts": dict(sorted(Counter(i.layout for i in ds.invoices).items())),
        "config": {
            "extractor": processor.extractor.name,
            "agent": processor.agent.name,
            "price_tolerance_pct": str(settings.price_tolerance_pct),
            "price_tolerance_abs": str(settings.price_tolerance_abs),
            "qty_tolerance_pct": str(settings.qty_tolerance_pct),
            "high_value_threshold": str(settings.high_value_threshold),
            "min_extraction_confidence": settings.min_extraction_confidence,
        },
        "systems": {
            "agentic_pipeline": agent_summary,
            "rpa_baseline": rpa_summary,
            "manual_status_quo": {"cycle_time": summarize_cycle(manual_times)},
        },
        "cycle_time_assumptions": CycleTimeModel.__doc__,
    }


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render_markdown(r: dict[str, Any]) -> str:
    a = r["systems"]["agentic_pipeline"]
    b = r["systems"]["rpa_baseline"]
    m = r["systems"]["manual_status_quo"]
    ar, br = a["exception_routing"], b["exception_routing"]
    lines = [
        "# Evaluation report (SYNTHETIC DATA)",
        "",
        f"> {r['data']}. n={r['n_invoices']}, seed={r['seed']}, generated {r['generated_at']}.",
        f"> Extractor: `{r['config']['extractor']}`, agent: `{r['config']['agent']}`.",
        "> Numbers describe this synthetic benchmark only; they are not production results.",
        "",
        "## Headline",
        "",
        "| Metric | Agentic pipeline | RPA baseline |",
        "|---|---|---|",
        f"| Field accuracy (all fields) | {_pct(a['field_accuracy']['overall'])} | "
        f"{_pct(b['field_accuracy']['overall'])} |",
        f"| Touchless rate | {_pct(a['touchless_rate'])} | {_pct(b['touchless_rate'])} |",
        f"| Exception routing precision | {_pct(ar['precision'])} | {_pct(br['precision'])} |",
        f"| Exception routing recall | {_pct(ar['recall'])} | {_pct(br['recall'])} |",
        f"| False auto-approvals (needed review) | {a['false_auto_approvals']} | "
        f"{b['false_auto_approvals']} |",
        f"| Auto-approved with wrong total | {a['auto_approved_with_wrong_total']} | "
        f"{b['auto_approved_with_wrong_total']} |",
        f"| Simulated cycle time, mean (days) | {a['cycle_time']['mean_days']} | "
        f"{b['cycle_time']['mean_days']} |",
        f"| Simulated cycle time, p90 (days) | {a['cycle_time']['p90_days']} | "
        f"{b['cycle_time']['p90_days']} |",
        "",
        f"Manual status quo (assumed, not measured): mean {m['cycle_time']['mean_days']} days, "
        f"p90 {m['cycle_time']['p90_days']} days.",
        "",
        f"Dataset: {r['expected_needs_review']} of {r['n_invoices']} invoices should go to a "
        "human (injected exceptions or high value).",
        "",
        "## Field accuracy per field (agentic pipeline vs RPA)",
        "",
        "| Field | Agentic | RPA |",
        "|---|---|---|",
    ]
    for f, v in a["field_accuracy"]["per_field"].items():
        lines.append(f"| {f} | {_pct(v)} | {_pct(b['field_accuracy']['per_field'][f])} |")
    lines += [
        "",
        "Agentic field accuracy by layout: "
        + ", ".join(f"{k}={_pct(v)}" for k, v in a["field_accuracy_by_layout"].items()),
        "",
        "Agentic field accuracy by OCR noise: "
        + ", ".join(f"{k}={_pct(v)}" for k, v in a["field_accuracy_by_ocr_noise"].items()),
        "",
        "## Routing by scenario (share sent to human review)",
        "",
        "| Scenario | n | Agentic | RPA |",
        "|---|---|---|---|",
    ]
    for s, v in a["per_scenario"].items():
        bv = b["per_scenario"][s]
        lines.append(
            f"| {s} | {v['n']} | {_pct(v['routed_to_review'] / v['n'])} | "
            f"{_pct(bv['routed_to_review'] / bv['n'])} |"
        )
    lines += [
        "",
        "## Exception-code recall (agentic pipeline)",
        "",
        "| Code | Recall |",
        "|---|---|",
    ]
    for c, v in a["exception_code_recall"].items():
        lines.append(f"| {c} | {_pct(v)} |")
    lines += ["", "## Sample human-review reasons", ""]
    for s in a["sample_review_reasons"]:
        lines.append(f"- **{s['id']}** ({s['scenario']}): {s['reason']}")
    lines += [
        "",
        "## Cycle-time model assumptions",
        "",
        "```",
        r["cycle_time_assumptions"].strip(),
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the synthetic invoice-to-pay evaluation.")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--agent", choices=["policy", "llm"], default="policy")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    settings = Settings(extractor_mode="offline", agent_mode=args.agent)
    results = evaluate(args.n, args.seed, settings)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval_results.json").write_text(json.dumps(results, indent=2, default=str))
    (args.out / "eval_report.md").write_text(render_markdown(results))
    a = results["systems"]["agentic_pipeline"]
    b = results["systems"]["rpa_baseline"]
    print(
        json.dumps(
            {
                "agentic": {
                    "field_accuracy": a["field_accuracy"]["overall"],
                    "touchless_rate": a["touchless_rate"],
                    "routing": a["exception_routing"],
                    "false_auto_approvals": a["false_auto_approvals"],
                    "cycle_time": a["cycle_time"],
                },
                "rpa": {
                    "field_accuracy": b["field_accuracy"]["overall"],
                    "touchless_rate": b["touchless_rate"],
                    "routing": b["exception_routing"],
                    "false_auto_approvals": b["false_auto_approvals"],
                    "cycle_time": b["cycle_time"],
                },
                "manual_cycle_time": results["systems"]["manual_status_quo"]["cycle_time"],
            },
            indent=2,
        )
    )
    print(f"wrote {args.out / 'eval_results.json'} and {args.out / 'eval_report.md'}")


if __name__ == "__main__":
    main()
