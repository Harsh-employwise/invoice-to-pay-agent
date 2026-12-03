from __future__ import annotations

import json
from decimal import Decimal

from invoice_agent.evaluation.baseline import RPABaseline
from invoice_agent.evaluation.metrics import field_matches, routing_metrics, summarize_cycle
from invoice_agent.evaluation.run import evaluate, main, render_markdown
from invoice_agent.extraction import OfflineExtractor
from invoice_agent.models import Route
from invoice_agent.synthetic.generator import SCENARIOS, build_erp, generate_dataset


def test_generator_is_deterministic():
    a = generate_dataset(60, seed=3)
    b = generate_dataset(60, seed=3)
    c = generate_dataset(60, seed=4)
    assert a.model_dump_json() == b.model_dump_json()
    assert a.model_dump_json() != c.model_dump_json()


def test_generator_labels_are_consistent():
    ds = generate_dataset(400, seed=7)
    assert len(ds.invoices) == 400
    seen = {i.scenario for i in ds.invoices}
    assert seen == set(SCENARIOS)
    for inv in ds.invoices:
        assert inv.expected_needs_review == bool(inv.expected_codes)
        if inv.scenario in {"clean", "within_tolerance"}:
            assert not inv.expected_needs_review
        if inv.scenario == "duplicate":
            assert inv.duplicate_of is not None
        t = inv.truth
        assert t.subtotal + t.tax == t.total
    assert {i.ocr_noise for i in ds.invoices} == {"none", "recoverable", "unrecoverable"}


def test_clean_noise_free_documents_extract_exactly():
    ds = generate_dataset(120, seed=11)
    x = OfflineExtractor()
    for inv in ds.invoices:
        if inv.ocr_noise != "none":
            continue
        ext = x.extract(inv.document.encode())
        m = field_matches(ext.invoice, inv.truth)
        if inv.layout == "C":
            m.pop("vendor_id")  # layout C prints only the vendor name
        assert all(m.values()), (inv.id, m)


def test_rpa_baseline_only_reads_its_template():
    ds = generate_dataset(80, seed=5)
    rpa = RPABaseline(build_erp(ds), Decimal("25000"))
    for inv in ds.invoices:
        ext = rpa.extract(inv.document)
        if inv.layout != "A":
            assert ext.invoice.invoice_number is None
            assert rpa.decide(inv.id, ext).route == Route.HUMAN_REVIEW


def test_routing_metrics_math():
    m = routing_metrics([True, True, False, False], [True, False, True, False])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert routing_metrics([False], [False])["precision"] == 0.0


def test_summarize_cycle():
    s = summarize_cycle([1.0, 2.0, 3.0, 4.0])
    assert s["mean_days"] == 2.5 and s["median_days"] == 2.5


def test_evaluate_small_run_end_to_end(tmp_path):
    r = evaluate(n=80, seed=7)
    a = r["systems"]["agentic_pipeline"]
    assert 0 <= a["touchless_rate"] <= 1
    assert 0 <= a["field_accuracy"]["overall"] <= 1
    assert a["exception_routing"]["tp"] + a["exception_routing"]["fn"] == r["expected_needs_review"]
    assert "SYNTHETIC" in r["data"]
    md = render_markdown(r)
    assert md.startswith("# Evaluation report (SYNTHETIC DATA)")
    main(["--n", "40", "--seed", "1", "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "eval_results.json").read_text())
    assert saved["n_invoices"] == 40
    assert (tmp_path / "eval_report.md").exists()
