"""Evaluation metrics: field accuracy, touchless rate, routing precision/recall, cycle time."""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from invoice_agent.models import Invoice

FIELDS = (
    "invoice_number",
    "vendor_id",
    "po_number",
    "invoice_date",
    "currency",
    "subtotal",
    "tax",
    "total",
    "line_items",
)


def _lines_key(inv: Invoice) -> list[tuple[Any, ...]]:
    return sorted(
        (ln.sku or "", ln.quantity or Decimal(0), ln.unit_price or Decimal(0)) for ln in inv.lines
    )


def field_matches(pred: Invoice, truth: Invoice) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for f in FIELDS:
        if f == "line_items":
            out[f] = _lines_key(pred) == _lines_key(truth)
            continue
        p, t = getattr(pred, f), getattr(truth, f)
        if isinstance(p, str):
            p = p.strip()
        if isinstance(t, str):
            t = t.strip()
        out[f] = p == t
    return out


@dataclass(frozen=True)
class CycleTimeModel:
    """Simple, explicit queueing assumptions (business days). Not measured data.

    * touchless: posted in the next scheduled ERP batch, uniform 0.05-0.5 days;
    * human review with a stated reason: reviewer queue ~Exp(mean 1.0) + 0.1 handling;
    * human review without a reason (RPA hand-off): ~Exp(mean 1.5) + 0.25 (investigation);
    * manual status quo (all keyed by hand): ~Exp(mean 5.0), the "5-day cycle" in the brief.
    """

    review_queue_mean: float = 1.0
    review_handling: float = 0.10
    unexplained_queue_mean: float = 1.5
    unexplained_handling: float = 0.25
    manual_mean: float = 5.0

    def sample(self, kind: str, rng: random.Random) -> float:
        if kind == "touchless":
            return rng.uniform(0.05, 0.5)
        if kind == "review":
            return rng.expovariate(1 / self.review_queue_mean) + self.review_handling
        if kind == "review_unexplained":
            return rng.expovariate(1 / self.unexplained_queue_mean) + self.unexplained_handling
        if kind == "manual":
            return rng.expovariate(1 / self.manual_mean)
        raise ValueError(kind)


def summarize_cycle(times: list[float]) -> dict[str, float]:
    s = sorted(times)
    return {
        "mean_days": round(statistics.fmean(s), 2),
        "median_days": round(statistics.median(s), 2),
        "p90_days": round(s[int(0.9 * (len(s) - 1))], 2),
    }


def routing_metrics(expected: list[bool], predicted: list[bool]) -> dict[str, float | int]:
    """Positive class = 'needs human review'."""
    tp = sum(e and p for e, p in zip(expected, predicted, strict=True))
    fp = sum((not e) and p for e, p in zip(expected, predicted, strict=True))
    fn = sum(e and (not p) for e, p in zip(expected, predicted, strict=True))
    tn = sum((not e) and (not p) for e, p in zip(expected, predicted, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
