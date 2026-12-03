"""A simple rule-based "RPA bot" baseline.

Models a typical screen-scraping RPA deployment: one fixed template (the most common vendor
layout), exact-label regexes with no OCR correction, zero-tolerance matching, exact-string
duplicate detection, and a generic "rule failed" hand-off with no explanation.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation

from invoice_agent.erp.base import ERPClient
from invoice_agent.models import (
    ExtractionResult,
    Invoice,
    InvoiceLine,
    PostedInvoice,
    Route,
    RoutingDecision,
)

_TEMPLATE = {
    "invoice_number": r"^Invoice No: (.+)$",
    "vendor_id": r"^Vendor ID: (.+)$",
    "po_number": r"^PO Number: (.+)$",
    "invoice_date": r"^Invoice Date: (\d{4}-\d{2}-\d{2})$",
    "currency": r"^Currency: ([A-Z]{3})$",
    "subtotal": r"^Subtotal: (.+)$",
    "tax": r"^Tax: (.+)$",
    "total": r"^Total Due: (.+)$",
}
_ROW = re.compile(r"^(SKU-\d+) \| (.*?) \| (.+?) \| (.+?) \| (.+?)$", re.MULTILINE)


def _dec(s: str) -> Decimal | None:
    try:
        return Decimal(s.strip())
    except InvalidOperation:
        return None


class RPABaseline:
    name = "rpa-baseline"

    def __init__(self, erp: ERPClient, high_value_threshold: Decimal) -> None:
        self.erp = erp
        self.high_value_threshold = high_value_threshold

    def extract(self, text: str) -> ExtractionResult:
        inv = Invoice()
        conf: dict[str, float] = {}
        for field, pat in _TEMPLATE.items():
            m = re.search(pat, text, re.MULTILINE)
            if not m:
                continue
            raw = m.group(1).strip()
            if field in {"subtotal", "tax", "total"}:
                val = _dec(raw)
                if val is None:
                    continue
                setattr(inv, field, val)
            elif field == "invoice_date":
                setattr(inv, field, date.fromisoformat(raw))
            else:
                setattr(inv, field, raw)
            conf[field] = 1.0
        for m in _ROW.finditer(text):
            sku, desc, q, p, a = m.groups()
            inv.lines.append(
                InvoiceLine(
                    sku=sku, description=desc, quantity=_dec(q), unit_price=_dec(p), amount=_dec(a)
                )
            )
        if inv.lines:
            conf["line_items"] = 1.0
        return ExtractionResult(invoice=inv, field_confidence=conf, extractor=self.name)

    def decide(self, ref: str, extraction: ExtractionResult) -> RoutingDecision:
        inv = extraction.invoice
        fail = RoutingDecision(
            route=Route.HUMAN_REVIEW, reason="RPA rule failed", decided_by=self.name
        )
        required = (inv.invoice_number, inv.vendor_id, inv.po_number, inv.currency, inv.total)
        if any(v is None for v in required) or not inv.lines:
            return fail
        if any(ln.quantity is None or ln.unit_price is None for ln in inv.lines):
            return fail
        assert inv.vendor_id and inv.po_number and inv.total is not None
        posted = self.erp.list_posted_invoices(inv.vendor_id)
        is_dup = any(p.invoice_number == inv.invoice_number for p in posted)
        self.erp.register_invoice(
            PostedInvoice(
                invoice_ref=ref,
                vendor_id=inv.vendor_id,
                invoice_number=inv.invoice_number or "",
                total=inv.total,
                po_number=inv.po_number,
            )
        )
        if is_dup:
            return fail
        vendor = self.erp.get_vendor(inv.vendor_id)
        po = self.erp.get_purchase_order(inv.po_number)
        if vendor is None or not vendor.active or po is None or po.vendor_id != inv.vendor_id:
            return fail
        if inv.currency != po.currency:
            return fail
        grns = self.erp.get_goods_receipts(po.po_number)
        if not grns:
            return fail
        received: dict[str, Decimal] = {}
        for g in grns:
            for gl in g.lines:
                received[gl.sku] = received.get(gl.sku, Decimal(0)) + gl.quantity_received
        po_lines = {pl.sku: pl for pl in po.lines}
        for ln in inv.lines:
            pl = po_lines.get(ln.sku or "")
            if pl is None or ln.unit_price != pl.unit_price:  # exact price match only
                return fail
            if ln.quantity != received.get(pl.sku):  # exact quantity match only
                return fail
        if inv.total >= self.high_value_threshold:
            return fail
        return RoutingDecision(
            route=Route.AUTO_APPROVE, reason="RPA rules passed", decided_by=self.name
        )
