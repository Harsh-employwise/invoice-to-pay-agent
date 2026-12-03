"""Pure 3-way match engine: purchase order <-> goods receipt <-> invoice.

Everything here is side-effect free so it can be unit-tested exhaustively and reused both
by the deterministic policy agent and as a tool exposed to the LLM agent.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from invoice_agent.config import Settings
from invoice_agent.models import (
    ExceptionCode,
    GoodsReceipt,
    Invoice,
    InvoiceLine,
    LineMatch,
    MatchIssue,
    MatchResult,
    PostedInvoice,
    PurchaseOrder,
    Vendor,
)

ZERO = Decimal("0")
CENT = Decimal("0.01")


@dataclass(frozen=True)
class Tolerances:
    price_pct: Decimal = Decimal("0.02")
    price_abs: Decimal = Decimal("0.50")
    qty_pct: Decimal = Decimal("0.00")
    total_abs: Decimal = Decimal("1.00")

    @classmethod
    def from_settings(cls, settings: Settings) -> Tolerances:
        return cls(
            price_pct=settings.price_tolerance_pct,
            price_abs=settings.price_tolerance_abs,
            qty_pct=settings.qty_tolerance_pct,
            total_abs=settings.total_tolerance_abs,
        )

    def price_allowance(self, po_price: Decimal) -> Decimal:
        return max(po_price * self.price_pct, self.price_abs)


_INV_PREFIX = re.compile(r"^(INVOICE|INV|IN|BILL)")


def normalize_invoice_number(number: str | None) -> str:
    """Canonical form used for duplicate detection.

    ``"INV-0012 34"``, ``"inv001234"`` and ``"1234"`` all normalise to ``"1234"``.
    """
    if not number:
        return ""
    cleaned = re.sub(r"[^A-Z0-9]", "", number.upper())
    cleaned = _INV_PREFIX.sub("", cleaned)
    return cleaned.lstrip("0") or "0"


def find_duplicates(
    invoice: Invoice,
    posted: Iterable[PostedInvoice],
    exclude_ref: str | None = None,
) -> list[PostedInvoice]:
    """Return previously known invoices that look like the same bill.

    A hit is either the same vendor + same normalised invoice number, or the same vendor +
    same PO + same total + same invoice date (re-keyed invoice with a different number).
    """
    if not invoice.vendor_id:
        return []
    norm = normalize_invoice_number(invoice.invoice_number)
    hits: list[PostedInvoice] = []
    for p in posted:
        if p.invoice_ref == exclude_ref or p.vendor_id != invoice.vendor_id:
            continue
        same_number = bool(norm) and normalize_invoice_number(p.invoice_number) == norm
        same_content = (
            invoice.total is not None
            and p.total is not None
            and invoice.total == p.total
            and invoice.po_number is not None
            and p.po_number == invoice.po_number
            and invoice.invoice_date is not None
            and p.invoice_date == invoice.invoice_date
        )
        if same_number or same_content:
            hits.append(p)
    return hits


def _line_amount(qty: Decimal | None, price: Decimal | None, amount: Decimal | None) -> Decimal:
    if amount is not None:
        return amount
    if qty is not None and price is not None:
        return (qty * price).quantize(CENT)
    return ZERO


def check_totals(invoice: Invoice, tol: Tolerances) -> list[MatchIssue]:
    """Header arithmetic: sum(lines) ~= subtotal and subtotal + tax ~= total."""
    issues: list[MatchIssue] = []
    if not invoice.lines or invoice.total is None:
        return issues
    lines_sum = sum(
        (_line_amount(ln.quantity, ln.unit_price, ln.amount) for ln in invoice.lines), ZERO
    )
    subtotal = invoice.subtotal if invoice.subtotal is not None else lines_sum
    tax = invoice.tax or ZERO
    if abs(lines_sum - subtotal) > tol.total_abs:
        issues.append(
            MatchIssue(
                code=ExceptionCode.TOTAL_MISMATCH,
                message=f"Line items sum to {lines_sum} but the invoice subtotal is {subtotal}.",
                details={"lines_sum": str(lines_sum), "subtotal": str(subtotal)},
            )
        )
    if abs(subtotal + tax - invoice.total) > tol.total_abs:
        issues.append(
            MatchIssue(
                code=ExceptionCode.TOTAL_MISMATCH,
                message=(
                    f"Subtotal {subtotal} + tax {tax} = {subtotal + tax}, "
                    f"but the invoice total is {invoice.total}."
                ),
                details={"subtotal": str(subtotal), "tax": str(tax), "total": str(invoice.total)},
            )
        )
    return issues


def _effective_unit_price(ln: InvoiceLine) -> Decimal | None:
    """Billed unit price; derived from amount / quantity when the price column is missing."""
    if ln.unit_price is not None:
        return ln.unit_price
    if ln.amount is not None and ln.quantity:
        return (ln.amount / ln.quantity).quantize(Decimal("0.0001"))
    return None


def check_lines(invoice: Invoice, tol: Tolerances) -> list[MatchIssue]:
    """Per-line sanity: every line must be verifiable, non-negative and arithmetically sound.

    Without this, a line could bill an inflated ``amount`` next to a correct unit price (the
    price check would pass and the header totals would agree with the inflated amount), or a
    negative line could net down the quantity checked against the receipt.
    """
    issues: list[MatchIssue] = []
    for ln in invoice.lines:
        sku = ln.sku or "<missing sku>"
        if ln.quantity is None or (ln.unit_price is None and ln.amount is None):
            issues.append(
                MatchIssue(
                    code=ExceptionCode.INVALID_LINE,
                    message=f"Invoice line {sku} is missing its quantity or price.",
                    line_sku=ln.sku,
                )
            )
            continue
        if any(v is not None and v < ZERO for v in (ln.quantity, ln.unit_price, ln.amount)):
            issues.append(
                MatchIssue(
                    code=ExceptionCode.INVALID_LINE,
                    message=(
                        f"Invoice line {sku} has a negative quantity, price or amount "
                        "(credit lines need manual handling)."
                    ),
                    line_sku=ln.sku,
                )
            )
            continue
        if ln.unit_price is not None and ln.amount is not None:
            expected = ln.quantity * ln.unit_price
            # allow the header rounding allowance, or half a cent per unit for unit prices
            # printed at 2dp, whichever is larger
            allowed = max(tol.total_abs, ln.quantity * Decimal("0.005"))
            if abs(expected - ln.amount) > allowed:
                issues.append(
                    MatchIssue(
                        code=ExceptionCode.TOTAL_MISMATCH,
                        message=(
                            f"{sku}: quantity {ln.quantity} x unit price {ln.unit_price} = "
                            f"{expected.quantize(CENT)}, but the line amount is {ln.amount}."
                        ),
                        line_sku=ln.sku,
                        details={"expected": str(expected), "amount": str(ln.amount)},
                    )
                )
    return issues


def three_way_match(
    invoice: Invoice,
    po: PurchaseOrder | None,
    receipts: list[GoodsReceipt],
    vendor: Vendor | None,
    prior_invoices: Iterable[PostedInvoice] = (),
    tolerances: Tolerances | None = None,
    exclude_ref: str | None = None,
) -> MatchResult:
    """Run the full 3-way match and return every issue found (not just the first)."""
    tol = tolerances or Tolerances()
    issues: list[MatchIssue] = []
    line_results: list[LineMatch] = []

    # --- Vendor validation ----------------------------------------------------------
    if vendor is None:
        issues.append(
            MatchIssue(
                code=ExceptionCode.VENDOR_UNKNOWN,
                message=f"Vendor '{invoice.vendor_id}' is not in the vendor master.",
            )
        )
    elif not vendor.active:
        issues.append(
            MatchIssue(
                code=ExceptionCode.VENDOR_INACTIVE,
                message=(
                    f"Vendor {vendor.vendor_id} ({vendor.name}) is inactive/blocked for payment."
                ),
            )
        )

    # --- Duplicate detection ----------------------------------------------------------
    dups = find_duplicates(invoice, prior_invoices, exclude_ref=exclude_ref)
    if dups:
        refs = ", ".join(sorted({d.invoice_ref for d in dups}))
        issues.append(
            MatchIssue(
                code=ExceptionCode.DUPLICATE_INVOICE,
                message=(
                    f"Possible duplicate of previously received invoice(s) {refs} "
                    f"from vendor {invoice.vendor_id}."
                ),
                details={"duplicate_refs": sorted({d.invoice_ref for d in dups})},
            )
        )

    issues.extend(check_totals(invoice, tol))
    issues.extend(check_lines(invoice, tol))

    # --- Purchase order -------------------------------------------------------------
    if po is None:
        msg = (
            "Invoice does not reference a purchase order."
            if not invoice.po_number
            else f"Purchase order {invoice.po_number} was not found in the ERP."
        )
        issues.append(MatchIssue(code=ExceptionCode.MISSING_PO, message=msg))
        return MatchResult(matched=False, issues=issues, lines=line_results)

    if po.status.lower() in {"closed", "cancelled"}:
        issues.append(
            MatchIssue(
                code=ExceptionCode.PO_CLOSED,
                message=f"Purchase order {po.po_number} is {po.status}.",
            )
        )
    if invoice.vendor_id and po.vendor_id != invoice.vendor_id:
        issues.append(
            MatchIssue(
                code=ExceptionCode.VENDOR_MISMATCH,
                message=(
                    f"Invoice vendor {invoice.vendor_id} does not match PO {po.po_number} "
                    f"vendor {po.vendor_id}."
                ),
            )
        )
    if invoice.currency and invoice.currency.upper() != po.currency.upper():
        issues.append(
            MatchIssue(
                code=ExceptionCode.CURRENCY_MISMATCH,
                message=(
                    f"Invoice currency {invoice.currency} differs from PO {po.po_number} "
                    f"currency {po.currency}."
                ),
            )
        )

    # --- Goods receipt -----------------------------------------------------------------
    received: dict[str, Decimal] = defaultdict(lambda: ZERO)
    for grn in receipts:
        for gl in grn.lines:
            received[gl.sku] += gl.quantity_received
    if not receipts:
        issues.append(
            MatchIssue(
                code=ExceptionCode.MISSING_GOODS_RECEIPT,
                message=f"No goods receipt has been posted against PO {po.po_number}.",
            )
        )

    # --- Line-level match (invoice lines aggregated by SKU) -----------------------------
    # The same SKU may appear on several PO lines: sum the ordered quantity and compare the
    # billed price against the lowest PO price for that SKU (most conservative).
    ordered_qty: dict[str, Decimal] = defaultdict(lambda: ZERO)
    po_price: dict[str, Decimal] = {}
    for pl in po.lines:
        ordered_qty[pl.sku] += pl.quantity
        po_price[pl.sku] = min(po_price.get(pl.sku, pl.unit_price), pl.unit_price)
    invoiced_qty: dict[str, Decimal] = defaultdict(lambda: ZERO)
    invoiced_price: dict[str, Decimal] = {}
    for ln in invoice.lines:
        key = ln.sku or "<missing sku>"
        invoiced_qty[key] += ln.quantity or ZERO
        unit_price = _effective_unit_price(ln)
        if unit_price is not None:
            # keep the highest billed price for the SKU (most conservative)
            invoiced_price[key] = max(invoiced_price.get(key, unit_price), unit_price)

    for sku, qty in invoiced_qty.items():
        price = invoiced_price.get(sku)
        if sku not in po_price:
            issues.append(
                MatchIssue(
                    code=ExceptionCode.LINE_NOT_ON_PO,
                    message=f"Invoice line {sku} is not on PO {po.po_number}.",
                    line_sku=sku,
                )
            )
            line_results.append(
                LineMatch(
                    sku=sku,
                    invoiced_qty=qty,
                    ordered_qty=None,
                    received_qty=received.get(sku),
                    invoiced_price=price,
                    po_price=None,
                    matched=False,
                )
            )
            continue

        pl_price, pl_qty = po_price[sku], ordered_qty[sku]
        ok = True
        if price is not None and price - pl_price > tol.price_allowance(pl_price):
            ok = False
            pct = (
                ((price - pl_price) / pl_price * 100).quantize(Decimal("0.1"))
                if pl_price
                else Decimal("100.0")
            )
            issues.append(
                MatchIssue(
                    code=ExceptionCode.PRICE_VARIANCE,
                    message=(
                        f"{sku}: billed unit price {price} exceeds PO price {pl_price} "
                        f"by {pct}% (tolerance {tol.price_pct * 100}% / {tol.price_abs} abs)."
                    ),
                    line_sku=sku,
                    details={"invoiced": str(price), "po": str(pl_price), "pct": str(pct)},
                )
            )
        qty_allow = 1 + tol.qty_pct
        if qty > pl_qty * qty_allow:
            ok = False
            issues.append(
                MatchIssue(
                    code=ExceptionCode.QTY_EXCEEDS_ORDERED,
                    message=(f"{sku}: invoiced quantity {qty} exceeds ordered quantity {pl_qty}."),
                    line_sku=sku,
                )
            )
        rec = received.get(sku, ZERO)
        if receipts and qty > rec * qty_allow:
            ok = False
            issues.append(
                MatchIssue(
                    code=ExceptionCode.QTY_EXCEEDS_RECEIVED,
                    message=(
                        f"{sku}: invoiced quantity {qty} exceeds quantity received {rec} "
                        "(short shipment)."
                    ),
                    line_sku=sku,
                    details={"invoiced": str(qty), "received": str(rec)},
                )
            )
        line_results.append(
            LineMatch(
                sku=sku,
                invoiced_qty=qty,
                ordered_qty=pl_qty,
                received_qty=rec if receipts else None,
                invoiced_price=price,
                po_price=pl_price,
                matched=ok,
            )
        )

    return MatchResult(matched=not issues, issues=issues, lines=line_results)
