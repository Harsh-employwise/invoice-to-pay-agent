from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from conftest import make_grn, make_invoice, make_po, make_vendor
from invoice_agent.matching import (
    Tolerances,
    check_totals,
    find_duplicates,
    normalize_invoice_number,
    three_way_match,
)
from invoice_agent.models import ExceptionCode as EC
from invoice_agent.models import InvoiceLine, PostedInvoice

D = Decimal


def run(inv=None, po="default", grns="default", vendor="default", prior=(), tol=None):
    inv = inv or make_invoice()
    po = make_po() if po == "default" else po
    grns = [make_grn()] if grns == "default" else grns
    vendor = make_vendor() if vendor == "default" else vendor
    return three_way_match(inv, po, grns, vendor, prior, tol)


def lines(price_a="20.00", qty_a="10", price_b="100.00", qty_b="5"):
    a = D(qty_a) * D(price_a)
    b = D(qty_b) * D(price_b)
    return [
        InvoiceLine(sku="SKU-A", quantity=D(qty_a), unit_price=D(price_a), amount=a),
        InvoiceLine(sku="SKU-B", quantity=D(qty_b), unit_price=D(price_b), amount=b),
    ]


def inv_with(**kw):
    ls = lines(**kw)
    total = sum((ln.amount for ln in ls), D(0))
    return make_invoice(lines=ls, subtotal=total, total=total)


def test_clean_invoice_matches():
    r = run()
    assert r.matched
    assert r.issues == []
    assert all(lm.matched for lm in r.lines)


def test_price_variance_beyond_tolerance_flagged():
    r = run(inv_with(price_b="110.00"))  # +10%
    assert EC.PRICE_VARIANCE in r.codes
    issue = next(i for i in r.issues if i.code == EC.PRICE_VARIANCE)
    assert issue.line_sku == "SKU-B"
    assert "10.0%" in issue.message


def test_price_variance_within_pct_tolerance_passes():
    assert run(inv_with(price_b="101.50")).matched  # +1.5% < 2%


def test_price_variance_within_abs_tolerance_passes():
    # SKU-A @ 20.00: 2% = 0.40, abs allowance 0.50 wins -> 20.45 passes
    assert run(inv_with(price_a="20.45")).matched
    assert EC.PRICE_VARIANCE in run(inv_with(price_a="20.60")).codes


def test_under_billing_is_not_an_exception():
    assert run(inv_with(price_b="90.00")).matched


def test_tolerances_are_configurable():
    strict = Tolerances(price_pct=D("0"), price_abs=D("0"))
    assert EC.PRICE_VARIANCE in run(inv_with(price_b="100.01"), tol=strict).codes
    loose = Tolerances(price_pct=D("0.15"), price_abs=D("0"))
    assert run(inv_with(price_b="110.00"), tol=loose).matched


def test_short_shipment_flagged():
    r = run(grns=[make_grn(qty_b="3")])
    assert EC.QTY_EXCEEDS_RECEIVED in r.codes
    assert "short shipment" in r.issues[0].message


def test_qty_tolerance_allows_small_overage():
    tol = Tolerances(qty_pct=D("0.10"))
    assert run(inv_with(qty_a="11"), grns=[make_grn(qty_a="10")], tol=tol).matched
    assert not run(inv_with(qty_a="11"), grns=[make_grn(qty_a="10")]).matched


def test_qty_exceeds_ordered():
    r = run(inv_with(qty_a="12"), grns=[make_grn(qty_a="12")])
    assert EC.QTY_EXCEEDS_ORDERED in r.codes
    assert EC.QTY_EXCEEDS_RECEIVED not in r.codes


def test_multiple_receipts_are_summed():
    g1 = make_grn(qty_a="4", qty_b="5")
    g2 = make_grn(qty_a="6", qty_b="0")
    assert run(grns=[g1, g2]).matched


def test_missing_po_reference():
    r = run(make_invoice(po_number=None), po=None)
    assert r.codes == {EC.MISSING_PO}
    assert "does not reference" in r.issues[0].message


def test_po_not_found():
    r = run(make_invoice(po_number="PO-404"), po=None)
    assert "PO-404 was not found" in r.issues[0].message


def test_missing_goods_receipt():
    assert EC.MISSING_GOODS_RECEIPT in run(grns=[]).codes


def test_unknown_and_inactive_vendor():
    assert EC.VENDOR_UNKNOWN in run(vendor=None).codes
    assert EC.VENDOR_INACTIVE in run(vendor=make_vendor(active=False)).codes


def test_vendor_mismatch_with_po():
    assert EC.VENDOR_MISMATCH in run(po=make_po(vendor_id="V9")).codes


def test_currency_mismatch():
    r = run(make_invoice(currency="EUR"))
    assert EC.CURRENCY_MISMATCH in r.codes


def test_closed_po():
    po = make_po()
    po.status = "closed"
    assert EC.PO_CLOSED in run(po=po).codes


def test_line_not_on_po():
    extra = InvoiceLine(sku="SKU-Z", quantity=D(1), unit_price=D(5), amount=D(5))
    ls = [*lines(), extra]
    total = sum((ln.amount for ln in ls), D(0))
    r = run(make_invoice(lines=ls, subtotal=total, total=total))
    assert EC.LINE_NOT_ON_PO in r.codes
    assert any(not lm.matched and lm.sku == "SKU-Z" for lm in r.lines)


def test_total_mismatch():
    r = run(make_invoice(total=D("799.00")))
    assert EC.TOTAL_MISMATCH in r.codes


def test_check_totals_within_rounding():
    assert check_totals(make_invoice(total=D("700.50")), Tolerances()) == []


def test_reports_all_issues_not_just_first():
    r = run(
        inv_with(price_b="150.00"), grns=[make_grn(qty_a="2")], vendor=make_vendor(active=False)
    )
    assert {EC.PRICE_VARIANCE, EC.QTY_EXCEEDS_RECEIVED, EC.VENDOR_INACTIVE} <= r.codes


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("INV-001234", "1234"),
        ("inv001234", "1234"),
        ("1234", "1234"),
        ("INV 1234", "1234"),
        ("BILL-77", "77"),
        ("A-77", "A77"),
        (None, ""),
        ("000", "0"),
    ],
)
def test_normalize_invoice_number(raw, expected):
    assert normalize_invoice_number(raw) == expected


def _posted(ref="old", number="INV-1001", vendor="V1", total=D("700.00"), po="PO-1"):
    return PostedInvoice(
        invoice_ref=ref,
        vendor_id=vendor,
        invoice_number=number,
        total=total,
        po_number=po,
        invoice_date=date(2026, 3, 2),
    )


def test_duplicate_by_normalized_number():
    r = run(prior=[_posted(number="1001")])
    assert EC.DUPLICATE_INVOICE in r.codes
    assert r.issues[0].details["duplicate_refs"] == ["old"]


def test_duplicate_by_content_with_new_number():
    dups = find_duplicates(make_invoice(invoice_number="X-999"), [_posted()])
    assert len(dups) == 1


def test_not_duplicate_for_other_vendor_or_self():
    inv = make_invoice()
    assert find_duplicates(inv, [_posted(vendor="V2")]) == []
    assert find_duplicates(inv, [_posted(ref="me")], exclude_ref="me") == []
    other = _posted(number="INV-2000", total=D("1.00"))
    assert find_duplicates(inv, [other]) == []
