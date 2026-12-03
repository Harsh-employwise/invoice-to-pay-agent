"""QA regression tests: bugs found in independent black-box / code review testing."""

from __future__ import annotations

from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import make_extraction, make_grn, make_invoice, make_po, make_vendor
from invoice_agent.api.app import create_app
from invoice_agent.erp import HttpERPClient
from invoice_agent.extraction.offline import OfflineExtractor, parse_amount
from invoice_agent.matching import three_way_match
from invoice_agent.models import ExceptionCode as EC
from invoice_agent.models import InvoiceLine, InvoiceStatus, POLine, PurchaseOrder
from invoice_agent.routing import decide_route

D = Decimal


def _match(inv, po=None):
    return three_way_match(inv, po or make_po(), [make_grn()], make_vendor(), ())


def _inv(lines):
    total = sum((ln.amount or D(0) for ln in lines), D(0))
    return make_invoice(lines=lines, subtotal=total, total=total)


# --- Line amount must reconcile with qty x unit price -------------------------------------
def test_inflated_line_amount_with_correct_unit_price_is_flagged():
    # 10 x 20.00 = 200.00, but the line (and therefore the total) bills 2,000.00
    inv = _inv(
        [
            InvoiceLine(sku="SKU-A", quantity=D(10), unit_price=D("20.00"), amount=D("2000.00")),
            InvoiceLine(sku="SKU-B", quantity=D(5), unit_price=D("100.00"), amount=D("500.00")),
        ]
    )
    r = _match(inv)
    assert not r.matched
    assert EC.TOTAL_MISMATCH in r.codes


def test_line_amount_rounding_within_tolerance_passes():
    # unit price printed to 2dp; amount computed from the unrounded price
    inv = _inv(
        [
            InvoiceLine(sku="SKU-A", quantity=D(10), unit_price=D("20.00"), amount=D("200.04")),
            InvoiceLine(sku="SKU-B", quantity=D(5), unit_price=D("100.00"), amount=D("500.00")),
        ]
    )
    assert _match(inv).matched


def test_missing_unit_price_uses_amount_over_qty_for_price_check():
    inv = _inv(
        [
            InvoiceLine(sku="SKU-A", quantity=D(10), amount=D("2000.00")),  # 200.00 / unit
            InvoiceLine(sku="SKU-B", quantity=D(5), unit_price=D("100.00"), amount=D("500.00")),
        ]
    )
    r = _match(inv)
    assert EC.PRICE_VARIANCE in r.codes


def test_line_without_quantity_cannot_auto_approve():
    inv = _inv(
        [
            InvoiceLine(sku="SKU-A", unit_price=D("20.00"), amount=D("9999.00")),
            InvoiceLine(sku="SKU-B", quantity=D(5), unit_price=D("100.00"), amount=D("500.00")),
        ]
    )
    r = _match(inv)
    assert not r.matched
    assert EC.INVALID_LINE in r.codes


# --- Negative quantities / prices / amounts -------------------------------------------------
def test_negative_quantity_is_flagged():
    inv = _inv(
        [
            InvoiceLine(sku="SKU-A", quantity=D(-10), unit_price=D("20.00"), amount=D("-200.00")),
        ]
    )
    r = _match(inv)
    assert EC.INVALID_LINE in r.codes


def test_negative_line_cannot_net_down_quantity_of_duplicate_sku():
    # 10 + (-8) = 2 units net, but the vendor is paid 200 - 8 = 192 for 2 units of a 20.00 item
    inv = _inv(
        [
            InvoiceLine(sku="SKU-A", quantity=D(10), unit_price=D("20.00"), amount=D("200.00")),
            InvoiceLine(sku="SKU-A", quantity=D(-8), unit_price=D("1.00"), amount=D("-8.00")),
        ]
    )
    r = _match(inv)
    assert not r.matched
    assert EC.INVALID_LINE in r.codes


def test_negative_unit_price_is_flagged():
    inv = _inv(
        [InvoiceLine(sku="SKU-A", quantity=D(10), unit_price=D("-20.00"), amount=D("-200.00"))]
    )
    assert EC.INVALID_LINE in _match(inv).codes


def test_invalid_line_routes_to_human_review():
    inv = _inv(
        [InvoiceLine(sku="SKU-A", quantity=D(-1), unit_price=D("20.00"), amount=D("-20.00"))]
    )
    decision = decide_route(make_extraction(inv), _match(inv), D("25000"), 0.7)
    assert decision.route == "human_review"
    assert EC.INVALID_LINE in decision.exception_codes


# --- PO with the same SKU on several lines --------------------------------------------------
def _po_dup_sku(price1="20.00", price2="20.00"):
    return PurchaseOrder(
        po_number="PO-1",
        vendor_id="V1",
        lines=[
            POLine(line_no=1, sku="SKU-A", quantity=D(6), unit_price=D(price1)),
            POLine(line_no=2, sku="SKU-A", quantity=D(4), unit_price=D(price2)),
            POLine(line_no=3, sku="SKU-B", quantity=D(5), unit_price=D("100.00")),
        ],
    )


def test_po_with_duplicate_sku_lines_sums_ordered_quantity():
    r = _match(make_invoice(), po=_po_dup_sku())
    assert EC.QTY_EXCEEDS_ORDERED not in r.codes
    assert r.matched


def test_po_with_duplicate_sku_lines_uses_lowest_price():
    # last PO line is the expensive one; billing everything at that price must not pass
    inv = _inv(
        [
            InvoiceLine(sku="SKU-A", quantity=D(10), unit_price=D("50.00"), amount=D("500.00")),
            InvoiceLine(sku="SKU-B", quantity=D(5), unit_price=D("100.00"), amount=D("500.00")),
        ]
    )
    r = _match(inv, po=_po_dup_sku(price1="20.00", price2="50.00"))
    assert EC.PRICE_VARIANCE in r.codes


# --- Non-finite amounts in text documents ---------------------------------------------------
@pytest.mark.parametrize("raw", ["NaN", "sNaN", "Infinity", "-Inf"])
def test_parse_amount_rejects_non_finite(raw):
    assert parse_amount(raw) == (None, False)


def test_nan_total_in_text_document_does_not_crash(processor):
    doc = (
        "Invoice No: INV-9\nVendor ID: V1\nPO Number: PO-1\nInvoice Date: 2026-03-02\n"
        "Currency: USD\nSKU-A | Widget | 10 | NaN | 200.00\nSubtotal: NaN\nTotal: NaN\n"
    )
    rec = processor.process(doc.encode(), "text/plain")
    assert rec.status == InvoiceStatus.PENDING_REVIEW


def test_deeply_nested_json_is_a_clean_extraction_error(processor, settings):
    client = TestClient(create_app(settings, processor=processor))
    r = client.post(
        "/invoices/upload",
        content=b'{"a":' * 100_000,
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422
    assert r.json()["detail"]["invoice_id"].startswith("inv_")


def test_offline_extractor_deep_json_raises_extraction_error():
    from invoice_agent.extraction.base import ExtractionError

    with pytest.raises(ExtractionError):
        OfflineExtractor().extract(b'{"a":' * 100_000, "application/json")


# --- HTTP ERP client must URL-encode path identifiers --------------------------------------
def test_http_erp_client_encodes_path_segments():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.raw_path.decode())
        return httpx.Response(404)

    client = httpx.Client(base_url="http://erp", transport=httpx.MockTransport(handler))
    erp = HttpERPClient("http://erp", client=client)
    assert erp.get_purchase_order("PO-1/../../vendors/V1") is None
    assert erp.get_vendor("V1#x") is None
    assert seen[0] == "/purchase-orders/PO-1%2F..%2F..%2Fvendors%2FV1"
    assert seen[1] == "/vendors/V1%23x"


# --- Zero-priced PO line (free-of-charge item) must not crash the match ----------------------
def test_price_variance_against_zero_priced_po_line_does_not_crash():
    po = PurchaseOrder(
        po_number="PO-1",
        vendor_id="V1",
        lines=[POLine(line_no=1, sku="SKU-A", quantity=D(10), unit_price=D("0.00"))],
    )
    inv = _inv([InvoiceLine(sku="SKU-A", quantity=D(10), unit_price=D("5.00"), amount=D("50.00"))])
    r = _match(inv, po=po)
    assert EC.PRICE_VARIANCE in r.codes


# --- An unexpected extractor crash must not lose the invoice (500 with no record) -----------
def test_unexpected_extractor_error_is_recorded_as_failed(erp, settings):
    from invoice_agent.agent import PolicyAgent
    from invoice_agent.pipeline import InvoiceProcessor

    class Boom:
        name = "boom"

        def extract(self, document, content_type="text/plain"):
            raise ValueError("parser bug")

    proc = InvoiceProcessor(Boom(), erp, PolicyAgent(), settings)
    rec = proc.process(b"anything")
    assert rec.status == InvoiceStatus.FAILED
    assert proc.get(rec.id).status == InvoiceStatus.FAILED
