from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from conftest import LAYOUT_A
from invoice_agent.config import Settings
from invoice_agent.extraction import ExtractionError, OfflineExtractor, build_extractor
from invoice_agent.extraction.azure_di import map_invoice_document
from invoice_agent.extraction.offline import parse_amount, parse_date

X = OfflineExtractor()


def test_layout_a():
    r = X.extract(LAYOUT_A.encode())
    inv = r.invoice
    assert inv.invoice_number == "INV-1001"
    assert inv.vendor_id == "V1"
    assert inv.po_number == "PO-1"
    assert inv.invoice_date == date(2026, 3, 2)
    assert inv.currency == "USD"
    assert inv.total == Decimal("700.00")
    assert [ln.sku for ln in inv.lines] == ["SKU-A", "SKU-B"]
    assert r.min_confidence == pytest.approx(0.95)
    assert r.warnings == []


LAYOUT_B = """TAX INVOICE
From: Vendor V1 Inc.
Supplier ID: V1
Invoice #: 77881
Date: 02/03/2026
Customer PO: PO-1

SKU-A  Widget  x10 @ 20.00 = 200.00
SKU-B  Gadget, large  x5 @ 100.00 = 500.00

Net Amount: 700.00
Sales Tax: 0.00
Amount Due (CAD): 1,700.00
"""

LAYOUT_C = """VENDOR V1 INC.
Supplier: Vendor V1 Inc.
Bill Number: BILL-9
Date of Issue: March 2, 2026
Purchase Order Ref: PO-1

SKU | Item | Qty | Price | Line Total
SKU-A | Widget | 10 | EUR 20.00 | EUR 200.00

Sub-total: EUR 200.00
Tax: EUR 0.00
Invoice Total: EUR 1,200.00
"""


def test_layout_b():
    inv = X.extract(LAYOUT_B.encode()).invoice
    assert inv.invoice_number == "77881"
    assert inv.vendor_id == "V1"
    assert inv.vendor_name == "Vendor V1 Inc."
    assert inv.invoice_date == date(2026, 3, 2)
    assert inv.currency == "CAD"
    assert inv.total == Decimal("1700.00")
    assert inv.lines[1].description == "Gadget, large"
    assert inv.lines[1].quantity == Decimal(5)


def test_layout_c_has_no_vendor_id_but_name_and_currency():
    inv = X.extract(LAYOUT_C.encode()).invoice
    assert inv.vendor_id is None
    assert inv.vendor_name == "Vendor V1 Inc."
    assert inv.invoice_number == "BILL-9"
    assert inv.currency == "EUR"
    assert inv.total == Decimal("1200.00")
    assert inv.lines[0].unit_price == Decimal("20.00")


def test_ocr_noise_is_corrected_with_lower_confidence():
    noisy = LAYOUT_A.replace("Total Due: 700.00", "Total Due: 7OO.0O").replace(
        "PO Number: PO-1", "PO Number: PO-l"
    )
    r = X.extract(noisy.encode())
    assert r.invoice.total == Decimal("700.00")
    assert r.invoice.po_number == "PO-1"
    assert r.field_confidence["total"] < 0.95
    assert any("total" in w for w in r.warnings)


def test_json_document():
    payload = {"invoice_number": "J-1", "vendor_id": "V1", "total": "10.00", "lines": []}
    r = X.extract(json.dumps(payload).encode(), "application/json")
    assert r.invoice.invoice_number == "J-1"
    assert r.field_confidence["total"] == 1.0


def test_invalid_json_and_binary_raise():
    with pytest.raises(ExtractionError):
        X.extract(b'{"total": "abc"}')
    with pytest.raises(ExtractionError):
        X.extract(b"\xff\xfe\x00%PDF")


def test_empty_text_gives_empty_invoice():
    r = X.extract(b"hello world")
    assert r.invoice.total is None and r.invoice.lines == []


@pytest.mark.parametrize(
    "raw,value,corrected",
    [
        ("$1,234.50", Decimal("1234.50"), False),
        ("USD 99.10", Decimal("99.10"), False),
        ("1,2S4.5O", Decimal("1254.50"), True),
        ("", None, False),
        ("n/a", None, False),
    ],
)
def test_parse_amount(raw, value, corrected):
    assert parse_amount(raw) == (value, corrected)


@pytest.mark.parametrize(
    "raw",
    ["2026-03-02", "02/03/2026", "March 2, 2026", "Mar 2, 2026", "2 March 2026", "2026-O3-02"],
)
def test_parse_date_formats(raw):
    assert parse_date(raw) == date(2026, 3, 2)


def test_parse_date_garbage():
    assert parse_date("someday") is None


def _f(value=None, conf=0.9, **kw):
    base = dict(value_string=None, value_date=None, value_number=None, value_currency=None)
    base.update(kw)
    if value is not None:
        base["value_string"] = value
    return NS(confidence=conf, content=None, **base)


def test_azure_di_mapping_with_fake_document():
    doc = NS(
        fields={
            "InvoiceId": _f("INV-9"),
            "VendorName": _f("Vendor V1 Inc."),
            "PurchaseOrder": _f("PO-1"),
            "InvoiceDate": _f(value_date=date(2026, 3, 2), conf=0.8),
            "InvoiceTotal": _f(value_currency=NS(amount=700.0, currency_code="USD"), conf=0.97),
            "SubTotal": _f(value_currency=NS(amount=700.0, currency_code="USD")),
            "VendorTaxId": _f("V1", conf=0.6),
            "Items": NS(
                value_array=[
                    NS(
                        confidence=0.88,
                        value_object={
                            "ProductCode": _f("SKU-A"),
                            "Quantity": _f(value_number=10.0),
                            "UnitPrice": _f(value_currency=NS(amount=20.0, currency_code="USD")),
                            "Amount": _f(value_currency=NS(amount=200.0, currency_code="USD")),
                        },
                    )
                ]
            ),
        }
    )
    r = map_invoice_document(doc)
    inv = r.invoice
    assert inv.invoice_number == "INV-9"
    assert inv.vendor_id == "V1"
    assert inv.invoice_date == date(2026, 3, 2)
    assert inv.total == Decimal("700.0") and inv.currency == "USD"
    assert inv.lines[0].sku == "SKU-A" and inv.lines[0].quantity == Decimal("10.0")
    assert r.field_confidence["vendor_id"] == 0.6
    assert r.field_confidence["line_items"] == 0.88
    assert r.extractor == "azure-di"


def test_build_extractor_selection():
    s = Settings(_env_file=None, extractor_mode="auto")
    assert build_extractor(s).name == "offline-heuristic"
    with pytest.raises(ExtractionError):
        build_extractor(Settings(_env_file=None, extractor_mode="azure"))
    s2 = Settings(
        _env_file=None,
        extractor_mode="auto",
        azure_di_endpoint="https://example.cognitiveservices.azure.com/",
        azure_di_key="fake-key-for-test",
    )
    assert build_extractor(s2).name == "azure-di"  # client construction makes no network call
