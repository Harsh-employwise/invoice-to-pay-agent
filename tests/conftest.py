from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from invoice_agent.agent import PolicyAgent
from invoice_agent.config import Settings
from invoice_agent.erp import InMemoryERP
from invoice_agent.extraction import OfflineExtractor
from invoice_agent.models import (
    ExtractionResult,
    GoodsReceipt,
    GRLine,
    Invoice,
    InvoiceLine,
    POLine,
    PurchaseOrder,
    Vendor,
)
from invoice_agent.pipeline import InvoiceProcessor

D = Decimal


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        extractor_mode="offline",
        agent_mode="policy",
        seed_demo_data=False,
        log_json=False,
        log_level="WARNING",
    )


def make_vendor(vid: str = "V1", active: bool = True, currency: str = "USD") -> Vendor:
    return Vendor(vendor_id=vid, name=f"Vendor {vid} Inc.", currency=currency, active=active)


def make_po(po_number: str = "PO-1", vendor_id: str = "V1", currency: str = "USD") -> PurchaseOrder:
    return PurchaseOrder(
        po_number=po_number,
        vendor_id=vendor_id,
        currency=currency,
        lines=[
            POLine(line_no=1, sku="SKU-A", quantity=D(10), unit_price=D("20.00")),
            POLine(line_no=2, sku="SKU-B", quantity=D(5), unit_price=D("100.00")),
        ],
    )


def make_grn(po_number: str = "PO-1", qty_a: str = "10", qty_b: str = "5") -> GoodsReceipt:
    return GoodsReceipt(
        grn_number=f"GRN-{po_number}",
        po_number=po_number,
        received_date=date(2026, 3, 1),
        lines=[
            GRLine(sku="SKU-A", quantity_received=D(qty_a)),
            GRLine(sku="SKU-B", quantity_received=D(qty_b)),
        ],
    )


def make_invoice(**overrides) -> Invoice:
    lines = overrides.pop(
        "lines",
        [
            InvoiceLine(sku="SKU-A", quantity=D(10), unit_price=D("20.00"), amount=D("200.00")),
            InvoiceLine(sku="SKU-B", quantity=D(5), unit_price=D("100.00"), amount=D("500.00")),
        ],
    )
    subtotal = sum((ln.amount or D(0) for ln in lines), D(0))
    base = dict(
        invoice_number="INV-1001",
        vendor_id="V1",
        vendor_name="Vendor V1 Inc.",
        po_number="PO-1",
        invoice_date=date(2026, 3, 2),
        currency="USD",
        subtotal=subtotal,
        tax=D("0.00"),
        total=subtotal,
        lines=lines,
    )
    base.update(overrides)
    return Invoice(**base)


def make_extraction(inv: Invoice | None = None, conf: float = 0.95) -> ExtractionResult:
    inv = inv or make_invoice()
    fields = [f for f, v in inv.model_dump().items() if v not in (None, [], "") and f != "lines"]
    c = {f: conf for f in fields}
    if inv.lines:
        c["line_items"] = conf
    return ExtractionResult(invoice=inv, field_confidence=c, extractor="test")


@pytest.fixture
def erp() -> InMemoryERP:
    return InMemoryERP(
        vendors=[make_vendor("V1"), make_vendor("V2", active=False), make_vendor("V3")],
        purchase_orders=[make_po("PO-1"), make_po("PO-2", vendor_id="V3")],
        goods_receipts=[make_grn("PO-1")],
    )


@pytest.fixture
def processor(erp: InMemoryERP, settings: Settings) -> InvoiceProcessor:
    return InvoiceProcessor(OfflineExtractor(), erp, PolicyAgent(), settings)


LAYOUT_A = """INVOICE
Vendor: Vendor V1 Inc.
Vendor ID: V1
Invoice No: INV-1001
Invoice Date: 2026-03-02
PO Number: PO-1
Currency: USD

SKU | Description | Qty | Unit Price | Amount
SKU-A | Widget | 10 | 20.00 | 200.00
SKU-B | Gadget | 5 | 100.00 | 500.00

Subtotal: 700.00
Tax: 0.00
Total Due: 700.00
"""
