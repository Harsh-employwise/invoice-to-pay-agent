"""Domain models shared across extraction, ERP, matching, routing and the API."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------------------
# Invoice (as extracted from a document)
# --------------------------------------------------------------------------------------
class InvoiceLine(BaseModel):
    sku: str | None = None
    description: str | None = None
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    amount: Decimal | None = None


class Invoice(BaseModel):
    invoice_number: str | None = None
    vendor_id: str | None = None
    vendor_name: str | None = None
    po_number: str | None = None
    invoice_date: date | None = None
    currency: str | None = None
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    total: Decimal | None = None
    lines: list[InvoiceLine] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    invoice: Invoice
    field_confidence: dict[str, float] = Field(default_factory=dict)
    extractor: str
    warnings: list[str] = Field(default_factory=list)

    @property
    def min_confidence(self) -> float:
        return min(self.field_confidence.values()) if self.field_confidence else 0.0


# --------------------------------------------------------------------------------------
# ERP master / transactional data
# --------------------------------------------------------------------------------------
class Vendor(BaseModel):
    vendor_id: str
    name: str
    currency: str = "USD"
    active: bool = True


class POLine(BaseModel):
    line_no: int
    sku: str
    description: str = ""
    quantity: Decimal
    unit_price: Decimal


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    currency: str = "USD"
    status: str = "open"
    lines: list[POLine]


class GRLine(BaseModel):
    sku: str
    quantity_received: Decimal


class GoodsReceipt(BaseModel):
    grn_number: str
    po_number: str
    received_date: date
    lines: list[GRLine]


class PostedInvoice(BaseModel):
    """An invoice already known to the ERP / AP ledger (used for duplicate detection)."""

    invoice_ref: str
    vendor_id: str
    invoice_number: str
    total: Decimal | None = None
    invoice_date: date | None = None
    po_number: str | None = None


# --------------------------------------------------------------------------------------
# Matching / routing
# --------------------------------------------------------------------------------------
class ExceptionCode(StrEnum):
    EXTRACTION_INCOMPLETE = "EXTRACTION_INCOMPLETE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    MISSING_PO = "MISSING_PO"
    PO_CLOSED = "PO_CLOSED"
    VENDOR_UNKNOWN = "VENDOR_UNKNOWN"
    VENDOR_INACTIVE = "VENDOR_INACTIVE"
    VENDOR_MISMATCH = "VENDOR_MISMATCH"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    DUPLICATE_INVOICE = "DUPLICATE_INVOICE"
    MISSING_GOODS_RECEIPT = "MISSING_GOODS_RECEIPT"
    LINE_NOT_ON_PO = "LINE_NOT_ON_PO"
    INVALID_LINE = "INVALID_LINE"
    PRICE_VARIANCE = "PRICE_VARIANCE"
    QTY_EXCEEDS_RECEIVED = "QTY_EXCEEDS_RECEIVED"
    QTY_EXCEEDS_ORDERED = "QTY_EXCEEDS_ORDERED"
    TOTAL_MISMATCH = "TOTAL_MISMATCH"
    HIGH_VALUE = "HIGH_VALUE"
    AGENT_NO_DECISION = "AGENT_NO_DECISION"


class MatchIssue(BaseModel):
    code: ExceptionCode
    message: str
    line_sku: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class LineMatch(BaseModel):
    sku: str | None
    invoiced_qty: Decimal | None
    ordered_qty: Decimal | None
    received_qty: Decimal | None
    invoiced_price: Decimal | None
    po_price: Decimal | None
    matched: bool


class MatchResult(BaseModel):
    matched: bool
    issues: list[MatchIssue] = Field(default_factory=list)
    lines: list[LineMatch] = Field(default_factory=list)

    @property
    def codes(self) -> set[ExceptionCode]:
        return {i.code for i in self.issues}


class Route(StrEnum):
    AUTO_APPROVE = "auto_approve"
    HUMAN_REVIEW = "human_review"


class RoutingDecision(BaseModel):
    route: Route
    reason: str
    approver_role: str | None = None
    exception_codes: list[ExceptionCode] = Field(default_factory=list)
    decided_by: str = "policy"


# --------------------------------------------------------------------------------------
# Lifecycle / audit
# --------------------------------------------------------------------------------------
class InvoiceStatus(StrEnum):
    RECEIVED = "received"
    AUTO_APPROVED = "auto_approved"
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    FAILED = "failed"


class AuditEvent(BaseModel):
    at: datetime = Field(default_factory=utcnow)
    actor: str
    action: str
    detail: dict[str, Any] = Field(default_factory=dict)


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict[str, Any]
    ok: bool
    result_summary: str


class InvoiceRecord(BaseModel):
    id: str
    status: InvoiceStatus
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    source_filename: str | None = None
    extraction: ExtractionResult | None = None
    match: MatchResult | None = None
    decision: RoutingDecision | None = None
    agent: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    audit: list[AuditEvent] = Field(default_factory=list)
    error: str | None = None
