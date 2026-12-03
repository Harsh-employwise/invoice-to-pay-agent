"""Azure AI Document Intelligence extractor (``prebuilt-invoice`` model).

The SDK is imported lazily so the package works without it being configured. The field
mapping (:func:`map_invoice_document`) only relies on attribute access, so it can be unit
tested with simple fakes instead of live Azure responses.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from invoice_agent.extraction.base import ExtractionError
from invoice_agent.models import ExtractionResult, Invoice, InvoiceLine

logger = logging.getLogger(__name__)

# prebuilt-invoice field name -> our Invoice attribute
_HEADER_FIELDS = {
    "InvoiceId": "invoice_number",
    "VendorName": "vendor_name",
    "PurchaseOrder": "po_number",
    "InvoiceDate": "invoice_date",
    "SubTotal": "subtotal",
    "TotalTax": "tax",
    "InvoiceTotal": "total",
}


def _field_value(field: Any) -> Any:
    """Return the typed value of a DocumentField (string/date/number/currency)."""
    if field is None:
        return None
    for attr in ("value_currency", "value_date", "value_number", "value_string"):
        val = getattr(field, attr, None)
        if val is not None:
            if attr == "value_currency":
                return getattr(val, "amount", None)
            return val
    return getattr(field, "content", None)


def _to_decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except Exception:  # pragma: no cover - defensive
        return None


def map_invoice_document(doc: Any, vendor_id_field: str = "VendorTaxId") -> ExtractionResult:
    """Map an ``AnalyzedDocument`` from prebuilt-invoice to our :class:`ExtractionResult`."""
    fields: dict[str, Any] = dict(getattr(doc, "fields", None) or {})
    inv = Invoice()
    conf: dict[str, float] = {}

    for di_name, attr in _HEADER_FIELDS.items():
        f = fields.get(di_name)
        val = _field_value(f)
        if val is None:
            continue
        if attr in {"subtotal", "tax", "total"}:
            val = _to_decimal(val)
        elif isinstance(val, str):
            val = val.strip()
        setattr(inv, attr, val)
        conf[attr] = float(getattr(f, "confidence", None) or 0.0)

    total_field = fields.get("InvoiceTotal")
    cur = getattr(getattr(total_field, "value_currency", None), "currency_code", None)
    if cur:
        inv.currency = cur
        conf["currency"] = conf.get("total", 0.0)

    vid = fields.get(vendor_id_field)
    if _field_value(vid):
        inv.vendor_id = str(_field_value(vid)).strip()
        conf["vendor_id"] = float(getattr(vid, "confidence", None) or 0.0)

    items = fields.get("Items")
    line_conf: list[float] = []
    for item in getattr(items, "value_array", None) or []:
        obj = getattr(item, "value_object", None) or {}
        inv.lines.append(
            InvoiceLine(
                sku=_field_value(obj.get("ProductCode")),
                description=_field_value(obj.get("Description")),
                quantity=_to_decimal(_field_value(obj.get("Quantity"))),
                unit_price=_to_decimal(_field_value(obj.get("UnitPrice"))),
                amount=_to_decimal(_field_value(obj.get("Amount"))),
            )
        )
        line_conf.append(float(getattr(item, "confidence", None) or 0.0))
    if line_conf:
        conf["line_items"] = min(line_conf)

    return ExtractionResult(invoice=inv, field_confidence=conf, extractor="azure-di")


class AzureDocumentIntelligenceExtractor:
    name = "azure-di"

    def __init__(self, endpoint: str, key: str, model_id: str = "prebuilt-invoice") -> None:
        try:
            from azure.ai.documentintelligence import DocumentIntelligenceClient
            from azure.core.credentials import AzureKeyCredential
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise ExtractionError("azure-ai-documentintelligence is not installed") from exc
        self._client = DocumentIntelligenceClient(endpoint, AzureKeyCredential(key))
        self._model_id = model_id

    def extract(
        self, document: bytes, content_type: str = "application/octet-stream"
    ) -> ExtractionResult:
        try:
            poller = self._client.begin_analyze_document(
                self._model_id, body=document, content_type="application/octet-stream"
            )
            result = poller.result()
        except Exception as exc:
            logger.exception("azure_di_failed")
            raise ExtractionError(f"Azure Document Intelligence call failed: {exc}") from exc
        docs = getattr(result, "documents", None) or []
        if not docs:
            raise ExtractionError("Document Intelligence returned no invoice document")
        return map_invoice_document(docs[0])
