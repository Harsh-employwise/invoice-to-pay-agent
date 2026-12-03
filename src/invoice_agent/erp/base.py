"""ERP client interface."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from invoice_agent.models import GoodsReceipt, PostedInvoice, PurchaseOrder, Vendor


class ERPError(RuntimeError):
    """ERP unavailable or returned an unexpected response."""


@runtime_checkable
class ERPClient(Protocol):
    def get_vendor(self, vendor_id: str) -> Vendor | None: ...

    def find_vendor_by_name(self, name: str) -> Vendor | None: ...

    def get_purchase_order(self, po_number: str) -> PurchaseOrder | None: ...

    def get_goods_receipts(self, po_number: str) -> list[GoodsReceipt]: ...

    def list_posted_invoices(self, vendor_id: str) -> list[PostedInvoice]: ...

    def register_invoice(self, invoice: PostedInvoice) -> None: ...


def normalize_name(name: str) -> str:
    return " ".join(name.lower().replace(",", " ").replace(".", " ").split())
