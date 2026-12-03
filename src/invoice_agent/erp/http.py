"""HTTP ERP client (talks to the mock ERP router, or any ERP facade with the same contract)."""

from __future__ import annotations

from urllib.parse import quote

import httpx
from pydantic import TypeAdapter

from invoice_agent.erp.base import ERPError
from invoice_agent.models import GoodsReceipt, PostedInvoice, PurchaseOrder, Vendor

_GRN_LIST = TypeAdapter(list[GoodsReceipt])
_POSTED_LIST = TypeAdapter(list[PostedInvoice])


class HttpERPClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        retries: int = 2,
        client: httpx.Client | None = None,
    ) -> None:
        transport = httpx.HTTPTransport(retries=retries)
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport
        )

    def _get(self, path: str, params: dict | None = None) -> httpx.Response | None:
        try:
            resp = self._client.get(path, params=params)
        except httpx.HTTPError as exc:
            raise ERPError(f"ERP request failed: {exc}") from exc
        if resp.status_code == 404:
            return None
        if resp.is_error:
            raise ERPError(f"ERP returned HTTP {resp.status_code} for {path}")
        return resp

    def get_vendor(self, vendor_id: str) -> Vendor | None:
        r = self._get(f"/vendors/{quote(vendor_id, safe='')}")
        return Vendor.model_validate(r.json()) if r else None

    def find_vendor_by_name(self, name: str) -> Vendor | None:
        r = self._get("/vendors", params={"name": name})
        if not r:
            return None
        items = r.json()
        return Vendor.model_validate(items[0]) if items else None

    def get_purchase_order(self, po_number: str) -> PurchaseOrder | None:
        r = self._get(f"/purchase-orders/{quote(po_number, safe='')}")
        return PurchaseOrder.model_validate(r.json()) if r else None

    def get_goods_receipts(self, po_number: str) -> list[GoodsReceipt]:
        r = self._get("/goods-receipts", params={"po_number": po_number})
        return _GRN_LIST.validate_python(r.json()) if r else []

    def list_posted_invoices(self, vendor_id: str) -> list[PostedInvoice]:
        r = self._get("/posted-invoices", params={"vendor_id": vendor_id})
        return _POSTED_LIST.validate_python(r.json()) if r else []

    def register_invoice(self, invoice: PostedInvoice) -> None:
        try:
            resp = self._client.post("/posted-invoices", json=invoice.model_dump(mode="json"))
        except httpx.HTTPError as exc:
            raise ERPError(f"ERP request failed: {exc}") from exc
        if resp.is_error:
            raise ERPError(f"ERP returned HTTP {resp.status_code} registering invoice")
