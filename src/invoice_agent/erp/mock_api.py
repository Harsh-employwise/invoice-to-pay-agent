"""FastAPI router exposing an :class:`InMemoryERP` as a mock ERP REST API."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status

from invoice_agent.erp.memory import InMemoryERP
from invoice_agent.models import GoodsReceipt, PostedInvoice, PurchaseOrder, Vendor


def build_erp_router(erp: InMemoryERP) -> APIRouter:
    router = APIRouter(prefix="/erp", tags=["mock-erp"])

    @router.get("/vendors", response_model=list[Vendor])
    def list_vendors(name: str | None = Query(default=None)) -> list[Vendor]:
        if name:
            v = erp.find_vendor_by_name(name)
            return [v] if v else []
        return erp.list_vendors()

    @router.get("/vendors/{vendor_id}", response_model=Vendor)
    def get_vendor(vendor_id: str) -> Vendor:
        v = erp.get_vendor(vendor_id)
        if v is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"vendor {vendor_id} not found")
        return v

    @router.get("/purchase-orders/{po_number}", response_model=PurchaseOrder)
    def get_po(po_number: str) -> PurchaseOrder:
        po = erp.get_purchase_order(po_number)
        if po is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"PO {po_number} not found")
        return po

    @router.get("/goods-receipts", response_model=list[GoodsReceipt])
    def get_grns(po_number: str = Query(...)) -> list[GoodsReceipt]:
        return erp.get_goods_receipts(po_number)

    @router.get("/posted-invoices", response_model=list[PostedInvoice])
    def get_posted(vendor_id: str = Query(...)) -> list[PostedInvoice]:
        return erp.list_posted_invoices(vendor_id)

    @router.post("/posted-invoices", status_code=status.HTTP_201_CREATED)
    def post_invoice(invoice: PostedInvoice) -> dict[str, str]:
        erp.register_invoice(invoice)
        return {"status": "registered", "invoice_ref": invoice.invoice_ref}

    return router
