"""Thread-safe in-memory ERP used for offline runs, tests, evaluation and the mock API."""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Iterable

from invoice_agent.erp.base import normalize_name
from invoice_agent.models import GoodsReceipt, PostedInvoice, PurchaseOrder, Vendor


class InMemoryERP:
    def __init__(
        self,
        vendors: Iterable[Vendor] = (),
        purchase_orders: Iterable[PurchaseOrder] = (),
        goods_receipts: Iterable[GoodsReceipt] = (),
        posted_invoices: Iterable[PostedInvoice] = (),
    ) -> None:
        self._lock = threading.RLock()
        self._vendors: dict[str, Vendor] = {}
        self._pos: dict[str, PurchaseOrder] = {}
        self._grns: dict[str, list[GoodsReceipt]] = defaultdict(list)
        self._posted: dict[str, list[PostedInvoice]] = defaultdict(list)
        for v in vendors:
            self.add_vendor(v)
        for po in purchase_orders:
            self.add_purchase_order(po)
        for g in goods_receipts:
            self.add_goods_receipt(g)
        for p in posted_invoices:
            self.register_invoice(p)

    # --- writes ---------------------------------------------------------------------
    def add_vendor(self, vendor: Vendor) -> None:
        with self._lock:
            self._vendors[vendor.vendor_id] = vendor

    def add_purchase_order(self, po: PurchaseOrder) -> None:
        with self._lock:
            self._pos[po.po_number] = po

    def add_goods_receipt(self, grn: GoodsReceipt) -> None:
        with self._lock:
            self._grns[grn.po_number].append(grn)

    def register_invoice(self, invoice: PostedInvoice) -> None:
        with self._lock:
            self._posted[invoice.vendor_id].append(invoice)

    def unregister_invoice(self, invoice_ref: str) -> None:
        with self._lock:
            for vid, items in self._posted.items():
                self._posted[vid] = [p for p in items if p.invoice_ref != invoice_ref]

    # --- reads ----------------------------------------------------------------------
    def get_vendor(self, vendor_id: str) -> Vendor | None:
        with self._lock:
            return self._vendors.get(vendor_id)

    def find_vendor_by_name(self, name: str) -> Vendor | None:
        target = normalize_name(name)
        with self._lock:
            for v in self._vendors.values():
                if normalize_name(v.name) == target:
                    return v
        return None

    def list_vendors(self) -> list[Vendor]:
        with self._lock:
            return list(self._vendors.values())

    def get_purchase_order(self, po_number: str) -> PurchaseOrder | None:
        with self._lock:
            return self._pos.get(po_number)

    def get_goods_receipts(self, po_number: str) -> list[GoodsReceipt]:
        with self._lock:
            return list(self._grns.get(po_number, []))

    def list_posted_invoices(self, vendor_id: str) -> list[PostedInvoice]:
        with self._lock:
            return list(self._posted.get(vendor_id, []))
