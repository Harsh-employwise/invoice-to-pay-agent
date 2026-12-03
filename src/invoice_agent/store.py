"""In-memory invoice repository with an append-only audit trail.

Swap for a database-backed implementation in production; the interface is intentionally small.
"""

from __future__ import annotations

import threading
from typing import Any

from invoice_agent.models import AuditEvent, InvoiceRecord, InvoiceStatus, utcnow


class InvoiceStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._items: dict[str, InvoiceRecord] = {}

    def save(self, record: InvoiceRecord) -> InvoiceRecord:
        with self._lock:
            record.updated_at = utcnow()
            self._items[record.id] = record
            return record

    def get(self, invoice_id: str) -> InvoiceRecord | None:
        with self._lock:
            rec = self._items.get(invoice_id)
            return rec.model_copy(deep=True) if rec else None

    def list(self, status: InvoiceStatus | None = None) -> list[InvoiceRecord]:
        with self._lock:
            items = [r for r in self._items.values() if status is None or r.status == status]
            return sorted((r.model_copy(deep=True) for r in items), key=lambda r: r.created_at)

    @staticmethod
    def audit(record: InvoiceRecord, actor: str, action: str, **detail: Any) -> None:
        record.audit.append(AuditEvent(actor=actor, action=action, detail=detail))
