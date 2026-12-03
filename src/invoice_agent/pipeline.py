"""End-to-end invoice processing: extract -> enrich -> agent (3-way match) -> route -> audit."""

from __future__ import annotations

import logging
import threading
import uuid

from invoice_agent.agent import Agent
from invoice_agent.agent.tools import ToolContext, ToolExecutor
from invoice_agent.config import Settings
from invoice_agent.erp.base import ERPClient, ERPError
from invoice_agent.extraction.base import ExtractionError, InvoiceExtractor
from invoice_agent.models import (
    ExceptionCode,
    ExtractionResult,
    InvoiceRecord,
    InvoiceStatus,
    PostedInvoice,
    Route,
    RoutingDecision,
)
from invoice_agent.routing import enforce_policy
from invoice_agent.store import InvoiceStore

logger = logging.getLogger(__name__)

SYSTEM_ACTOR = "system"


class InvoiceNotFound(LookupError):
    pass


class InvalidTransition(ValueError):
    pass


class InvoiceProcessor:
    def __init__(
        self,
        extractor: InvoiceExtractor,
        erp: ERPClient,
        agent: Agent,
        settings: Settings,
        store: InvoiceStore | None = None,
    ) -> None:
        self.extractor = extractor
        self.erp = erp
        self.agent = agent
        self.settings = settings
        self.store = store or InvoiceStore()
        self._transition_lock = threading.Lock()

    # ------------------------------------------------------------------------------
    def process(
        self,
        document: bytes,
        content_type: str = "text/plain",
        filename: str | None = None,
        invoice_id: str | None = None,
    ) -> InvoiceRecord:
        rec = InvoiceRecord(
            id=invoice_id or f"inv_{uuid.uuid4().hex[:12]}",
            status=InvoiceStatus.RECEIVED,
            source_filename=filename,
        )
        self.store.audit(
            rec, SYSTEM_ACTOR, "received", content_type=content_type, bytes=len(document)
        )

        try:
            extraction = self.extractor.extract(document, content_type)
        except ExtractionError as exc:
            return self._fail(rec, f"extraction failed: {exc}")
        except Exception as exc:  # extractor bug: keep the record for audit instead of a 500
            logger.exception("extractor_crashed", extra={"invoice_id": rec.id})
            return self._fail(rec, f"extraction failed unexpectedly: {type(exc).__name__}")
        rec.extraction = extraction
        self.store.audit(
            rec,
            extraction.extractor,
            "extracted",
            min_confidence=round(extraction.min_confidence, 3),
            warnings=extraction.warnings,
        )

        try:
            self._enrich(rec, extraction)
            executor = ToolExecutor(ToolContext(rec.id, extraction, self.erp, self.settings))
            try:
                self.agent.run(executor)
            except ERPError:
                raise
            except Exception as exc:  # agent bugs/LLM failures must not lose the invoice
                logger.exception("agent_failed", extra={"invoice_id": rec.id})
                self.store.audit(rec, self.agent.name, "agent_error", error=str(exc))
            if executor.match_result is None:
                executor.compute_match()
            policy = executor.policy_decision()
        except ERPError as exc:
            return self._fail(rec, f"ERP unavailable: {exc}")

        proposed = executor.proposed_decision or RoutingDecision(
            route=Route.HUMAN_REVIEW,
            reason="Agent did not reach a routing decision. " + policy.reason,
            approver_role=policy.approver_role or "ap_clerk",
            exception_codes=[ExceptionCode.AGENT_NO_DECISION, *policy.exception_codes],
            decided_by=self.agent.name,
        )
        decision = enforce_policy(proposed, policy)

        rec.match = executor.match_result
        rec.decision = decision
        rec.agent = self.agent.name
        rec.tool_calls = executor.calls
        rec.status = (
            InvoiceStatus.AUTO_APPROVED
            if decision.route == Route.AUTO_APPROVE
            else InvoiceStatus.PENDING_REVIEW
        )
        self.store.audit(
            rec,
            decision.decided_by,
            "routed",
            route=decision.route.value,
            reason=decision.reason,
            approver_role=decision.approver_role,
            exception_codes=[c.value for c in decision.exception_codes],
            tool_calls=len(executor.calls),
        )
        self._register(rec, extraction)
        self.store.save(rec)
        logger.info(
            "invoice_processed",
            extra={
                "invoice_id": rec.id,
                "status": rec.status.value,
                "route": decision.route.value,
                "exception_codes": [c.value for c in decision.exception_codes],
                "agent": self.agent.name,
            },
        )
        return rec

    # ------------------------------------------------------------------------------
    def approve(self, invoice_id: str, approver: str, comment: str | None = None) -> InvoiceRecord:
        with self._transition_lock:
            rec = self._pending(invoice_id)
            rec.status = InvoiceStatus.APPROVED
            self.store.audit(rec, approver, "approved", comment=comment)
            saved = self.store.save(rec)
        logger.info("invoice_approved", extra={"invoice_id": invoice_id, "approver": approver})
        return saved

    def reject(self, invoice_id: str, approver: str, reason: str) -> InvoiceRecord:
        with self._transition_lock:
            rec = self._pending(invoice_id)
            rec.status = InvoiceStatus.REJECTED
            self.store.audit(rec, approver, "rejected", reason=reason)
            saved = self.store.save(rec)
        unregister = getattr(self.erp, "unregister_invoice", None)
        if callable(unregister):
            unregister(invoice_id)  # a corrected re-submission must not be flagged as duplicate
        logger.info("invoice_rejected", extra={"invoice_id": invoice_id, "approver": approver})
        return saved

    def get(self, invoice_id: str) -> InvoiceRecord:
        rec = self.store.get(invoice_id)
        if rec is None:
            raise InvoiceNotFound(invoice_id)
        return rec

    # ------------------------------------------------------------------------------
    def _pending(self, invoice_id: str) -> InvoiceRecord:
        rec = self.get(invoice_id)
        if rec.status != InvoiceStatus.PENDING_REVIEW:
            raise InvalidTransition(
                f"Invoice {invoice_id} is '{rec.status.value}'; only pending_review invoices "
                "can be approved or rejected."
            )
        return rec

    def _enrich(self, rec: InvoiceRecord, extraction: ExtractionResult) -> None:
        inv = extraction.invoice
        if inv.vendor_id or not inv.vendor_name:
            return
        vendor = self.erp.find_vendor_by_name(inv.vendor_name)
        if vendor:
            inv.vendor_id = vendor.vendor_id
            extraction.field_confidence["vendor_id"] = min(
                extraction.field_confidence.get("vendor_name", 0.9), 0.9
            )
            self.store.audit(
                rec, SYSTEM_ACTOR, "vendor_resolved_by_name", vendor_id=vendor.vendor_id
            )

    def _register(self, rec: InvoiceRecord, extraction: ExtractionResult) -> None:
        inv = extraction.invoice
        if not (inv.vendor_id and inv.invoice_number):
            return
        try:
            self.erp.register_invoice(
                PostedInvoice(
                    invoice_ref=rec.id,
                    vendor_id=inv.vendor_id,
                    invoice_number=inv.invoice_number,
                    total=inv.total,
                    invoice_date=inv.invoice_date,
                    po_number=inv.po_number,
                )
            )
        except ERPError as exc:
            logger.warning(
                "ledger_register_failed", extra={"invoice_id": rec.id, "error": str(exc)}
            )

    def _fail(self, rec: InvoiceRecord, error: str) -> InvoiceRecord:
        rec.status = InvoiceStatus.FAILED
        rec.error = error
        self.store.audit(rec, SYSTEM_ACTOR, "failed", error=error)
        logger.warning("invoice_failed", extra={"invoice_id": rec.id, "error": error})
        return self.store.save(rec)
