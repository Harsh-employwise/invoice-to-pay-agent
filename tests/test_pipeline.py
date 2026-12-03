from __future__ import annotations

import pytest

from conftest import LAYOUT_A
from invoice_agent.models import ExceptionCode as EC
from invoice_agent.models import InvoiceStatus
from invoice_agent.pipeline import InvalidTransition, InvoiceNotFound


def test_clean_invoice_is_touchless_with_audit(processor):
    rec = processor.process(LAYOUT_A.encode(), filename="a.txt")
    assert rec.status == InvoiceStatus.AUTO_APPROVED
    assert rec.match.matched
    assert rec.agent == "policy-agent"
    assert [e.action for e in rec.audit] == ["received", "extracted", "routed"]
    assert rec.audit[-1].detail["route"] == "auto_approve"
    assert processor.get(rec.id).status == InvoiceStatus.AUTO_APPROVED


def test_exception_goes_to_review_with_reason(processor):
    doc = LAYOUT_A.replace("PO Number: PO-1", "PO Number: PO-999")
    rec = processor.process(doc.encode())
    assert rec.status == InvoiceStatus.PENDING_REVIEW
    assert EC.MISSING_PO in rec.decision.exception_codes
    assert "PO-999 was not found" in rec.decision.reason


def test_resubmission_is_flagged_as_duplicate(processor):
    first = processor.process(LAYOUT_A.encode())
    second = processor.process(LAYOUT_A.replace("INV-1001", "INV 1001").encode())
    assert first.status == InvoiceStatus.AUTO_APPROVED
    assert second.status == InvoiceStatus.PENDING_REVIEW
    assert EC.DUPLICATE_INVOICE in second.decision.exception_codes
    assert first.id in second.decision.reason
    assert second.decision.approver_role == "ap_duplicate_desk"


def test_approve_and_reject_lifecycle(processor):
    doc = LAYOUT_A.replace("Vendor ID: V1", "Vendor ID: V2")  # inactive vendor
    rec = processor.process(doc.encode())
    assert rec.status == InvoiceStatus.PENDING_REVIEW
    approved = processor.approve(rec.id, "jane.doe", "Vendor reactivated")
    assert approved.status == InvoiceStatus.APPROVED
    assert approved.audit[-1].actor == "jane.doe"
    with pytest.raises(InvalidTransition):
        processor.reject(rec.id, "bob", "too late")


def test_cannot_approve_touchless_or_unknown(processor):
    rec = processor.process(LAYOUT_A.encode())
    with pytest.raises(InvalidTransition):
        processor.approve(rec.id, "jane")
    with pytest.raises(InvoiceNotFound):
        processor.approve("inv_missing", "jane")


def test_rejected_invoice_can_be_resubmitted_without_duplicate_flag(processor):
    bad = LAYOUT_A.replace("PO Number: PO-1", "PO Number: PO-999")
    rec = processor.process(bad.encode())
    processor.reject(rec.id, "jane", "Wrong PO; vendor will re-issue.")
    fixed = processor.process(LAYOUT_A.encode())
    assert fixed.status == InvoiceStatus.AUTO_APPROVED


def test_extraction_failure_is_recorded(processor):
    rec = processor.process(b"\xff\xfe%PDF-binary")
    assert rec.status == InvoiceStatus.FAILED
    assert "extraction failed" in rec.error
    assert rec.audit[-1].action == "failed"


def test_vendor_resolved_by_name_when_id_missing(processor):
    doc = LAYOUT_A.replace("Vendor ID: V1\n", "")
    rec = processor.process(doc.encode())
    assert rec.extraction.invoice.vendor_id == "V1"
    assert "vendor_resolved_by_name" in [e.action for e in rec.audit]
    assert rec.status == InvoiceStatus.AUTO_APPROVED


def test_agent_crash_does_not_lose_invoice(processor):
    class Crashy:
        name = "crashy"

        def run(self, executor):
            raise ValueError("bug")

    processor.agent = Crashy()
    rec = processor.process(LAYOUT_A.encode())
    assert rec.status == InvoiceStatus.PENDING_REVIEW
    assert EC.AGENT_NO_DECISION in rec.decision.exception_codes
    assert "agent_error" in [e.action for e in rec.audit]


def test_store_list_filters_by_status(processor):
    processor.process(LAYOUT_A.encode())
    processor.process(LAYOUT_A.encode())  # duplicate -> pending
    assert len(processor.store.list()) == 2
    assert len(processor.store.list(InvoiceStatus.PENDING_REVIEW)) == 1
