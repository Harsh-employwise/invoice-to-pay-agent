from __future__ import annotations

from decimal import Decimal

from conftest import make_extraction, make_invoice
from invoice_agent.models import ExceptionCode as EC
from invoice_agent.models import MatchIssue, MatchResult, Route, RoutingDecision
from invoice_agent.routing import approver_for, decide_route, enforce_policy

THRESHOLD = Decimal("25000")


def decide(ext=None, match=None, threshold=THRESHOLD, min_conf=0.7):
    return decide_route(
        ext or make_extraction(), match or MatchResult(matched=True), threshold, min_conf
    )


def test_clean_invoice_auto_approved():
    d = decide()
    assert d.route == Route.AUTO_APPROVE
    assert d.exception_codes == []


def test_high_value_routes_to_manager_with_reason():
    ext = make_extraction(make_invoice(total=Decimal("30000")))
    d = decide(ext)
    assert d.route == Route.HUMAN_REVIEW
    assert d.approver_role == "ap_manager"
    assert "high-value" in d.reason and "30000" in d.reason


def test_high_value_threshold_is_configurable():
    assert decide(threshold=Decimal("500")).route == Route.HUMAN_REVIEW


def test_match_issue_produces_reason_and_owner():
    m = MatchResult(
        matched=False,
        issues=[MatchIssue(code=EC.PRICE_VARIANCE, message="SKU-B: billed 110 vs PO 100.")],
    )
    d = decide(match=m)
    assert d.route == Route.HUMAN_REVIEW
    assert d.approver_role == "purchasing_buyer"
    assert "SKU-B: billed 110 vs PO 100." in d.reason
    assert d.exception_codes == [EC.PRICE_VARIANCE]


def test_missing_required_fields():
    ext = make_extraction(make_invoice(invoice_number=None, total=None))
    d = decide(ext)
    assert EC.EXTRACTION_INCOMPLETE in d.exception_codes
    assert "invoice_number" in d.reason and "total" in d.reason


def test_low_confidence_routes_to_review():
    d = decide(make_extraction(conf=0.5))
    assert d.exception_codes == [EC.LOW_CONFIDENCE]


def test_approver_priority():
    assert approver_for({EC.DUPLICATE_INVOICE, EC.HIGH_VALUE}) == "ap_duplicate_desk"
    assert approver_for({EC.VENDOR_INACTIVE}) == "vendor_master_team"
    assert approver_for({EC.TOTAL_MISMATCH}) == "ap_clerk"


def test_guardrail_blocks_agent_auto_approval_of_exception():
    policy = RoutingDecision(
        route=Route.HUMAN_REVIEW,
        reason="Needs human review: price variance.",
        approver_role="purchasing_buyer",
        exception_codes=[EC.PRICE_VARIANCE],
    )
    proposed = RoutingDecision(route=Route.AUTO_APPROVE, reason="looks fine", decided_by="llm")
    final = enforce_policy(proposed, policy)
    assert final.route == Route.HUMAN_REVIEW
    assert final.decided_by == "llm+policy_override"
    assert "overridden by policy guardrail" in final.reason


def test_agent_may_escalate_clean_invoice():
    policy = RoutingDecision(route=Route.AUTO_APPROVE, reason="ok")
    proposed = RoutingDecision(route=Route.HUMAN_REVIEW, reason="Vendor bank details changed.")
    final = enforce_policy(proposed, policy)
    assert final.route == Route.HUMAN_REVIEW
    assert final.reason == "Vendor bank details changed."
    assert final.approver_role == "ap_clerk"


def test_agreeing_auto_approval_passes_through():
    policy = RoutingDecision(route=Route.AUTO_APPROVE, reason="ok")
    proposed = RoutingDecision(route=Route.AUTO_APPROVE, reason="all matched", decided_by="llm")
    assert enforce_policy(proposed, policy) == proposed
