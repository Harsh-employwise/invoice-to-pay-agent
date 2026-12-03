"""Routing policy: touchless auto-approval vs human review with an explicit reason.

The policy is deliberately conservative and is the final authority: an LLM agent may
*escalate* an invoice to a human, but it can never auto-approve an invoice that this policy
says needs review (see ``enforce_policy``).
"""

from __future__ import annotations

from decimal import Decimal

from invoice_agent.models import (
    ExceptionCode,
    ExtractionResult,
    MatchIssue,
    MatchResult,
    Route,
    RoutingDecision,
)

REQUIRED_FIELDS = ("invoice_number", "vendor_id", "total", "currency")

# Which team owns which kind of exception (first match wins, in priority order).
_APPROVER_BY_CODE: list[tuple[set[ExceptionCode], str]] = [
    ({ExceptionCode.DUPLICATE_INVOICE}, "ap_duplicate_desk"),
    (
        {
            ExceptionCode.VENDOR_UNKNOWN,
            ExceptionCode.VENDOR_INACTIVE,
            ExceptionCode.VENDOR_MISMATCH,
        },
        "vendor_master_team",
    ),
    (
        {
            ExceptionCode.PRICE_VARIANCE,
            ExceptionCode.QTY_EXCEEDS_ORDERED,
            ExceptionCode.QTY_EXCEEDS_RECEIVED,
            ExceptionCode.LINE_NOT_ON_PO,
            ExceptionCode.MISSING_GOODS_RECEIPT,
            ExceptionCode.PO_CLOSED,
        },
        "purchasing_buyer",
    ),
    ({ExceptionCode.HIGH_VALUE}, "ap_manager"),
]
_DEFAULT_APPROVER = "ap_clerk"


def extraction_issues(extraction: ExtractionResult, min_confidence: float) -> list[MatchIssue]:
    issues: list[MatchIssue] = []
    inv = extraction.invoice
    missing = [f for f in REQUIRED_FIELDS if getattr(inv, f) in (None, "")]
    if not inv.lines:
        missing.append("line_items")
    if missing:
        issues.append(
            MatchIssue(
                code=ExceptionCode.EXTRACTION_INCOMPLETE,
                message=f"Could not extract required field(s): {', '.join(missing)}.",
                details={"missing": missing},
            )
        )
    low = sorted(
        f for f, c in extraction.field_confidence.items() if c < min_confidence and f not in missing
    )
    if low:
        issues.append(
            MatchIssue(
                code=ExceptionCode.LOW_CONFIDENCE,
                message=(
                    f"Low extraction confidence (< {min_confidence:.2f}) on: {', '.join(low)}."
                ),
                details={"fields": low},
            )
        )
    return issues


def approver_for(codes: set[ExceptionCode]) -> str:
    for group, role in _APPROVER_BY_CODE:
        if codes & group:
            return role
    return _DEFAULT_APPROVER


def decide_route(
    extraction: ExtractionResult,
    match: MatchResult | None,
    high_value_threshold: Decimal,
    min_confidence: float,
) -> RoutingDecision:
    issues = extraction_issues(extraction, min_confidence)
    if match is not None:
        issues.extend(match.issues)
    total = extraction.invoice.total
    if total is not None and total >= high_value_threshold:
        issues.append(
            MatchIssue(
                code=ExceptionCode.HIGH_VALUE,
                message=(
                    f"Invoice total {total} {extraction.invoice.currency or ''}".rstrip()
                    + f" is at or above the high-value approval threshold {high_value_threshold}."
                ),
            )
        )
    if not issues:
        return RoutingDecision(
            route=Route.AUTO_APPROVE,
            reason=(
                "3-way match passed within tolerances; no exceptions; below high-value threshold."
            ),
        )
    codes = [i.code for i in issues]
    unique_codes = list(dict.fromkeys(codes))
    reason = "Needs human review: " + " ".join(i.message for i in issues)
    return RoutingDecision(
        route=Route.HUMAN_REVIEW,
        reason=reason,
        approver_role=approver_for(set(unique_codes)),
        exception_codes=unique_codes,
    )


def enforce_policy(proposed: RoutingDecision, policy: RoutingDecision) -> RoutingDecision:
    """Guardrail: the agent may escalate, never relax, the policy decision."""
    if policy.route == Route.HUMAN_REVIEW and proposed.route == Route.AUTO_APPROVE:
        return policy.model_copy(
            update={
                "decided_by": f"{proposed.decided_by}+policy_override",
                "reason": policy.reason
                + " (Agent proposed auto-approval; overridden by policy guardrail.)",
            }
        )
    if proposed.route == Route.HUMAN_REVIEW:
        codes = list(dict.fromkeys([*policy.exception_codes, *proposed.exception_codes]))
        return proposed.model_copy(
            update={
                "exception_codes": codes,
                "approver_role": proposed.approver_role
                or policy.approver_role
                or approver_for(set(codes)),
            }
        )
    return proposed
