"""Deterministic offline agent that drives the same tools as the LLM agent.

Used when no Azure OpenAI credentials are configured, as the evaluation reference, and as a
reproducible fallback. It follows the canonical AP procedure step by step.
"""

from __future__ import annotations

from invoice_agent.agent.tools import ToolExecutor
from invoice_agent.models import Route


class PolicyAgent:
    name = "policy-agent"

    def run(self, executor: ToolExecutor) -> ToolExecutor:
        executor.decided_by = self.name
        inv = executor.ctx.extraction.invoice
        if inv.vendor_id:
            executor.execute("get_vendor", {"vendor_id": inv.vendor_id})
        elif inv.vendor_name:
            executor.execute("search_vendor_by_name", {"name": inv.vendor_name})
        if inv.po_number:
            executor.execute("get_purchase_order", {"po_number": inv.po_number})
            executor.execute("get_goods_receipt", {"po_number": inv.po_number})
        executor.execute("check_duplicate_invoice", {})
        executor.execute("run_three_way_match", {})
        rec = executor.policy_decision()
        executor.execute(
            "route_to_approver",
            {
                "decision": rec.route.value,
                "reason": rec.reason[:2000],
                "approver_role": rec.approver_role if rec.route == Route.HUMAN_REVIEW else None,
            },
        )
        return executor
