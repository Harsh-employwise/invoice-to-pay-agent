"""Tools exposed to the agent (LLM or deterministic policy), with validated arguments.

Each tool has a pydantic argument model; the OpenAI function-calling JSON schema is derived
from it, and every call made by a model is validated against it before execution. Invalid
arguments never raise: they are returned to the model as a structured error so it can retry.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from invoice_agent.config import Settings
from invoice_agent.erp.base import ERPClient, ERPError
from invoice_agent.matching.engine import Tolerances, find_duplicates, three_way_match
from invoice_agent.models import (
    ExceptionCode,
    ExtractionResult,
    MatchResult,
    Route,
    RoutingDecision,
    ToolCallRecord,
)
from invoice_agent.routing import decide_route

logger = logging.getLogger(__name__)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class VendorArgs(_Args):
    vendor_id: str = Field(min_length=1, max_length=64, description="Vendor master ID")


class VendorNameArgs(_Args):
    name: str = Field(min_length=2, max_length=200, description="Vendor legal name")


class PONumberArgs(_Args):
    po_number: str = Field(min_length=1, max_length=64, description="Purchase order number")


class NoArgs(_Args):
    pass


class RouteArgs(_Args):
    decision: Literal["auto_approve", "human_review"]
    reason: str = Field(
        min_length=10,
        max_length=2000,
        description="Plain-English reason an AP approver can act on.",
    )
    approver_role: str | None = Field(
        default=None,
        max_length=64,
        description="Team that should review (e.g. purchasing_buyer, ap_manager).",
    )


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[_Args]
    fn: Callable[[Any], dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        params = self.args_model.model_json_schema()
        params.pop("title", None)
        params.setdefault("properties", {})
        params["additionalProperties"] = False
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }


@dataclass
class ToolContext:
    invoice_ref: str
    extraction: ExtractionResult
    erp: ERPClient
    settings: Settings


@dataclass
class ToolExecutor:
    """Binds tools to one invoice and records every call for the audit trail."""

    ctx: ToolContext
    calls: list[ToolCallRecord] = field(default_factory=list)
    match_result: MatchResult | None = None
    proposed_decision: RoutingDecision | None = None
    decided_by: str = "agent"

    def __post_init__(self) -> None:
        self.tools: dict[str, Tool] = {
            t.name: t
            for t in [
                Tool(
                    "get_vendor",
                    "Look up a vendor in the ERP vendor master by vendor ID.",
                    VendorArgs,
                    self._get_vendor,
                ),
                Tool(
                    "search_vendor_by_name",
                    "Find a vendor in the vendor master by exact legal name.",
                    VendorNameArgs,
                    self._search_vendor,
                ),
                Tool(
                    "get_purchase_order",
                    "Fetch a purchase order (header and lines) from the ERP.",
                    PONumberArgs,
                    self._get_po,
                ),
                Tool(
                    "get_goods_receipt",
                    "Fetch all goods receipts (GRNs) posted against a purchase order.",
                    PONumberArgs,
                    self._get_grns,
                ),
                Tool(
                    "check_duplicate_invoice",
                    "Check the AP ledger for invoices that duplicate the current invoice.",
                    NoArgs,
                    self._check_duplicate,
                ),
                Tool(
                    "run_three_way_match",
                    "Run the deterministic 3-way match (PO vs goods receipt vs invoice) for the "
                    "current invoice with the configured tolerances. Returns every exception and "
                    "the policy recommendation.",
                    NoArgs,
                    self._run_match,
                ),
                Tool(
                    "route_to_approver",
                    "Final step. Auto-approve (touchless) or send to a human approver with a "
                    "clear reason. Must be called exactly once.",
                    RouteArgs,
                    self._route,
                ),
            ]
        }

    # --- public API -----------------------------------------------------------------
    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]

    @property
    def done(self) -> bool:
        return self.proposed_decision is not None

    def execute(self, name: str, raw_args: str | dict[str, Any] | None) -> dict[str, Any]:
        tool = self.tools.get(name)
        args_dict: Any = raw_args or {}
        if tool is None:
            result = {"error": f"Unknown tool '{name}'. Available: {sorted(self.tools)}"}
            self._record(name, {}, False, result)
            return result
        if isinstance(args_dict, str):
            try:
                args_dict = json.loads(args_dict) if args_dict.strip() else {}
            except json.JSONDecodeError as exc:
                result = {"error": f"Arguments are not valid JSON: {exc.msg}"}
                self._record(name, {"raw": raw_args}, False, result)
                return result
        if not isinstance(args_dict, dict):
            result = {"error": "Arguments must be a JSON object."}
            self._record(name, {"raw": raw_args}, False, result)
            return result
        try:
            args = tool.args_model.model_validate(args_dict)
        except ValidationError as exc:
            errors = [
                {"field": ".".join(str(p) for p in e["loc"]), "error": e["msg"]}
                for e in exc.errors()
            ]
            result = {"error": "Invalid arguments", "details": errors}
            self._record(name, args_dict, False, result)
            return result
        try:
            result = tool.fn(args)
            ok = "error" not in result
        except ERPError as exc:
            logger.warning("tool_erp_error", extra={"tool": name, "error": str(exc)})
            result, ok = {"error": f"ERP unavailable: {exc}"}, False
        self._record(name, args.model_dump(), ok, result)
        return result

    # --- helpers ----------------------------------------------------------------------
    def _record(self, name: str, args: dict[str, Any], ok: bool, result: dict[str, Any]) -> None:
        summary = json.dumps(result, default=str)
        if len(summary) > 300:
            summary = summary[:297] + "..."
        self.calls.append(ToolCallRecord(name=name, arguments=args, ok=ok, result_summary=summary))

    @property
    def tolerances(self) -> Tolerances:
        return Tolerances.from_settings(self.ctx.settings)

    def policy_decision(self) -> RoutingDecision:
        s = self.ctx.settings
        return decide_route(
            self.ctx.extraction,
            self.match_result,
            s.high_value_threshold,
            s.min_extraction_confidence,
        )

    def compute_match(self) -> MatchResult:
        inv = self.ctx.extraction.invoice
        erp = self.ctx.erp
        vendor = erp.get_vendor(inv.vendor_id) if inv.vendor_id else None
        po = erp.get_purchase_order(inv.po_number) if inv.po_number else None
        grns = erp.get_goods_receipts(po.po_number) if po else []
        posted = erp.list_posted_invoices(inv.vendor_id) if inv.vendor_id else []
        self.match_result = three_way_match(
            inv, po, grns, vendor, posted, self.tolerances, exclude_ref=self.ctx.invoice_ref
        )
        return self.match_result

    # --- tool implementations ---------------------------------------------------------
    def _get_vendor(self, a: VendorArgs) -> dict[str, Any]:
        v = self.ctx.erp.get_vendor(a.vendor_id)
        return {"found": True, "vendor": v.model_dump(mode="json")} if v else {"found": False}

    def _search_vendor(self, a: VendorNameArgs) -> dict[str, Any]:
        v = self.ctx.erp.find_vendor_by_name(a.name)
        return {"found": True, "vendor": v.model_dump(mode="json")} if v else {"found": False}

    def _get_po(self, a: PONumberArgs) -> dict[str, Any]:
        po = self.ctx.erp.get_purchase_order(a.po_number)
        return (
            {"found": True, "purchase_order": po.model_dump(mode="json")}
            if po
            else {"found": False}
        )

    def _get_grns(self, a: PONumberArgs) -> dict[str, Any]:
        grns = self.ctx.erp.get_goods_receipts(a.po_number)
        return {"count": len(grns), "goods_receipts": [g.model_dump(mode="json") for g in grns]}

    def _check_duplicate(self, _: NoArgs) -> dict[str, Any]:
        inv = self.ctx.extraction.invoice
        posted = self.ctx.erp.list_posted_invoices(inv.vendor_id) if inv.vendor_id else []
        dups = find_duplicates(inv, posted, exclude_ref=self.ctx.invoice_ref)
        return {"is_duplicate": bool(dups), "matches": [d.invoice_ref for d in dups]}

    def _run_match(self, _: NoArgs) -> dict[str, Any]:
        m = self.compute_match()
        rec = self.policy_decision()
        return {
            "matched": m.matched,
            "issues": [{"code": i.code.value, "message": i.message} for i in m.issues],
            "policy_recommendation": {
                "route": rec.route.value,
                "reason": rec.reason,
                "approver_role": rec.approver_role,
            },
        }

    def _route(self, a: RouteArgs) -> dict[str, Any]:
        if self.proposed_decision is not None:
            return {"error": "A routing decision was already recorded for this invoice."}
        if self.match_result is None and a.decision == Route.AUTO_APPROVE.value:
            return {"error": "Call run_three_way_match before auto-approving an invoice."}
        codes: list[ExceptionCode] = []
        if a.decision == Route.HUMAN_REVIEW.value and self.match_result is not None:
            codes = [i.code for i in self.match_result.issues]
        self.proposed_decision = RoutingDecision(
            route=Route(a.decision),
            reason=a.reason,
            approver_role=a.approver_role,
            exception_codes=list(dict.fromkeys(codes)),
            decided_by=self.decided_by,
        )
        return {"recorded": True, "decision": a.decision}
