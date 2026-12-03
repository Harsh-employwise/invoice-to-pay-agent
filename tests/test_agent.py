from __future__ import annotations

import json
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from conftest import LAYOUT_A, make_extraction, make_invoice
from invoice_agent.agent import LLMAgent, PolicyAgent, ToolContext, ToolExecutor, build_agent
from invoice_agent.config import Settings
from invoice_agent.erp import ERPError
from invoice_agent.extraction import OfflineExtractor
from invoice_agent.models import ExceptionCode as EC
from invoice_agent.models import InvoiceStatus, Route
from invoice_agent.pipeline import InvoiceProcessor


def executor(erp, settings, inv=None):
    return ToolExecutor(ToolContext("inv_test", make_extraction(inv), erp, settings))


# --------------------------------------------------------------------------------------
# tool layer
# --------------------------------------------------------------------------------------
def test_tool_schemas_are_openai_function_specs(erp, settings):
    schemas = executor(erp, settings).schemas()
    names = {s["function"]["name"] for s in schemas}
    assert names == {
        "get_vendor",
        "search_vendor_by_name",
        "get_purchase_order",
        "get_goods_receipt",
        "check_duplicate_invoice",
        "run_three_way_match",
        "route_to_approver",
    }
    route = next(s for s in schemas if s["function"]["name"] == "route_to_approver")
    params = route["function"]["parameters"]
    assert params["additionalProperties"] is False
    assert set(params["required"]) == {"decision", "reason"}
    assert params["properties"]["decision"]["enum"] == ["auto_approve", "human_review"]


def test_tool_lookups(erp, settings):
    ex = executor(erp, settings)
    assert ex.execute("get_vendor", {"vendor_id": "V1"})["found"] is True
    assert ex.execute("get_vendor", '{"vendor_id": "NOPE"}')["found"] is False
    assert ex.execute("get_purchase_order", {"po_number": "PO-1"})["found"] is True
    assert ex.execute("get_goods_receipt", {"po_number": "PO-1"})["count"] == 1
    assert ex.execute("search_vendor_by_name", {"name": "vendor v1 inc"})["found"] is True
    assert ex.execute("check_duplicate_invoice", {})["is_duplicate"] is False
    assert all(c.ok for c in ex.calls)


@pytest.mark.parametrize(
    "name,args,fragment",
    [
        ("get_vendor", {}, "Invalid arguments"),
        ("get_vendor", {"vendor_id": "V1", "extra": 1}, "Invalid arguments"),
        ("get_vendor", {"vendor_id": 123}, "Invalid arguments"),
        ("get_vendor", "{not json", "not valid JSON"),
        ("get_vendor", "[1, 2]", "must be a JSON object"),
        ("delete_everything", {}, "Unknown tool"),
        ("route_to_approver", {"decision": "pay_now", "reason": "because I said"}, "Invalid"),
        ("route_to_approver", {"decision": "human_review", "reason": "short"}, "Invalid"),
    ],
)
def test_invalid_tool_calls_return_errors_not_exceptions(erp, settings, name, args, fragment):
    ex = executor(erp, settings)
    result = ex.execute(name, args)
    assert fragment in result["error"]
    assert ex.calls[-1].ok is False
    assert not ex.done


def test_cannot_auto_approve_before_match(erp, settings):
    ex = executor(erp, settings)
    r = ex.execute("route_to_approver", {"decision": "auto_approve", "reason": "trust me, fine"})
    assert "run_three_way_match" in r["error"]
    assert not ex.done


def test_route_only_once(erp, settings):
    ex = executor(erp, settings)
    ex.execute("run_three_way_match", {})
    assert ex.execute("route_to_approver", {"decision": "auto_approve", "reason": "all matched"})[
        "recorded"
    ]
    assert (
        "already"
        in ex.execute(
            "route_to_approver", {"decision": "human_review", "reason": "changed my mind"}
        )["error"]
    )


def test_erp_errors_become_tool_errors(settings):
    class Broken:
        def __getattr__(self, name):
            def boom(*a, **k):
                raise ERPError("connection refused")

            return boom

    ex = executor(Broken(), settings)
    assert "ERP unavailable" in ex.execute("get_vendor", {"vendor_id": "V1"})["error"]


def test_policy_agent_runs_full_procedure(erp, settings):
    ex = PolicyAgent().run(executor(erp, settings))
    names = [c.name for c in ex.calls]
    assert names == [
        "get_vendor",
        "get_purchase_order",
        "get_goods_receipt",
        "check_duplicate_invoice",
        "run_three_way_match",
        "route_to_approver",
    ]
    assert ex.proposed_decision.route == Route.AUTO_APPROVE


# --------------------------------------------------------------------------------------
# LLM agent with a scripted fake Azure OpenAI client
# --------------------------------------------------------------------------------------
def _call(name, args, cid):
    raw = args if isinstance(args, str) else json.dumps(args)
    return NS(id=cid, type="function", function=NS(name=name, arguments=raw))


def _resp(calls=None, content=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.script:
            return _resp(content="(no more scripted turns)")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _llm_processor(erp, settings, script, max_iterations=8):
    client = FakeClient(script)
    agent = LLMAgent(client, "gpt-test", max_iterations=max_iterations)
    return InvoiceProcessor(OfflineExtractor(), erp, agent, settings), client


def test_llm_happy_path(erp, settings):
    script = [
        _resp(
            [
                _call("get_vendor", {"vendor_id": "V1"}, "c1"),
                _call("get_purchase_order", {"po_number": "PO-1"}, "c2"),
            ]
        ),
        _resp([_call("run_three_way_match", {}, "c3")]),
        _resp(
            [
                _call(
                    "route_to_approver",
                    {"decision": "auto_approve", "reason": "PO, GRN and invoice agree."},
                    "c4",
                )
            ]
        ),
    ]
    proc, client = _llm_processor(erp, settings, script)
    rec = proc.process(LAYOUT_A.encode())
    assert rec.status == InvoiceStatus.AUTO_APPROVED
    assert rec.decision.decided_by == "azure-openai-agent"
    assert [c.name for c in rec.tool_calls] == [
        "get_vendor",
        "get_purchase_order",
        "run_three_way_match",
        "route_to_approver",
    ]
    # tool results were sent back to the model with matching tool_call_ids
    last_msgs = client.requests[-1]["messages"]
    assert [m["tool_call_id"] for m in last_msgs if m["role"] == "tool"] == ["c1", "c2", "c3"]
    assert client.requests[0]["tools"] and client.requests[0]["model"] == "gpt-test"


def test_llm_auto_approval_of_exception_is_overridden(erp, settings):
    doc = LAYOUT_A.replace(
        "SKU-B | Gadget | 5 | 100.00 | 500.00", "SKU-B | Gadget | 5 | 130.00 | 650.00"
    )
    doc = doc.replace("Subtotal: 700.00", "Subtotal: 850.00").replace(
        "Total Due: 700.00", "Total Due: 850.00"
    )
    script = [
        _resp([_call("run_three_way_match", {}, "c1")]),
        _resp(
            [
                _call(
                    "route_to_approver",
                    {"decision": "auto_approve", "reason": "Small variance, approve."},
                    "c2",
                )
            ]
        ),
    ]
    proc, _ = _llm_processor(erp, settings, script)
    rec = proc.process(doc.encode())
    assert rec.status == InvoiceStatus.PENDING_REVIEW
    assert EC.PRICE_VARIANCE in rec.decision.exception_codes
    assert "policy_override" in rec.decision.decided_by


def test_llm_max_iteration_guard(erp, settings):
    looping = [_resp([_call("get_vendor", {"vendor_id": "V1"}, f"c{i}")]) for i in range(50)]
    proc, client = _llm_processor(erp, settings, looping, max_iterations=3)
    rec = proc.process(LAYOUT_A.encode())
    assert len(client.requests) == 3
    assert rec.status == InvoiceStatus.PENDING_REVIEW
    assert rec.decision.exception_codes[0] == EC.AGENT_NO_DECISION
    assert "did not reach a routing decision" in rec.decision.reason
    assert rec.match is not None  # the pipeline still ran the deterministic match


def test_llm_recovers_from_invalid_arguments(erp, settings):
    script = [
        _resp([_call("get_vendor", {"vendorId": "V1"}, "c1")]),
        _resp([_call("get_vendor", {"vendor_id": "V1"}, "c2")]),
        _resp([_call("run_three_way_match", {}, "c3")]),
        _resp(
            [
                _call(
                    "route_to_approver",
                    {"decision": "auto_approve", "reason": "Everything matched."},
                    "c4",
                )
            ]
        ),
    ]
    proc, client = _llm_processor(erp, settings, script)
    rec = proc.process(LAYOUT_A.encode())
    assert rec.status == InvoiceStatus.AUTO_APPROVED
    assert rec.tool_calls[0].ok is False
    err = json.loads(
        next(m for m in client.requests[1]["messages"] if m["role"] == "tool")["content"]
    )
    assert err["error"] == "Invalid arguments"


def test_llm_text_reply_gets_nudged_then_escalates(erp, settings):
    script = [_resp(content="Looks fine to me."), _resp(content="Still fine.")]
    proc, client = _llm_processor(erp, settings, script)
    rec = proc.process(LAYOUT_A.encode())
    assert len(client.requests) == 2
    assert client.requests[1]["messages"][-1]["content"].startswith("You have not recorded")
    assert rec.status == InvoiceStatus.PENDING_REVIEW
    assert EC.AGENT_NO_DECISION in rec.decision.exception_codes


def test_llm_api_failure_falls_back_to_human_review(erp, settings):
    proc, _ = _llm_processor(erp, settings, [RuntimeError("503 from Azure")])
    rec = proc.process(LAYOUT_A.encode())
    assert rec.status == InvoiceStatus.PENDING_REVIEW
    assert EC.AGENT_NO_DECISION in rec.decision.exception_codes


def test_llm_escalation_with_reason_is_kept(erp, settings):
    script = [
        _resp([_call("run_three_way_match", {}, "c1")]),
        _resp(
            [
                _call(
                    "route_to_approver",
                    {
                        "decision": "human_review",
                        "reason": "Remit-to address differs from vendor master; verify.",
                        "approver_role": "vendor_master_team",
                    },
                    "c2",
                )
            ]
        ),
    ]
    proc, _ = _llm_processor(erp, settings, script)
    rec = proc.process(LAYOUT_A.encode())
    assert rec.status == InvoiceStatus.PENDING_REVIEW
    assert rec.decision.approver_role == "vendor_master_team"
    assert rec.decision.reason.startswith("Remit-to address")


def test_build_agent_selection():
    assert build_agent(Settings(_env_file=None)).name == "policy-agent"
    with pytest.raises(RuntimeError):
        build_agent(Settings(_env_file=None, agent_mode="llm"))
    s = Settings(
        _env_file=None,
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_api_key="fake-key-for-test",
    )
    agent = build_agent(s)
    assert agent.name == "azure-openai-agent"
    assert agent.max_iterations == s.agent_max_iterations


def test_high_value_invoice_routes_to_manager(erp, settings):
    inv = make_invoice(total=Decimal("26000"), subtotal=Decimal("26000"))
    ex = PolicyAgent().run(executor(erp, settings, inv))
    # TOTAL_MISMATCH too, because line sum != subtotal; owner falls back by priority
    assert ex.proposed_decision.route == Route.HUMAN_REVIEW
    assert "high-value" in ex.proposed_decision.reason
