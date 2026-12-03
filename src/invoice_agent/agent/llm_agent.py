"""Azure OpenAI chat-completions agent with function calling.

The model decides which ERP lookups to make and how to explain the outcome; the deterministic
match engine and routing policy remain the source of truth (the pipeline applies
``enforce_policy`` so the model can escalate but never relax a decision).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from invoice_agent.agent.tools import ToolExecutor

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an accounts-payable agent for a mid-size distributor.
For the invoice provided, use the tools to:
1. validate the vendor against the vendor master,
2. fetch the purchase order and goods receipts,
3. check for duplicate invoices,
4. call run_three_way_match (mandatory before any approval),
5. call route_to_approver exactly once.
Rules:
- Auto-approve only when run_three_way_match reports no issues and the policy recommendation
  is auto_approve.
- Otherwise route to human_review with a concise reason an AP clerk can act on: name the
  exception(s), the affected SKU(s), and the numbers involved.
- Never invent data that the tools did not return. If a tool returns an error, fix the
  arguments or escalate to human_review.
"""

NUDGE = (
    "You have not recorded a decision yet. Call run_three_way_match if you have not, then "
    "call route_to_approver."
)


def build_azure_openai_client(endpoint: str, api_key: str, api_version: str) -> Any:
    from openai import AzureOpenAI

    return AzureOpenAI(
        azure_endpoint=endpoint, api_key=api_key, api_version=api_version, max_retries=2
    )


def _assistant_message(msg: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "assistant", "content": getattr(msg, "content", None)}
    calls = getattr(msg, "tool_calls", None) or []
    if calls:
        out["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.function.name, "arguments": c.function.arguments},
            }
            for c in calls
        ]
    return out


class LLMAgent:
    name = "azure-openai-agent"

    def __init__(
        self,
        client: Any,
        deployment: str,
        max_iterations: int = 8,
        temperature: float = 0.0,
        max_tool_calls_per_turn: int = 8,
    ) -> None:
        self.client = client
        self.deployment = deployment
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.iterations_used = 0

    def run(self, executor: ToolExecutor) -> ToolExecutor:
        executor.decided_by = self.name
        extraction = executor.ctx.extraction
        user_payload = {
            "invoice_ref": executor.ctx.invoice_ref,
            "extracted_invoice": extraction.invoice.model_dump(mode="json"),
            "field_confidence": extraction.field_confidence,
            "extraction_warnings": extraction.warnings,
        }
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload)},
        ]
        nudged = False
        for i in range(1, self.max_iterations + 1):
            self.iterations_used = i
            try:
                resp = self.client.chat.completions.create(
                    model=self.deployment,
                    messages=messages,
                    tools=executor.schemas(),
                    tool_choice="auto",
                    temperature=self.temperature,
                )
            except Exception as exc:
                logger.error(
                    "llm_call_failed",
                    extra={"invoice_ref": executor.ctx.invoice_ref, "error": str(exc)},
                )
                break
            msg = resp.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            messages.append(_assistant_message(msg))
            if not calls:
                if executor.done or nudged:
                    break
                messages.append({"role": "user", "content": NUDGE})
                nudged = True
                continue
            for call in calls[: self.max_tool_calls_per_turn]:
                result = executor.execute(call.function.name, call.function.arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, default=str),
                    }
                )
            for call in calls[self.max_tool_calls_per_turn :]:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps({"error": "Too many tool calls in one turn."}),
                    }
                )
            if executor.done:
                break
        else:
            logger.warning(
                "agent_max_iterations",
                extra={"invoice_ref": executor.ctx.invoice_ref, "max": self.max_iterations},
            )
        return executor
