from typing import Protocol

from invoice_agent.agent.llm_agent import LLMAgent, build_azure_openai_client
from invoice_agent.agent.policy_agent import PolicyAgent
from invoice_agent.agent.tools import ToolContext, ToolExecutor
from invoice_agent.config import Settings


class Agent(Protocol):
    name: str

    def run(self, executor: ToolExecutor) -> ToolExecutor: ...


def build_agent(settings: Settings) -> Agent:
    use_llm = settings.agent_mode == "llm" or (
        settings.agent_mode == "auto" and settings.azure_openai_configured
    )
    if use_llm:
        if not settings.azure_openai_configured:
            raise RuntimeError(
                "AGENT_MODE=llm but AZURE_OPENAI_ENDPOINT/AZURE_OPENAI_API_KEY are not set"
            )
        assert settings.azure_openai_endpoint and settings.azure_openai_api_key
        client = build_azure_openai_client(
            settings.azure_openai_endpoint,
            settings.azure_openai_api_key.get_secret_value(),
            settings.azure_openai_api_version,
        )
        return LLMAgent(
            client,
            settings.azure_openai_deployment,
            max_iterations=settings.agent_max_iterations,
            temperature=settings.agent_temperature,
        )
    return PolicyAgent()


__all__ = ["Agent", "LLMAgent", "PolicyAgent", "ToolContext", "ToolExecutor", "build_agent"]
