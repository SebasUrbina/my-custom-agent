"""Root agent and ADK App for the APV Investment Advisor.

Architecture: a root "advisor" orchestrator that calls three specialist
agents as tools (AgentTool), a direct profile tool and one high-stakes action
tool protected by Human-in-the-Loop confirmation. App-level plugins provide
PII redaction, prompt-injection guarding, context trimming (last N messages),
observability (intent + outcome logs) and background long-term memory
consolidation for every agent, model and tool call.
"""

from __future__ import annotations

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.tools import AgentTool
from google.genai import types

from . import config, prompts
from .callbacks import handle_tool_error, load_customer_context
from .logging_setup import setup_logging
from .plugins.guardrail_plugin import PromptInjectionGuardPlugin
from .plugins.memory_consolidation import MemoryConsolidationPlugin, SafePreloadMemoryTool
from .plugins.observability import ObservabilityPlugin
from .plugins.pii_plugin import PiiRedactionPlugin
from .plugins.trimming import MessageTrimmingPlugin
from .sub_agents import (
    create_apv_specialist,
    create_fund_researcher,
    create_portfolio_analyst,
)
from .tools import get_customer_profile, request_apv_contribution_change

setup_logging()

ROOT_AGENT_NAME = "investment_advisor"

root_agent = Agent(
    name=ROOT_AGENT_NAME,
    model=config.AGENT_MODEL,
    description="Chilean retail investment advisor (portfolio, APV, mutual funds).",
    static_instruction=prompts.ROOT_STATIC_INSTRUCTION,
    instruction=prompts.ROOT_INSTRUCTION,
    tools=[
        AgentTool(agent=create_portfolio_analyst()),
        AgentTool(agent=create_apv_specialist()),
        AgentTool(agent=create_fund_researcher()),
        get_customer_profile,
        # High-stakes action: pauses for explicit human approval (HITL).
        request_apv_contribution_change,
        # Long-term memory: retrieves consolidated digests of past sessions.
        SafePreloadMemoryTool(),
    ],
    before_agent_callback=load_customer_context,
    on_tool_error_callback=handle_tool_error,
    generate_content_config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level="low"),
        http_options=types.HttpOptions(timeout=90_000),
    ),
)

app = App(
    name="investment_agent",
    root_agent=root_agent,
    plugins=[
        # Order matters:
        # 1. PII is redacted in place first, so neither the guard classifier,
        #    the session store nor any model ever sees RUT/e-mail/phone/card.
        # 2. The guard runs next so blocked turns cost nothing.
        PiiRedactionPlugin(root_agent_name=ROOT_AGENT_NAME),
        PromptInjectionGuardPlugin(root_agent_name=ROOT_AGENT_NAME),
        MessageTrimmingPlugin(max_messages=config.MAX_CONTEXT_MESSAGES),
        ObservabilityPlugin(),
        # Runs after the turn, in a background asyncio task (non-blocking).
        MemoryConsolidationPlugin(root_agent_name=ROOT_AGENT_NAME),
    ],
)
