"""Root agent and ADK App for the APV Investment Advisor.

Architecture: a root "advisor" orchestrator that calls three specialist
agents as tools (AgentTool) plus a direct profile tool. App-level plugins
provide prompt-injection guarding, context trimming (last N messages) and
observability for every agent, model and tool call.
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
from .plugins.observability import ObservabilityPlugin
from .plugins.trimming import MessageTrimmingPlugin
from .sub_agents import (
    create_apv_specialist,
    create_fund_researcher,
    create_portfolio_analyst,
)
from .tools import get_customer_profile

setup_logging()

root_agent = Agent(
    name="investment_advisor",
    model=config.AGENT_MODEL,
    description="Chilean retail investment advisor (portfolio, APV, mutual funds).",
    static_instruction=prompts.ROOT_STATIC_INSTRUCTION,
    instruction=prompts.ROOT_INSTRUCTION,
    tools=[
        AgentTool(agent=create_portfolio_analyst()),
        AgentTool(agent=create_apv_specialist()),
        AgentTool(agent=create_fund_researcher()),
        get_customer_profile,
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
        # Order matters: the guard runs first so blocked turns cost nothing.
        PromptInjectionGuardPlugin(root_agent_name=root_agent.name),
        MessageTrimmingPlugin(max_messages=config.MAX_CONTEXT_MESSAGES),
        ObservabilityPlugin(),
    ],
)
