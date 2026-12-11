"""Specialist agents. Built with factory functions because an ADK agent
instance can only have one parent."""

from __future__ import annotations

from google.adk.agents import Agent
from google.genai import types

from . import config, prompts
from .callbacks import handle_tool_error
from .tools import (
    get_customer_portfolio,
    get_customer_profile,
    get_fund_details,
    search_mutual_funds,
    simulate_apv,
)


def _gen_config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        # Gemini 3 recommends the default temperature; low thinking keeps latency down.
        thinking_config=types.ThinkingConfig(thinking_level="low"),
        http_options=types.HttpOptions(timeout=60_000),
    )


def create_portfolio_analyst() -> Agent:
    return Agent(
        name="portfolio_analyst",
        model=config.AGENT_MODEL,
        description=(
            "Analyses the current customer's mutual fund portfolio: allocation, "
            "risk versus profile, equity exposure, costs and suitability alerts."
        ),
        instruction=prompts.PORTFOLIO_ANALYST_INSTRUCTION,
        tools=[get_customer_portfolio, get_customer_profile],
        generate_content_config=_gen_config(),
        on_tool_error_callback=handle_tool_error,
    )


def create_apv_specialist() -> Agent:
    return Agent(
        name="apv_specialist",
        model=config.AGENT_MODEL,
        description=(
            "Explains and simulates Chilean APV savings under Régimen A (15% state "
            "bonus) and Régimen B (tax deduction), recommending the best regime."
        ),
        instruction=prompts.APV_SPECIALIST_INSTRUCTION,
        tools=[simulate_apv],
        generate_content_config=_gen_config(),
        on_tool_error_callback=handle_tool_error,
    )


def create_fund_researcher() -> Agent:
    return Agent(
        name="fund_researcher",
        model=config.AGENT_MODEL,
        description=(
            "Searches and compares synthetic mutual funds by category, risk, cost, "
            "currency and APV eligibility, enforcing the customer's risk profile."
        ),
        instruction=prompts.FUND_RESEARCHER_INSTRUCTION,
        tools=[search_mutual_funds, get_fund_details],
        generate_content_config=_gen_config(),
        on_tool_error_callback=handle_tool_error,
    )
