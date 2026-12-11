"""Agent-level callbacks: customer context injection and tool error handling."""

from __future__ import annotations

import logging

from google.adk.agents.callback_context import CallbackContext
from google.adk.tools import BaseTool, ToolContext

from . import config
from .data import repository
from .domain.risk_profiles import get_risk_profile
from .tools._common import STATE_APV_HISTORY, STATE_CUSTOMER_ID

logger = logging.getLogger("investment_agent.callbacks")

# Keys read by the instruction templates; always initialised.
CONTEXT_KEYS = (
    "customer_name",
    "customer_age",
    "customer_city",
    "risk_level",
    "risk_profile_name",
    "risk_profile_description",
    "max_equity_pct",
    "investment_horizon_years",
    "apv_summary",
    "apv_history_summary",
)


def _resolve_customer_id(callback_context: CallbackContext) -> str:
    current = callback_context.state.get(STATE_CUSTOMER_ID)
    if current and repository.get_customer(current):
        return current
    user_id = (callback_context.user_id or "").strip().upper()
    if repository.get_customer(user_id):
        return user_id
    return config.DEFAULT_CUSTOMER_ID


def _apv_summary(customer: dict) -> str:
    apv_info = customer.get("apv") or {}
    if not apv_info.get("has_apv"):
        return "No tiene APV contratado."
    return (
        f"APV Régimen {apv_info['regime']}, aporte mensual "
        f"${apv_info['monthly_contribution_clp']:,} CLP en {apv_info['fund_id']}."
    ).replace(",", ".")


def _history_summary(history: list[dict]) -> str:
    if not history:
        return "Sin simulaciones APV previas."
    lines = [
        f"- {h['at'][:10]}: ${h['monthly_contribution_clp']:,} CLP/mes por {h['years']} años, "
        f"régimen pedido {h['regime']}, recomendado {h['recommended_regime']}".replace(",", ".")
        for h in history
    ]
    return "Simulaciones APV anteriores:\n" + "\n".join(lines)


async def load_customer_context(callback_context: CallbackContext) -> None:
    """before_agent_callback: binds the session to a customer and loads context.

    Puts name, age and the 5-level risk profile into session state so the
    instruction templates (`{customer_name}`, `{risk_profile_name}`, ...) are
    always populated, and summarises the user's remembered APV simulations.
    """
    state = callback_context.state
    customer_id = _resolve_customer_id(callback_context)
    customer = repository.get_customer(customer_id)
    if customer is None:  # misconfigured DEFAULT_CUSTOMER_ID
        logger.error("Customer %s not found in synthetic dataset", customer_id)
        for key in CONTEXT_KEYS:
            if key not in state:
                state[key] = "desconocido"
        return None

    if state.get(STATE_CUSTOMER_ID) != customer_id:
        logger.info("Binding session to customer %s", customer_id)
    profile = get_risk_profile(customer["risk_level"])
    state[STATE_CUSTOMER_ID] = customer_id
    state["customer_name"] = customer["name"]
    state["customer_age"] = customer["age"]
    state["customer_city"] = customer["city"]
    state["risk_level"] = profile.level
    state["risk_profile_name"] = profile.name
    state["risk_profile_description"] = profile.description
    state["max_equity_pct"] = profile.max_equity_pct
    state["investment_horizon_years"] = customer["investment_horizon_years"]
    state["apv_summary"] = _apv_summary(customer)
    state["apv_history_summary"] = _history_summary(state.get(STATE_APV_HISTORY, []))
    return None


async def handle_tool_error(
    tool: BaseTool, args: dict, tool_context: ToolContext, error: Exception
) -> dict:
    """on_tool_error_callback: turns unexpected tool exceptions into explainable results."""
    logger.exception("Tool %s failed with args=%s", tool.name, list(args))
    return {
        "status": "error",
        "message": (
            f"La herramienta {tool.name} falló inesperadamente. Discúlpate con "
            "el cliente y ofrece intentar de nuevo o con otros parámetros."
        ),
    }
