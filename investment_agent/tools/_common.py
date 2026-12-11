"""Helpers shared by the tools: resolve the authenticated customer from state.

SECURITY: tools never accept a customer id from the LLM. The customer is
bound to the session by `callbacks.load_customer_context` (derived from the
ADK `user_id`), so a prompt cannot make the agent read another customer's data.
"""

from __future__ import annotations

from google.adk.tools import ToolContext

from ..data import repository

STATE_CUSTOMER_ID = "customer_id"
STATE_APV_HISTORY = "user:apv_simulations"
STATE_LAST_FUND_SEARCH = "last_fund_search"


def current_customer(tool_context: ToolContext) -> dict | None:
    customer_id = tool_context.state.get(STATE_CUSTOMER_ID)
    return repository.get_customer(customer_id) if customer_id else None


def no_customer_error() -> dict:
    return {
        "status": "error",
        "message": (
            "No hay un cliente asociado a esta sesión. Pide al usuario que "
            "inicie sesión con un identificador de cliente válido."
        ),
    }
