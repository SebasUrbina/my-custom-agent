"""High-stakes action with Human-in-the-Loop: APV contribution change request.

This is the only tool that *changes* something for the customer, so it is
protected by ADK's tool-confirmation flow:

1. The tool validates the request (suitability, APV eligibility, limits) and
   fails fast with recovery instructions if anything is wrong.
2. First valid call: ``tool_context.request_confirmation(...)`` pauses the run
   and ADK emits an ``adk_request_confirmation`` event. The ADK Dev UI shows
   an approve/reject dialog; API clients answer with a ``FunctionResponse``
   carrying ``{"confirmed": true|false}``.
3. Only after an explicit human approval the request is recorded (status
   ``submitted``, or ``pending_advisor_review`` above a configurable amount,
   i.e. a second human in the loop: a licensed advisor). Nothing is executed
   automatically: the record is an instruction for the back office.

Every step is written to the ``investment_agent.hitl`` audit log.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime

from google.adk.tools import ToolContext

from .. import config
from ..data import repository
from ._common import current_customer, no_customer_error

logger = logging.getLogger("investment_agent.hitl")

STATE_APV_CHANGE_REQUESTS = "user:apv_change_requests"
MAX_MONTHLY_CONTRIBUTION_CLP = 20_000_000
MAX_REMEMBERED_REQUESTS = 10


def _audit(event: str, tool_context: ToolContext, **fields) -> None:
    logger.info(
        json.dumps(
            {
                "event": event,
                "invocation_id": getattr(tool_context, "invocation_id", None),
                "call_id": getattr(tool_context, "function_call_id", None),
                **fields,
            },
            ensure_ascii=False,
            default=str,
        )
    )


def _error(message: str) -> dict:
    return {"status": "error", "message": message}


def request_apv_contribution_change(
    monthly_contribution_clp: int,
    regime: str,
    fund_id: str,
    tool_context: ToolContext,
) -> dict:
    """Creates a request to start or change the customer's monthly APV contribution.

    HIGH-STAKES ACTION protected by Human-in-the-Loop: the first call pauses the
    conversation and asks the customer to explicitly approve or reject the
    change. Only call this tool when the customer clearly asks to contract or
    modify their APV (never for simulations or "what if" questions). Never tell
    the customer the change is done unless the result status is "submitted" or
    "pending_advisor_review".

    Args:
        monthly_contribution_clp: New monthly APV contribution in Chilean pesos (> 0).
        regime: APV tax regime for the contribution: "A" or "B".
        fund_id: APV-eligible fund id within the customer's risk profile,
            e.g. "FM-BM-008". Use the fund_researcher to find valid ids.

    Returns:
        status "pending_confirmation" while waiting for the customer,
        "cancelled" if the customer rejected it, or "submitted" /
        "pending_advisor_review" with a request_id once approved.
    """
    customer = current_customer(tool_context)
    if customer is None:
        return no_customer_error()

    # 1. Validate before bothering the human (fail fast, explain how to recover).
    regime = (regime or "").strip().upper()
    if regime not in {"A", "B"}:
        return _error(
            "El régimen debe ser 'A' o 'B'. Si el cliente no sabe cuál elegir, "
            "simula primero con apv_specialist (regime='compare')."
        )
    if monthly_contribution_clp <= 0:
        return _error("El aporte mensual debe ser mayor a 0 CLP: pregunta al cliente el monto.")
    if monthly_contribution_clp > MAX_MONTHLY_CONTRIBUTION_CLP:
        return _error(
            f"El aporte excede el máximo permitido ({MAX_MONTHLY_CONTRIBUTION_CLP:,} CLP)."
        )
    fund = repository.get_fund(fund_id)
    if fund is None:
        return _error(
            f"No existe el fondo '{fund_id}'. Usa fund_researcher con "
            "apv_eligible_only=true para encontrar un id válido."
        )
    if not fund["apv_eligible"]:
        return _error(
            f"El fondo {fund['fund_id']} no tiene serie APV. Sugiere un fondo APV "
            "equivalente usando fund_researcher (apv_eligible_only=true)."
        )
    if fund["risk_level"] > customer["risk_level"]:
        return _error(
            f"El fondo {fund['fund_id']} (riesgo {fund['risk_level']}/5) supera el perfil "
            f"del cliente ({customer['risk_level']}/5). No se puede solicitar; sugiere "
            "un fondo dentro del perfil o actualizar el cuestionario de riesgo."
        )

    current_apv = customer.get("apv") or {}
    proposal = {
        "fund_id": fund["fund_id"],
        "fund_name": fund["name"],
        "regime": regime,
        "monthly_contribution_clp": monthly_contribution_clp,
        "previous": {
            "has_apv": bool(current_apv.get("has_apv")),
            "regime": current_apv.get("regime"),
            "monthly_contribution_clp": current_apv.get("monthly_contribution_clp"),
            "fund_id": current_apv.get("fund_id"),
        },
    }

    # 2. Human-in-the-Loop: pause and ask for explicit approval.
    confirmation = getattr(tool_context, "tool_confirmation", None)
    if confirmation is None:
        amount = f"{monthly_contribution_clp:,}".replace(",", ".")
        tool_context.request_confirmation(
            hint=(
                f"¿Confirmas solicitar un aporte APV de ${amount} CLP mensuales en "
                f"Régimen {regime}, invertido en {fund['name']} ({fund['fund_id']})? "
                "Esta instrucción será enviada a back office."
            ),
            payload=proposal,
        )
        _audit("hitl_confirmation_requested", tool_context, proposal=proposal)
        return {
            "status": "pending_confirmation",
            "message": (
                "Se pidió confirmación explícita al cliente. El cambio NO está hecho: "
                "espera su aprobación."
            ),
        }

    if not confirmation.confirmed:
        _audit("hitl_rejected", tool_context, proposal=proposal)
        return {
            "status": "cancelled",
            "message": "El cliente rechazó la solicitud. No se realizó ningún cambio.",
        }

    # 3. Approved: record the instruction (never executed automatically).
    needs_advisor = monthly_contribution_clp >= config.HITL_ADVISOR_REVIEW_THRESHOLD_CLP
    record = {
        "request_id": f"APV-{uuid.uuid4().hex[:8].upper()}",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": "pending_advisor_review" if needs_advisor else "submitted",
        **proposal,
    }
    history = list(tool_context.state.get(STATE_APV_CHANGE_REQUESTS, []))
    history.append(record)
    tool_context.state[STATE_APV_CHANGE_REQUESTS] = history[-MAX_REMEMBERED_REQUESTS:]
    _audit("hitl_approved", tool_context, request_id=record["request_id"], status=record["status"])

    next_step = (
        "Un asesor humano revisará la solicitud antes de enviarla (monto sobre el umbral)."
        if needs_advisor
        else "Back office procesará la instrucción en 1-2 días hábiles (simulado)."
    )
    return {
        "status": record["status"],
        "request_id": record["request_id"],
        "request": record,
        "next_step": next_step,
        "data_notice": "Solicitud sintética de demostración; no se mueve dinero real.",
    }
