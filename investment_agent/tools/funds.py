"""Synthetic mutual fund catalogue search tools (suitability-aware)."""

from __future__ import annotations

import unicodedata

from google.adk.tools import ToolContext

from ..data import repository
from ..domain.risk_profiles import get_risk_profile
from ._common import STATE_LAST_FUND_SEARCH, current_customer, no_customer_error

_SORT_KEYS = {
    "return_3y": lambda f: -f["return_3y_annualized_pct"],
    "return_1y": lambda f: -f["return_1y_pct"],
    "cost": lambda f: f["tac_pct"],
    "risk": lambda f: f["risk_level"],
}
MAX_LIMIT = 10


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def _summary(fund: dict, customer_level: int) -> dict:
    return {
        "fund_id": fund["fund_id"],
        "name": fund["name"],
        "manager": fund["manager"],
        "category": fund["category"],
        "risk_level": fund["risk_level"],
        "currency": fund["currency"],
        "tac_pct": fund["tac_pct"],
        "return_1y_pct": fund["return_1y_pct"],
        "return_3y_annualized_pct": fund["return_3y_annualized_pct"],
        "apv_eligible": fund["apv_eligible"],
        "suitable_for_customer": fund["risk_level"] <= customer_level,
    }


def search_mutual_funds(
    tool_context: ToolContext,
    query: str = "",
    category: str = "",
    max_risk_level: int = 0,
    apv_eligible_only: bool = False,
    currency: str = "",
    max_tac_pct: float = 0.0,
    sort_by: str = "return_3y",
    limit: int = 5,
) -> dict:
    """Searches the (synthetic) mutual fund catalogue with suitability checks.

    By default only funds whose risk level is within the customer's risk
    profile are returned. Funds above the profile are flagged with
    `suitable_for_customer = false` and must be presented with a warning.

    Args:
        query: Free-text keywords matched against name, category and description
            (e.g. "tecnología", "UF", "global"). Empty for no text filter.
        category: Exact category filter, e.g. "Money Market", "Balanceado Moderado",
            "Accionario Global", "Deuda > 365 días UF". Empty for any.
        max_risk_level: Maximum fund risk level 1-5. Use 0 to default to the
            customer's own risk level.
        apv_eligible_only: True to return only funds with an APV series.
        currency: "CLP", "UF" or "USD". Empty for any.
        max_tac_pct: Maximum total annual cost (TAC) in %. Use 0 for no limit.
        sort_by: "return_3y" (default), "return_1y", "cost" or "risk".
        limit: Maximum number of results (1-10).

    Returns:
        The matching funds and the filters actually applied.
    """
    customer = current_customer(tool_context)
    if customer is None:
        return no_customer_error()
    profile = get_risk_profile(customer["risk_level"])

    if sort_by not in _SORT_KEYS:
        return {
            "status": "error",
            "message": f"sort_by debe ser uno de {sorted(_SORT_KEYS)}.",
        }
    if max_risk_level < 0 or max_risk_level > 5:
        return {"status": "error", "message": "max_risk_level debe estar entre 0 y 5."}
    limit = max(1, min(limit, MAX_LIMIT))
    effective_max_risk = max_risk_level or profile.level

    tokens = [t for t in _norm(query).split() if len(t) > 1]
    results = []
    for fund in repository.list_funds():
        if fund["risk_level"] > effective_max_risk:
            continue
        if category and _norm(category) != _norm(fund["category"]):
            continue
        if apv_eligible_only and not fund["apv_eligible"]:
            continue
        if currency and currency.strip().upper() != fund["currency"]:
            continue
        if max_tac_pct and fund["tac_pct"] > max_tac_pct:
            continue
        if tokens:
            haystack = _norm(f"{fund['name']} {fund['category']} {fund['description']}")
            if not any(t in haystack for t in tokens):
                continue
        results.append(fund)

    results.sort(key=_SORT_KEYS[sort_by])
    funds = [_summary(f, profile.level) for f in results[:limit]]

    applied = {
        "query": query,
        "category": category,
        "max_risk_level": effective_max_risk,
        "apv_eligible_only": apv_eligible_only,
        "currency": currency,
        "max_tac_pct": max_tac_pct,
        "sort_by": sort_by,
    }
    tool_context.state[STATE_LAST_FUND_SEARCH] = {
        "filters": applied,
        "fund_ids": [f["fund_id"] for f in funds],
    }

    response = {
        "status": "success",
        "customer_risk_profile": f"{profile.level} - {profile.name}",
        "filters_applied": applied,
        "count": len(funds),
        "funds": funds,
        "data_notice": "Fondos sintéticos. Rentabilidades pasadas no garantizan resultados futuros.",
    }
    if not funds:
        response["message"] = (
            "Ningún fondo cumple los filtros. Sugiere relajar filtros (categoría, costo o moneda)."
        )
    if effective_max_risk > profile.level:
        response["suitability_warning"] = (
            f"Se incluyeron fondos sobre el perfil del cliente ({profile.level}/5 "
            f"{profile.name}). Debes advertirlo explícitamente antes de sugerirlos."
        )
    return response


def get_fund_details(fund_id: str, tool_context: ToolContext) -> dict:
    """Returns the full fact sheet of one mutual fund by its id (e.g. "FM-BM-008").

    Includes description, costs, returns, volatility, minimum investment,
    APV eligibility and whether it fits the customer's risk profile.
    """
    fund = repository.get_fund(fund_id)
    if fund is None:
        return {
            "status": "error",
            "message": f"No existe el fondo '{fund_id}'. Usa search_mutual_funds para encontrar ids válidos.",
        }
    customer = current_customer(tool_context)
    detail = dict(fund)
    if customer:
        detail["suitable_for_customer"] = fund["risk_level"] <= customer["risk_level"]
    return {"status": "success", "fund": detail}
