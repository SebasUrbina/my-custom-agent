"""Customer profile and portfolio tools."""

from __future__ import annotations

from collections import defaultdict

from google.adk.tools import ToolContext

from ..data import repository
from ..domain.risk_profiles import get_risk_profile
from ._common import current_customer, no_customer_error

CONCENTRATION_LIMIT_PCT = 40.0
HIGH_COST_TAC_PCT = 2.0


def get_customer_profile(tool_context: ToolContext) -> dict:
    """Returns the profile of the customer in this session.

    Includes name, age, income, goals, investment horizon, current APV setup
    and the investor risk profile (level 1-5, Chilean CMF-style suitability).
    """
    customer = current_customer(tool_context)
    if customer is None:
        return no_customer_error()
    profile = get_risk_profile(customer["risk_level"])
    return {
        "status": "success",
        "customer": {
            k: customer[k]
            for k in (
                "customer_id",
                "name",
                "age",
                "city",
                "occupation",
                "gross_monthly_income_clp",
                "investment_horizon_years",
                "goals",
                "apv",
            )
        },
        "risk_profile": profile.to_dict(),
        "data_notice": "Datos sintéticos de simulación.",
    }


def get_customer_portfolio(tool_context: ToolContext) -> dict:
    """Returns the current customer's mutual-fund portfolio with diagnostics.

    The result contains each holding (fund, account, amount, risk level, cost),
    the total value, allocation by asset class and currency, the weighted risk
    level, equity exposure versus the profile limit and suitability alerts
    (funds above the customer's risk level, concentration and high costs).
    """
    customer = current_customer(tool_context)
    if customer is None:
        return no_customer_error()

    profile = get_risk_profile(customer["risk_level"])
    holdings_out: list[dict] = []
    total = 0.0
    by_class: dict[str, float] = defaultdict(float)
    by_currency: dict[str, float] = defaultdict(float)
    weighted_risk = 0.0
    weighted_equity = 0.0
    weighted_tac = 0.0
    alerts: list[str] = []

    for h in customer["holdings"]:
        fund = repository.get_fund(h["fund_id"])
        if fund is None:
            alerts.append(f"Fondo {h['fund_id']} no encontrado en el catálogo.")
            continue
        amount = float(h["amount_clp"])
        total += amount
        by_class[fund["asset_class"]] += amount
        by_currency[fund["currency"]] += amount
        weighted_risk += fund["risk_level"] * amount
        weighted_equity += fund["equity_pct"] * amount
        weighted_tac += fund["tac_pct"] * amount
        holdings_out.append(
            {
                "fund_id": fund["fund_id"],
                "fund_name": fund["name"],
                "account": h["account"],
                "amount_clp": round(amount),
                "category": fund["category"],
                "risk_level": fund["risk_level"],
                "tac_pct": fund["tac_pct"],
                "return_1y_pct": fund["return_1y_pct"],
            }
        )
        if fund["risk_level"] > profile.level:
            alerts.append(
                f"{fund['name']} tiene riesgo {fund['risk_level']}/5, superior al "
                f"perfil del cliente ({profile.level}/5 {profile.name})."
            )
        if fund["tac_pct"] >= HIGH_COST_TAC_PCT:
            alerts.append(f"{fund['name']} tiene un costo alto (TAC {fund['tac_pct']}%).")

    if total == 0:
        return {"status": "success", "holdings": [], "total_clp": 0, "alerts": alerts}

    for h in holdings_out:
        h["weight_pct"] = round(100 * h["amount_clp"] / total, 1)
        if h["weight_pct"] > CONCENTRATION_LIMIT_PCT:
            alerts.append(
                f"Concentración: {h['fund_name']} representa {h['weight_pct']}% del portafolio."
            )

    equity_pct = weighted_equity / total
    if equity_pct > profile.max_equity_pct:
        alerts.append(
            f"Exposición a renta variable {equity_pct:.0f}% supera el máximo "
            f"sugerido para perfil {profile.name} ({profile.max_equity_pct}%)."
        )

    return {
        "status": "success",
        "customer_name": customer["name"],
        "risk_profile": {"level": profile.level, "name": profile.name},
        "total_clp": round(total),
        "holdings": sorted(holdings_out, key=lambda x: -x["amount_clp"]),
        "allocation_by_asset_class_pct": {
            k: round(100 * v / total, 1) for k, v in by_class.items()
        },
        "allocation_by_currency_pct": {
            k: round(100 * v / total, 1) for k, v in by_currency.items()
        },
        "weighted_risk_level": round(weighted_risk / total, 2),
        "equity_exposure_pct": round(equity_pct, 1),
        "max_equity_for_profile_pct": profile.max_equity_pct,
        "weighted_tac_pct": round(weighted_tac / total, 2),
        "alerts": alerts,
        "data_notice": "Datos sintéticos de simulación.",
    }
