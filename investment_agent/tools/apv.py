"""APV (Ahorro Previsional Voluntario) simulation tool."""

from __future__ import annotations

from datetime import UTC, datetime

from google.adk.tools import ToolContext

from .. import config
from ..domain import apv
from ..domain.risk_profiles import get_risk_profile
from ._common import STATE_APV_HISTORY, current_customer, no_customer_error

RETIREMENT_AGE = 65
MAX_YEARS = 50
MAX_MONTHLY_CONTRIBUTION_CLP = 20_000_000


def simulate_apv(
    monthly_contribution_clp: int,
    tool_context: ToolContext,
    regime: str = "compare",
    years: int = 0,
    annual_real_return_pct: float = -1.0,
) -> dict:
    """Simulates Chilean APV savings under Régimen A, Régimen B or both.

    Régimen A: the State adds a 15% bonus on yearly savings (cap 6 UTM/year).
    Régimen B: contributions reduce the taxable income (cap 50 UF/month), so
    the benefit is the income tax saved, computed from the customer's income.

    Args:
        monthly_contribution_clp: Monthly APV contribution in Chilean pesos.
        regime: "A", "B" or "compare" (default) to simulate both and recommend.
        years: Saving horizon in years. Use 0 to default to years until age 65.
        annual_real_return_pct: Expected real yearly return (%). Use -1 to
            default to the expected return of the customer's risk profile.

    Returns:
        Projected balances, total state benefit, recommended regime with its
        rationale, pessimistic/optimistic scenarios and assumptions.
    """
    customer = current_customer(tool_context)
    if customer is None:
        return no_customer_error()

    regime = (regime or "compare").strip().upper()
    if regime not in {"A", "B", "COMPARE"}:
        return {
            "status": "error",
            "message": "El régimen debe ser 'A', 'B' o 'compare'.",
        }
    if monthly_contribution_clp <= 0:
        return {
            "status": "error",
            "message": "El aporte mensual debe ser mayor a 0 CLP: pregunta al cliente cuánto quiere ahorrar.",
        }
    if monthly_contribution_clp > MAX_MONTHLY_CONTRIBUTION_CLP:
        return {
            "status": "error",
            "message": f"El aporte mensual excede el máximo simulable ({MAX_MONTHLY_CONTRIBUTION_CLP:,} CLP).",
        }

    if years <= 0:
        years = max(RETIREMENT_AGE - customer["age"], 1)
    years = min(years, MAX_YEARS)

    profile = get_risk_profile(customer["risk_level"])
    if annual_real_return_pct < 0:
        annual_real_return_pct = profile.expected_real_return_pct
    if annual_real_return_pct > 15:
        return {
            "status": "error",
            "message": "Una rentabilidad real anual sobre 15% no es un supuesto razonable para simular.",
        }

    income = customer["gross_monthly_income_clp"]
    comparison = apv.compare_regimes(
        monthly_contribution_clp, years, annual_real_return_pct, income
    )

    chosen = comparison["recommended_regime"] if regime == "COMPARE" else regime
    spread = profile.volatility_pct * 0.3
    scenarios = {}
    for label, rate in (
        ("pesimista", max(annual_real_return_pct - spread, 0.0)),
        ("base", annual_real_return_pct),
        ("optimista", annual_real_return_pct + spread),
    ):
        if chosen == "A":
            res = apv.simulate_regime_a(monthly_contribution_clp, years, rate)
        else:
            res = apv.simulate_regime_b(monthly_contribution_clp, years, rate, income)
        scenarios[label] = {
            "annual_real_return_pct": round(rate, 2),
            "projected_balance_clp": round(res.projected_balance_clp),
        }

    result: dict = {
        "status": "success",
        "customer_name": customer["name"],
        "inputs": {
            "monthly_contribution_clp": monthly_contribution_clp,
            "years": years,
            "annual_real_return_pct": annual_real_return_pct,
            "risk_profile": f"{profile.level} - {profile.name}",
            "gross_monthly_income_clp": income,
        },
        "scenarios_for_regime": chosen,
        "scenarios": scenarios,
        "assumptions": {
            "uf_clp": apv.UF_CLP,
            "utm_clp": apv.UTM_CLP,
            "returns": "Reales (en UF), sin comisiones de administración.",
            "disclaimer": "Simulación con datos y supuestos sintéticos. No es asesoría financiera.",
        },
    }
    if regime == "COMPARE":
        result.update(comparison)
    elif regime == "A":
        result["regime_a"] = comparison["regime_a"]
        result["marginal_tax_rate_pct"] = comparison["marginal_tax_rate_pct"]
    else:
        result["regime_b"] = comparison["regime_b"]
        result["marginal_tax_rate_pct"] = comparison["marginal_tax_rate_pct"]

    # Memory: remember the last simulations for this user across sessions.
    history = list(tool_context.state.get(STATE_APV_HISTORY, []))
    history.append(
        {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "monthly_contribution_clp": monthly_contribution_clp,
            "years": years,
            "regime": regime,
            "recommended_regime": comparison["recommended_regime"],
        }
    )
    tool_context.state[STATE_APV_HISTORY] = history[-config.MAX_REMEMBERED_SIMULATIONS :]
    return result
