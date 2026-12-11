"""Unit tests for the function tools (no LLM)."""

from investment_agent.tools import (
    get_customer_portfolio,
    get_customer_profile,
    get_fund_details,
    search_mutual_funds,
    simulate_apv,
)
from investment_agent.tools._common import STATE_APV_HISTORY


# --- profile & portfolio ----------------------------------------------------
def test_profile_contains_risk_level(ctx_camila):
    res = get_customer_profile(ctx_camila)
    assert res["status"] == "success"
    assert res["customer"]["name"] == "Camila Rojas Fuentes"
    assert res["risk_profile"]["level"] == 4
    assert "rut" not in res["customer"]  # PII minimisation


def test_tools_require_bound_customer(ctx_anonymous):
    for result in (
        get_customer_profile(ctx_anonymous),
        get_customer_portfolio(ctx_anonymous),
        simulate_apv(100_000, ctx_anonymous),
        search_mutual_funds(ctx_anonymous),
    ):
        assert result["status"] == "error"


def test_portfolio_totals_and_alerts(ctx_jorge):
    res = get_customer_portfolio(ctx_jorge)
    assert res["status"] == "success"
    assert res["total_clp"] == 9_500_000 + 5_200_000 + 1_800_000
    assert abs(sum(h["weight_pct"] for h in res["holdings"]) - 100) < 0.5
    # Jorge is conservative (2) and holds an equity fund with risk 4
    assert any("Acciones Chile" in a for a in res["alerts"])
    assert res["equity_exposure_pct"] > res["max_equity_for_profile_pct"]


# --- APV --------------------------------------------------------------------
def test_simulate_apv_compare_and_memory(ctx_camila):
    res = simulate_apv(150_000, ctx_camila)
    assert res["status"] == "success"
    assert res["recommended_regime"] in {"A", "B"}
    assert {"regime_a", "regime_b", "scenarios"} <= res.keys()
    assert res["inputs"]["years"] == 65 - 34
    s = res["scenarios"]
    assert s["pesimista"]["projected_balance_clp"] < s["optimista"]["projected_balance_clp"]
    assert len(ctx_camila.state[STATE_APV_HISTORY]) == 1


def test_simulate_apv_memory_is_bounded(ctx_camila):
    for amount in range(1, 9):
        simulate_apv(amount * 10_000, ctx_camila, regime="A", years=5)
    assert len(ctx_camila.state[STATE_APV_HISTORY]) == 5


def test_simulate_apv_validation(ctx_camila):
    assert simulate_apv(0, ctx_camila)["status"] == "error"
    assert simulate_apv(100_000, ctx_camila, regime="C")["status"] == "error"
    assert simulate_apv(100_000, ctx_camila, annual_real_return_pct=40)["status"] == "error"


def test_high_income_gets_regime_b(ctx_rodrigo):
    res = simulate_apv(500_000, ctx_rodrigo)
    assert res["recommended_regime"] == "B"


# --- funds ------------------------------------------------------------------
def test_search_enforces_suitability_by_default(ctx_jorge):
    res = search_mutual_funds(ctx_jorge, limit=10)
    assert res["count"] > 0
    assert all(f["risk_level"] <= 2 for f in res["funds"])
    assert all(f["suitable_for_customer"] for f in res["funds"])


def test_search_above_profile_is_flagged(ctx_jorge):
    res = search_mutual_funds(ctx_jorge, max_risk_level=5, limit=10)
    assert "suitability_warning" in res
    assert any(not f["suitable_for_customer"] for f in res["funds"])


def test_search_filters(ctx_camila):
    res = search_mutual_funds(ctx_camila, apv_eligible_only=True, currency="USD", sort_by="cost")
    assert all(f["apv_eligible"] and f["currency"] == "USD" for f in res["funds"])
    costs = [f["tac_pct"] for f in res["funds"]]
    assert costs == sorted(costs)


def test_search_text_query_accent_insensitive(ctx_camila):
    res = search_mutual_funds(ctx_camila, query="tecnologia", max_risk_level=5)
    assert any(f["fund_id"] == "FM-AS-015" for f in res["funds"])


def test_search_invalid_sort(ctx_camila):
    assert search_mutual_funds(ctx_camila, sort_by="hype")["status"] == "error"


def test_search_no_results_message(ctx_camila):
    res = search_mutual_funds(ctx_camila, query="bitcoin")
    assert res["count"] == 0 and "message" in res


def test_fund_details(ctx_camila):
    assert get_fund_details("fm-bm-008", ctx_camila)["fund"]["name"].startswith("FM Pacífico")
    assert get_fund_details("NOPE", ctx_camila)["status"] == "error"
