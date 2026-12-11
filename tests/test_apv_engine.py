"""Unit tests for the deterministic APV engine (no LLM)."""

import pytest

from investment_agent.domain import apv


def test_tax_exempt_bracket_pays_nothing():
    assert apv.monthly_income_tax(13 * apv.UTM_CLP) == 0
    assert apv.marginal_tax_rate(10 * apv.UTM_CLP) == 0


def test_tax_is_progressive():
    low = apv.monthly_income_tax(20 * apv.UTM_CLP)
    high = apv.monthly_income_tax(100 * apv.UTM_CLP)
    # 20 UTM: (20-13.5) * 4%
    assert low == pytest.approx(6.5 * 0.04 * apv.UTM_CLP)
    assert high > low * 10


def test_regime_a_bonus_capped_at_6_utm():
    res = apv.simulate_regime_a(2_000_000, years=1, annual_real_return_pct=0)
    assert res.yearly_benefit_clp == pytest.approx(6 * apv.UTM_CLP)


def test_regime_a_bonus_is_15_percent_below_cap():
    res = apv.simulate_regime_a(100_000, years=1, annual_real_return_pct=0)
    assert res.yearly_benefit_clp == pytest.approx(0.15 * 1_200_000)
    # zero return: balance == contributions + bonus
    assert res.projected_balance_clp == pytest.approx(1_200_000 + 180_000)


def test_regime_b_no_benefit_for_exempt_income():
    res = apv.simulate_regime_b(50_000, 10, 3.0, gross_monthly_income_clp=800_000)
    assert res.total_state_benefit_clp == 0
    assert any("exento" in n for n in res.notes)


def test_low_income_prefers_a_high_income_prefers_b():
    low = apv.compare_regimes(100_000, 20, 3.0, gross_monthly_income_clp=1_450_000)
    high = apv.compare_regimes(500_000, 20, 3.0, gross_monthly_income_clp=7_800_000)
    assert low["recommended_regime"] == "A"
    assert high["recommended_regime"] == "B"


def test_compound_growth_positive():
    flat = apv.simulate_regime_b(100_000, 10, 0.0, 3_000_000)
    grown = apv.simulate_regime_b(100_000, 10, 5.0, 3_000_000)
    assert flat.projected_balance_clp == pytest.approx(12_000_000)
    assert grown.projected_balance_clp > flat.projected_balance_clp
