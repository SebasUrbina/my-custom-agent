"""Chilean APV (Ahorro Previsional Voluntario) rules and simulation engine.

Pure, deterministic Python (no LLM) so it is unit-testable and auditable.

Rules modelled (D.L. 3.500, art. 20 L; Ley de Impuesto a la Renta, art. 42 bis):

* Régimen A: the State adds a bonus ("bonificación fiscal") equal to 15% of
  the yearly contribution, capped at 6 UTM per year.
* Régimen B: contributions are deducted from the taxable base of the
  "Impuesto Único de Segunda Categoría" (monthly cap 50 UF, yearly 600 UF),
  so the benefit equals the tax the worker stops paying.
* Combined yearly cap with tax benefit: 600 UF.

Simplifications (documented in the README): reference UF/UTM values are
fixed synthetic constants, mandatory contributions are approximated as a
flat 18.5% of income up to the "tope imponible", the bonus is credited at the
end of each year, and returns are real (UF terms). NOT financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Synthetic reference values (CLP). Update freely; everything derives from them.
# ---------------------------------------------------------------------------
UF_CLP: float = 39_600.0
UTM_CLP: float = 69_000.0

REGIME_A_BONUS_RATE = 0.15
REGIME_A_MAX_BONUS_UTM_YEAR = 6
REGIME_B_MAX_MONTHLY_UF = 50
APV_MAX_YEARLY_UF = 600
TOPE_IMPONIBLE_UF = 87.8
MANDATORY_CONTRIBUTION_RATE = 0.185  # ~AFP 10% + commission + 7% health

# Impuesto Único de Segunda Categoría, monthly brackets expressed in UTM.
# (upper_bound_utm, marginal_rate)
TAX_BRACKETS_UTM: list[tuple[float, float]] = [
    (13.5, 0.0),
    (30.0, 0.04),
    (50.0, 0.08),
    (70.0, 0.135),
    (90.0, 0.23),
    (120.0, 0.304),
    (310.0, 0.35),
    (float("inf"), 0.40),
]


def monthly_income_tax(taxable_clp: float) -> float:
    """Progressive monthly Impuesto Único de Segunda Categoría in CLP."""
    if taxable_clp <= 0:
        return 0.0
    tax = 0.0
    lower = 0.0
    for upper_utm, rate in TAX_BRACKETS_UTM:
        upper = upper_utm * UTM_CLP
        if taxable_clp > lower:
            tax += (min(taxable_clp, upper) - lower) * rate
        lower = upper
    return tax


def marginal_tax_rate(taxable_clp: float) -> float:
    """Marginal rate of the bracket the taxable income falls into."""
    for upper_utm, rate in TAX_BRACKETS_UTM:
        if taxable_clp <= upper_utm * UTM_CLP:
            return rate
    return TAX_BRACKETS_UTM[-1][1]


def taxable_income(gross_monthly_clp: float) -> float:
    """Approximates the taxable base after mandatory pension/health contributions."""
    capped = min(gross_monthly_clp, TOPE_IMPONIBLE_UF * UF_CLP)
    return max(gross_monthly_clp - capped * MANDATORY_CONTRIBUTION_RATE, 0.0)


@dataclass(frozen=True)
class RegimeResult:
    regime: str
    total_contributed_clp: float
    total_state_benefit_clp: float
    projected_balance_clp: float
    benefit_kept_in_fund: bool
    yearly_benefit_clp: float
    notes: list[str]

    def to_dict(self) -> dict:
        return {
            "regime": self.regime,
            "total_contributed_clp": round(self.total_contributed_clp),
            "total_state_benefit_clp": round(self.total_state_benefit_clp),
            "yearly_benefit_clp": round(self.yearly_benefit_clp),
            "projected_balance_clp": round(self.projected_balance_clp),
            "benefit_kept_in_fund": self.benefit_kept_in_fund,
            "benefit_pct_of_contributions": round(
                100 * self.total_state_benefit_clp / self.total_contributed_clp, 2
            )
            if self.total_contributed_clp
            else 0.0,
            "notes": self.notes,
        }


def _monthly_rate(annual_real_return_pct: float) -> float:
    return (1 + annual_real_return_pct / 100) ** (1 / 12) - 1


def _effective_monthly_contribution(monthly_contribution_clp: float) -> float:
    """Contribution eligible for tax benefits (600 UF / year == 50 UF / month)."""
    return min(monthly_contribution_clp, APV_MAX_YEARLY_UF * UF_CLP / 12)


def simulate_regime_a(
    monthly_contribution_clp: float, years: int, annual_real_return_pct: float
) -> RegimeResult:
    eligible_month = _effective_monthly_contribution(monthly_contribution_clp)
    yearly_bonus = min(
        REGIME_A_BONUS_RATE * eligible_month * 12,
        REGIME_A_MAX_BONUS_UTM_YEAR * UTM_CLP,
    )
    r = _monthly_rate(annual_real_return_pct)
    balance = 0.0
    for month in range(1, years * 12 + 1):
        balance = balance * (1 + r) + monthly_contribution_clp
        if month % 12 == 0:
            balance += yearly_bonus  # bonus credited once a year
    notes = [
        "Bonificación fiscal del 15% del ahorro anual, tope 6 UTM/año, "
        "depositada en la cuenta APV.",
        "Si retiras antes de pensionarte pierdes la bonificación (se devuelve "
        "a la Tesorería) y la rentabilidad del retiro tributa.",
    ]
    if monthly_contribution_clp > eligible_month:
        notes.append("El aporte supera el tope anual de 600 UF con beneficio tributario.")
    if yearly_bonus >= REGIME_A_MAX_BONUS_UTM_YEAR * UTM_CLP - 1:
        notes.append(
            "Alcanzas el tope de 6 UTM de bonificación: aportar más bajo el "
            "Régimen A no aumenta el beneficio estatal."
        )
    return RegimeResult(
        regime="A",
        total_contributed_clp=monthly_contribution_clp * 12 * years,
        total_state_benefit_clp=yearly_bonus * years,
        projected_balance_clp=balance,
        benefit_kept_in_fund=True,
        yearly_benefit_clp=yearly_bonus,
        notes=notes,
    )


def simulate_regime_b(
    monthly_contribution_clp: float,
    years: int,
    annual_real_return_pct: float,
    gross_monthly_income_clp: float,
) -> RegimeResult:
    base = taxable_income(gross_monthly_income_clp)
    deductible = min(
        _effective_monthly_contribution(monthly_contribution_clp),
        REGIME_B_MAX_MONTHLY_UF * UF_CLP,
        base,
    )
    monthly_saving = monthly_income_tax(base) - monthly_income_tax(base - deductible)
    r = _monthly_rate(annual_real_return_pct)
    balance = 0.0
    for _ in range(years * 12):
        balance = balance * (1 + r) + monthly_contribution_clp
    notes = [
        "El aporte se descuenta de la base del Impuesto Único: el beneficio "
        "es menor impuesto pagado (queda en tu bolsillo, no en el fondo).",
        "Al retirar como pensión tributa como renta; un retiro anticipado paga "
        "impuesto único más un recargo.",
    ]
    if monthly_saving == 0:
        notes.append(
            "Tu renta está en el tramo exento: el Régimen B no te entrega beneficio tributario."
        )
    return RegimeResult(
        regime="B",
        total_contributed_clp=monthly_contribution_clp * 12 * years,
        total_state_benefit_clp=monthly_saving * 12 * years,
        projected_balance_clp=balance,
        benefit_kept_in_fund=False,
        yearly_benefit_clp=monthly_saving * 12,
        notes=notes,
    )


def compare_regimes(
    monthly_contribution_clp: float,
    years: int,
    annual_real_return_pct: float,
    gross_monthly_income_clp: float,
) -> dict:
    """Simulates both regimes and recommends the one with the larger benefit."""
    a = simulate_regime_a(monthly_contribution_clp, years, annual_real_return_pct)
    b = simulate_regime_b(
        monthly_contribution_clp, years, annual_real_return_pct, gross_monthly_income_clp
    )
    base = taxable_income(gross_monthly_income_clp)
    marginal = marginal_tax_rate(base)
    recommended = "A" if a.total_state_benefit_clp >= b.total_state_benefit_clp else "B"
    rationale = f"Tu tasa marginal estimada es {marginal * 100:.1f}%. " + (
        "La bonificación del 15% del Régimen A supera el ahorro tributario del B."
        if recommended == "A"
        else "Tu tasa marginal supera el 15%, por lo que la rebaja tributaria "
        "del Régimen B entrega más beneficio que la bonificación del A."
    )
    return {
        "regime_a": a.to_dict(),
        "regime_b": b.to_dict(),
        "recommended_regime": recommended,
        "rationale": rationale,
        "marginal_tax_rate_pct": round(marginal * 100, 1),
        "estimated_monthly_taxable_income_clp": round(base),
    }
