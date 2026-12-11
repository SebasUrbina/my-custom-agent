"""Investor risk profiles (5 levels), modelled on Chilean market practice.

The Chilean CMF requires intermediaries to profile clients (suitability /
"idoneidad") by combining *financial capacity* (income, wealth, horizon,
liquidity needs) and *risk tolerance*. Institutions commonly map clients to
five levels. Names and expected returns below are SYNTHETIC and only used
for simulation purposes; they are not investment advice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RiskProfile:
    level: int
    name: str
    description: str
    max_equity_pct: int
    typical_instruments: str
    # Synthetic expected real annual return (in UF terms) used by simulators.
    expected_real_return_pct: float
    # Synthetic annual volatility used to build pessimistic/optimistic bands.
    volatility_pct: float
    # Matching Chilean AFP multi-fund, used as an intuitive reference.
    afp_fund_reference: str

    def to_dict(self) -> dict:
        return asdict(self)


RISK_PROFILES: dict[int, RiskProfile] = {
    1: RiskProfile(
        level=1,
        name="Muy Conservador",
        description=(
            "Prioriza la preservación del capital y la liquidez; no tolera pérdidas temporales."
        ),
        max_equity_pct=0,
        typical_instruments="Money market, depósitos a plazo, deuda < 365 días",
        expected_real_return_pct=1.5,
        volatility_pct=1.0,
        afp_fund_reference="Fondo E",
    ),
    2: RiskProfile(
        level=2,
        name="Conservador",
        description=("Busca crecimiento moderado del capital aceptando volatilidad acotada."),
        max_equity_pct=20,
        typical_instruments="Deuda de mediano/largo plazo en UF, bonos corporativos",
        expected_real_return_pct=2.5,
        volatility_pct=3.5,
        afp_fund_reference="Fondo D",
    ),
    3: RiskProfile(
        level=3,
        name="Moderado",
        description=(
            "Equilibra rentabilidad y seguridad; acepta caídas temporales en "
            "horizontes de mediano plazo."
        ),
        max_equity_pct=50,
        typical_instruments="Fondos balanceados, mezcla renta fija y variable",
        expected_real_return_pct=3.8,
        volatility_pct=7.0,
        afp_fund_reference="Fondo C",
    ),
    4: RiskProfile(
        level=4,
        name="Agresivo",
        description=(
            "Busca maximizar rentabilidad de largo plazo y soporta caídas "
            "importantes de corto plazo."
        ),
        max_equity_pct=80,
        typical_instruments="Renta variable local e internacional",
        expected_real_return_pct=5.0,
        volatility_pct=11.0,
        afp_fund_reference="Fondo B",
    ),
    5: RiskProfile(
        level=5,
        name="Muy Agresivo",
        description=(
            "Persigue la máxima valorización asumiendo riesgos elevados y "
            "pérdidas severas potenciales."
        ),
        max_equity_pct=100,
        typical_instruments="Acciones emergentes, sectoriales, alternativos",
        expected_real_return_pct=6.2,
        volatility_pct=15.0,
        afp_fund_reference="Fondo A",
    ),
}


def get_risk_profile(level: int) -> RiskProfile:
    """Returns the risk profile for a level in [1, 5]."""
    if level not in RISK_PROFILES:
        raise ValueError(f"Risk level must be between 1 and 5, got {level}")
    return RISK_PROFILES[level]
