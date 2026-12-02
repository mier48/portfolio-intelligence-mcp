"""Deterministic investment simulation under explicit scenarios.

Contributions occur at month end. Annual effective rates convert to monthly
via ``(1 + r) ** (1/12) - 1``; fees (annual pct) and inflation convert the
same way. Values are computed in float and reported as Decimal strings.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass
class PathPoint:
    month: int
    year: int
    nominal_value: Decimal
    real_value: Decimal
    cumulative_contributions: Decimal
    cumulative_returns: Decimal


@dataclass
class ScenarioResult:
    name: str
    annual_return: float
    final_value_nominal: Decimal
    final_value_real: Decimal
    total_contributions: Decimal
    total_return_nominal: Decimal
    path: list[PathPoint]


def _d(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"))


def simulate_scenario(
    name: str,
    annual_return: float,
    initial_capital: Decimal,
    monthly_contribution: Decimal,
    horizon_months: int,
    fee_annual_pct: float = 0.0,
    inflation_annual: float | None = None,
    include_monthly: bool = False,
    monthly_cap: int = 600,
) -> ScenarioResult:
    r_m = (1.0 + annual_return) ** (1.0 / 12.0) - 1.0
    fee_m = (1.0 + fee_annual_pct) ** (1.0 / 12.0) - 1.0
    infl_m = (1.0 + inflation_annual) ** (1.0 / 12.0) - 1.0 if inflation_annual else 0.0

    value = float(initial_capital)
    real_value = float(initial_capital)
    contrib = float(initial_capital)
    monthly = float(monthly_contribution)

    path: list[PathPoint] = []
    for month in range(1, horizon_months + 1):
        value *= 1.0 + r_m - fee_m
        real_value *= (1.0 + r_m - fee_m) / (1.0 + infl_m)
        value += monthly  # month-end contribution
        real_value += monthly
        contrib += monthly
        if month % 12 == 0 or (include_monthly and month <= monthly_cap):
            path.append(
                PathPoint(
                    month=month,
                    year=(month - 1) // 12 + 1,
                    nominal_value=_d(value),
                    real_value=_d(real_value),
                    cumulative_contributions=_d(contrib),
                    cumulative_returns=_d(value - contrib),
                )
            )
    return ScenarioResult(
        name=name,
        annual_return=annual_return,
        final_value_nominal=_d(value),
        final_value_real=_d(real_value),
        total_contributions=_d(contrib),
        total_return_nominal=_d(value - contrib),
        path=path,
    )
