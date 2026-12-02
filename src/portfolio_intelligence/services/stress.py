"""Stress-test engine: linear instantaneous shocks on current values.

Method: each scenario applies additive relative shocks to current position
values (asset-level, then asset-class, then currency shocks applied to
fx_to_base), plus an optional parallel rate shock for positions carrying a
``duration`` (price change ~= -duration * rate_move). Positions without a
duration cannot take a rate shock and are skipped with an explicit reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from portfolio_intelligence.models.domain import Portfolio, Scenario


@dataclass
class PositionImpact:
    instrument_id: str
    value_before: Decimal
    value_after: Decimal
    impact: Decimal
    applied_shocks: list[str]
    skipped: list[str] = field(default_factory=list)


@dataclass
class ScenarioImpact:
    name: str
    total_before: Decimal
    total_after: Decimal
    impact_base: Decimal
    impact_pct: float
    positions: list[PositionImpact]
    cash_impact: Decimal
    notes: list[str] = field(default_factory=list)


def run_stress_test(portfolio: Portfolio, scenarios: list[Scenario]) -> list[ScenarioImpact]:
    results: list[ScenarioImpact] = []
    for scenario in scenarios:
        asset_map = {s.instrument_id: s.shock for s in scenario.asset_shocks}
        group_map = {s.asset_class: s.shock for s in scenario.group_shocks}
        ccy_map = {s.currency: s.shock for s in scenario.currency_shocks}

        positions_out: list[PositionImpact] = []
        total_before = portfolio.cash
        total_after = portfolio.cash * (1 + Decimal(str(scenario.cash_shock)))
        cash_impact = total_after - portfolio.cash

        for pos in portfolio.positions:
            value = pos.quantity * pos.current_price * pos.fx_to_base
            total_before += value
            applied: list[str] = []
            skipped: list[str] = []
            shock = Decimal("0")

            if pos.instrument_id in asset_map:
                shock += Decimal(str(asset_map[pos.instrument_id]))
                applied.append(f"asset:{asset_map[pos.instrument_id]}")
            if pos.asset_class in group_map:
                shock += Decimal(str(group_map[pos.asset_class]))
                applied.append(f"group:{group_map[pos.asset_class]}")

            new_fx = pos.fx_to_base
            if pos.price_currency in ccy_map:
                cs = Decimal(str(ccy_map[pos.price_currency]))
                new_fx = pos.fx_to_base * (1 + cs)
                applied.append(f"currency:{ccy_map[pos.price_currency]}")

            if scenario.rate_shock is not None:
                if pos.duration is not None:
                    rate_impact = -Decimal(str(pos.duration)) * Decimal(str(scenario.rate_shock))
                    shock += rate_impact
                    applied.append(
                        f"rate:{-pos.duration * scenario.rate_shock:.6f} (duration={pos.duration})"
                    )
                else:
                    skipped.append(
                        "RATE_SHOCK_SKIPPED: position has no duration; "
                        "interest-rate sensitivity is undefined"
                    )

            shocked = pos.quantity * pos.current_price * new_fx * (1 + shock)
            if shocked < 0:
                shocked = Decimal("0")
            total_after += shocked
            positions_out.append(
                PositionImpact(
                    instrument_id=pos.instrument_id,
                    value_before=value,
                    value_after=shocked,
                    impact=shocked - value,
                    applied_shocks=applied,
                    skipped=skipped,
                )
            )

        impact = total_after - total_before
        results.append(
            ScenarioImpact(
                name=scenario.name,
                total_before=total_before,
                total_after=total_after,
                impact_base=impact,
                impact_pct=float(impact / total_before) if total_before > 0 else 0.0,
                positions=positions_out,
                cash_impact=cash_impact,
            )
        )
    return results
