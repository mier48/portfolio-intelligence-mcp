"""Tests for rebalancing, simulation, stress, profile, holdings."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from portfolio_intelligence.infrastructure.errors import AppError
from portfolio_intelligence.models.domain import (
    AssetShock,
    FeeModel,
    InvestorProfile,
    Position,
    Scenario,
)
from portfolio_intelligence.services import (
    holdings,
    profile,
    rebalancing,
    simulation,
    stress,
)
from tests.conftest import make_portfolio


def test_rebalance_sell_all() -> None:
    p = make_portfolio(cash="0")
    res = rebalancing.calculate_rebalancing(p, {"AAA": 0.0, "BBB": 0.0})
    sells = {t.instrument_id: t for t in res.trades}
    assert sells["AAA"].quantity == Decimal("10")
    assert sells["BBB"].quantity == Decimal("5")
    assert res.residual_cash_base == Decimal("2000")
    assert "TAXES_NOT_INCLUDED" in " ".join(res.warnings)


def test_rebalance_target_unknown_instrument_rejected() -> None:
    p = make_portfolio(cash="2000", positions=[])
    with pytest.raises(AppError):
        rebalancing.calculate_rebalancing(p, {"AAA": 0.4})


def test_rebalance_buy_with_lots_and_fees() -> None:
    small = Position(
        instrument_id="AAA",
        quantity=Decimal("1"),
        current_price=Decimal("100"),
        price_currency="EUR",
        fx_to_base=Decimal("1"),
        asset_class="equity",
    )
    p = make_portfolio(cash="2000", positions=[small])
    res = rebalancing.calculate_rebalancing(
        p,
        {"AAA": 0.4},
        lot_sizes={"AAA": Decimal("3")},
        fee_model=FeeModel(fixed=Decimal("0"), pct=0.0),
    )
    # total 2100; target 840; diff 740 -> 7 units -> 2 lots of 3 -> 6
    buys = [t for t in res.trades if t.side == "buy"]
    assert buys[0].quantity == Decimal("6")


def test_rebalance_lot_rounding_existing() -> None:
    p = make_portfolio(cash="1000")
    res = rebalancing.calculate_rebalancing(
        p, {"AAA": 0.5, "BBB": 0.1}, lot_sizes={"AAA": Decimal("4")}
    )
    # total 3000; AAA target 1500 (have 1000) -> buy 5 -> 1 lot of 4 -> 4
    buys = {t.instrument_id: t for t in res.trades if t.side == "buy"}
    assert buys["AAA"].quantity == Decimal("4")
    sells = {t.instrument_id: t for t in res.trades if t.side == "sell"}
    assert sells["BBB"].quantity == Decimal("3")  # target 300, have 1000 -> sell 700 -> 3.5 -> 3


def test_rebalance_unknown_target() -> None:
    with pytest.raises(AppError):
        rebalancing.calculate_rebalancing(make_portfolio(), {"ZZZ": 0.5})


def test_simulation_closed_form() -> None:
    # r_annual=0.05, monthly m=(1.05)^(1/12)-1, 12 months, contrib 100
    r = 1.05 ** (1 / 12) - 1
    expected = 1000 * (1 + r) ** 12 + 100 * (((1 + r) ** 12 - 1) / r)
    res = simulation.simulate_scenario("s", 0.05, Decimal("1000"), Decimal("100"), 12)
    assert float(res.final_value_nominal) == pytest.approx(expected, abs=0.01)
    assert res.total_contributions == Decimal("2200.00")
    assert len(res.path) == 1  # yearly only


def test_simulation_zero_return() -> None:
    res = simulation.simulate_scenario("flat", 0.0, Decimal("0"), Decimal("100"), 6)
    assert res.final_value_nominal == Decimal("600.00")


def test_stress_asset_and_currency_shock() -> None:
    p = make_portfolio(cash="0")
    sc = Scenario(
        name="crash",
        asset_shocks=[AssetShock(instrument_id="AAA", shock=-0.10)],
        currency_shocks=[],
    )
    (res,) = stress.run_stress_test(p, [sc])
    assert res.impact_base == Decimal("-100.000000")
    assert res.impact_pct == pytest.approx(-0.05)


def test_stress_rate_shock_requires_duration() -> None:
    pos = Position(
        instrument_id="BND",
        quantity=Decimal("1"),
        current_price=Decimal("100"),
        price_currency="EUR",
        fx_to_base=Decimal("1"),
        asset_class="bond",
        duration=5.0,
    )
    p = make_portfolio(cash="0", positions=[pos])
    p2 = make_portfolio(
        cash="0",
        positions=[
            Position(
                instrument_id="BND2",
                quantity=Decimal("1"),
                current_price=Decimal("100"),
                price_currency="EUR",
                fx_to_base=Decimal("1"),
                asset_class="bond",
            ),
        ],
    )
    sc = Scenario(name="rates", rate_shock=0.01)
    (r1,) = stress.run_stress_test(p, [sc])
    assert r1.positions[0].impact == Decimal("-5.00")  # -5*0.01*100
    (r2,) = stress.run_stress_test(p2, [sc])
    assert r2.positions[0].impact == Decimal("0")
    assert r2.positions[0].skipped


def test_holdings_spec_acceptance() -> None:
    p = make_portfolio()
    res = holdings.analyze_holdings(p)
    assert res.total_value_base == Decimal("3000")
    assert res.cash_weight == pytest.approx(1 / 3)
    assert res.weight_sum_error < 1e-6
    weights = {x.instrument_id: x.weight for x in res.positions}
    assert weights["AAA"] == pytest.approx(1 / 3)
    assert weights["BBB"] == pytest.approx(1 / 3)
    assert res.exposure_by_asset_class["equity"] == pytest.approx(1 / 3)


def test_holdings_stale_prices() -> None:
    pos = Position(
        instrument_id="OLD",
        quantity=Decimal("1"),
        current_price=Decimal("10"),
        price_currency="EUR",
        fx_to_base=Decimal("1"),
        asset_class="equity",
        as_of=datetime(2020, 1, 1, tzinfo=UTC),
    )
    p = make_portfolio(positions=[pos], as_of=datetime(2024, 1, 1, tzinfo=UTC))
    res = holdings.analyze_holdings(p, max_price_age_seconds=3600)
    assert res.stale_instruments == ["OLD"]


def test_profile_validation() -> None:
    res = profile.validate_profile(InvestorProfile())
    assert "base_currency" in res.missing_fields
    assert res.disclaimers

    p2 = InvestorProfile(
        base_currency="EUR",
        investable_capital=Decimal("5000"),
        horizon_months=6,
        risk_tolerance="high",
        risk_capacity="low",
        liquidity_needs=Decimal("9000"),
        investment_objective="growth",
        max_acceptable_drawdown=0.4,
    )
    res2 = profile.validate_profile(p2)
    assert any("liquidity_needs" in i for i in res2.inconsistencies)
    assert any("CAPACITY" in w for w in res2.warnings)
    # suggested cap = min(0.4, capacity low 0.10) = 0.10
    assert res2.applicable_constraints["suggested_max_drawdown_cap"] == pytest.approx(0.10)
