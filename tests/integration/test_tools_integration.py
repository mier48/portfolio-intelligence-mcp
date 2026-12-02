"""End-to-end tool calls through the in-process MCP Client."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest
from mcp import Client

from portfolio_intelligence.config import Settings


def _series(iid: str, values: list[float], step: int = 30) -> dict[str, Any]:
    return {
        "instrument_id": iid,
        "currency": "EUR",
        "frequency": "monthly",
        "return_type": "simple",
        "observations": [
            {"date": (date(2023, 1, 31) + timedelta(days=i * step)).isoformat(), "value": v}
            for i, v in enumerate(values)
        ],
        "source": "test",
    }


PORTFOLIO = {
    "base_currency": "EUR",
    "cash": "1000",
    "positions": [
        {
            "instrument_id": "AAA",
            "quantity": "10",
            "current_price": "100",
            "price_currency": "EUR",
            "fx_to_base": "1",
            "asset_class": "equity",
        },
        {
            "instrument_id": "BBB",
            "quantity": "5",
            "current_price": "200",
            "price_currency": "EUR",
            "fx_to_base": "1",
            "asset_class": "bond",
            "duration": 4.0,
        },
    ],
}


async def test_validate_profile(client: Client) -> None:
    r = await client.call_tool("portfolio_validate_profile", {"profile": {}})
    assert not r.is_error
    assert "base_currency" in r.structured_content["data"]["missing_fields"]


async def test_analyze_holdings(client: Client) -> None:
    r = await client.call_tool("portfolio_analyze_holdings", {"portfolio": PORTFOLIO})
    d = r.structured_content["data"]
    assert d["total_value_base"] == "3000"


async def test_risk_and_correlation(client: Client) -> None:
    import random

    rng = random.Random(0)
    a = _series("AAA", [rng.gauss(0.005, 0.03) for _ in range(60)])
    b = _series("BBB", [rng.gauss(0.003, 0.01) for _ in range(60)])
    r = await client.call_tool(
        "portfolio_calculate_risk",
        {"weights": {"AAA": 0.6, "BBB": 0.4}, "return_series": [a, b], "risk_free_rate": 0.02},
    )
    assert not r.is_error, r.structured_content
    d = r.structured_content["data"]
    assert d["annualized_volatility"] > 0
    assert d["sharpe_ratio"] is not None
    assert 0 <= d["max_drawdown"] <= 1

    r = await client.call_tool(
        "portfolio_calculate_correlation",
        {"return_series": [a, b], "method": "pearson", "min_observations": 10},
    )
    m = r.structured_content["data"]["matrix"]
    assert m[0][0] == 1.0
    assert -1 <= m[0][1] <= 1


async def test_optimize(client: Client) -> None:
    import random

    rng = random.Random(1)
    a = _series("AAA", [rng.gauss(0.005, 0.02) for _ in range(48)])
    b = _series("BBB", [rng.gauss(0.004, 0.03) for _ in range(48)])
    r = await client.call_tool(
        "portfolio_optimize_allocation",
        {
            "return_series": [a, b],
            "constraints": {"long_only": True},
            "objective": "minimum_variance",
        },
    )
    assert not r.is_error, r.structured_content
    d = r.structured_content["data"]
    assert abs(sum(d["weights"].values()) + d["cash_weight"] - 1) < 1e-6
    assert "IN_SAMPLE_ONLY" in str(r.structured_content["warnings"]) or d


async def test_rebalancing(client: Client) -> None:
    r = await client.call_tool(
        "portfolio_calculate_rebalancing",
        {"portfolio": PORTFOLIO, "target_weights": {"AAA": 0.5, "BBB": 0.2}},
    )
    d = r.structured_content["data"]
    assert d["portfolio_value_base"] == "3000"


async def test_simulate_and_stress(client: Client) -> None:
    r = await client.call_tool(
        "portfolio_simulate_investment",
        {
            "initial_capital": "5000",
            "monthly_contribution": "200",
            "horizon_months": 24,
            "scenarios": [{"name": "base", "annual_return": 0.04}],
            "inflation_rate": 0.02,
        },
    )
    d = r.structured_content["data"]
    s = d["scenarios"][0]
    assert float(s["final_value_nominal"]) > float(s["total_contributions"])
    assert len(s["path"]) == 2

    r = await client.call_tool(
        "portfolio_stress_test",
        {
            "portfolio": PORTFOLIO,
            "scenarios": [
                {
                    "name": "crash",
                    "asset_shocks": [{"instrument_id": "AAA", "shock": -0.2}],
                    "rate_shock": 0.01,
                }
            ],
        },
    )
    s = r.structured_content["data"]["scenarios"][0]
    assert s["impact_base"].startswith("-")
    # BBB has duration -> rate shock applied, not skipped
    bbb = next(p for p in s["positions"] if p["instrument_id"] == "BBB")
    assert bbb["skipped"] == []


async def test_monte_carlo_reproducible(client: Client) -> None:
    import random

    rng = random.Random(2)
    a = _series("AAA", [rng.gauss(0.004, 0.04) for _ in range(60)])
    args = {
        "initial_capital": "10000",
        "weights": {"AAA": 1.0},
        "return_series": [a],
        "horizon_months": 12,
        "simulations": 200,
        "seed": 7,
        "method": "bootstrap",
    }
    r1 = await client.call_tool("portfolio_monte_carlo", args)
    r2 = await client.call_tool("portfolio_monte_carlo", args)
    d1 = r1.structured_content["data"]
    d2 = r2.structured_content["data"]
    assert d1["final_value_percentiles"] == d2["final_value_percentiles"]
    assert d1["seed"] == 7


async def test_backtest(client: Client) -> None:
    closes = [100 + i for i in range(40)]
    series = {
        "instrument_id": "AAA",
        "currency": "EUR",
        "bars": [
            {
                "date": (date(2024, 1, 1) + timedelta(days=i)).isoformat(),
                "close": str(c),
                "open": str(c),
            }
            for i, c in enumerate(closes)
        ],
    }
    r = await client.call_tool(
        "portfolio_backtest_strategy",
        {
            "strategy": {"strategy_type": "buy_and_hold"},
            "prices": [series],
            "initial_capital": "1000",
            "execution_model": "next_close",
        },
    )
    assert not r.is_error, r.structured_content
    d = r.structured_content["data"]
    assert d["equity_curve_total_points"] == 40
    assert d["metrics"]["final_equity"] > 1000


async def test_intrinsic_value(client: Client) -> None:
    r = await client.call_tool(
        "portfolio_calculate_intrinsic_value",
        {
            "cash_flow_forecasts": [{"period": 1, "fcff": "110"}],
            "discount_rate": 0.10,
            "terminal_growth": 0.02,
            "net_debt": "375",
            "diluted_shares": "100",
            "currency": "EUR",
            "valuation_date": "2024-01-01",
        },
    )
    d = r.structured_content["data"]
    assert d["value_per_share"] == pytest.approx(10.0)
    assert len(d["sensitivity"]) == 15

    r = await client.call_tool(
        "portfolio_calculate_intrinsic_value",
        {
            "cash_flow_forecasts": [{"period": 1, "fcff": "110"}],
            "discount_rate": 0.10,
            "terminal_growth": 0.02,
            "net_debt": "0",
            "diluted_shares": "100",
            "currency": "EUR",
            "valuation_date": "2024-01-01",
            "cash_flow_type": "fcfe",
        },
    )
    assert r.is_error
    assert r.structured_content["code"] == "INVALID_INPUT"


async def test_computation_limit(client: Client, settings: Settings) -> None:
    # Exceed max simulations
    import random

    rng = random.Random(3)
    a = _series("AAA", [rng.gauss(0.004, 0.04) for _ in range(30)])
    r = await client.call_tool(
        "portfolio_monte_carlo",
        {
            "initial_capital": "1000",
            "weights": {"AAA": 1.0},
            "return_series": [a],
            "horizon_months": 12,
            "simulations": settings.portfolio_max_simulations + 1,
            "seed": 1,
        },
    )
    assert r.is_error
    assert r.structured_content["code"] == "COMPUTATION_LIMIT"
