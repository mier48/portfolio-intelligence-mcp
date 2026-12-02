from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import pytest

from portfolio_intelligence.models.domain import (
    BuyAndHoldStrategy,
    FeeModel,
    PeriodicRebalanceStrategy,
    PriceBar,
    PriceSeries,
    SmaCrossoverStrategy,
)
from portfolio_intelligence.services.backtesting import run_backtest


def _series(
    iid: str,
    closes: list[float],
    *,
    start: date = date(2024, 1, 1),
    opens: list[float] | None = None,
    extra: dict[int, dict[str, Any]] | None = None,
) -> PriceSeries:
    bars = []
    for i, c in enumerate(closes):
        kw = dict(extra.get(i, {})) if extra else {}
        bars.append(
            PriceBar(
                date=start + timedelta(days=i),
                close=Decimal(str(c)),
                open=Decimal(str(opens[i])) if opens else None,
                **kw,
            )
        )
    return PriceSeries(instrument_id=iid, currency="EUR", bars=bars)


def test_buy_and_hold_basic() -> None:
    s = _series("A", [100.0, 110, 121])
    res = run_backtest(BuyAndHoldStrategy(strategy_type="buy_and_hold"), [s], 1000.0)
    # buy at t+1 close (110) with ~all equity -> 9.0909 units; final equity = 9.0909*121=1100
    assert res.metrics["final_equity"] == pytest.approx(1100.0, rel=1e-3)
    assert res.trades_total == 1
    assert res.trades[0].date == date(2024, 1, 2)


def test_look_ahead_absence() -> None:
    # SMA crossover look-ahead: alter future prices, trades before change equal
    up = [100.0, 101, 102, 103, 104, 105, 106, 107, 108, 109, 90, 90, 90, 90, 90, 90, 90]
    altered = up[:8] + [1e6] * 9
    cross = SmaCrossoverStrategy(
        strategy_type="sma_crossover", instrument_id="A", fast_window=2, slow_window=3
    )
    ra = run_backtest(cross, [_series("A", up)], 1000.0)
    rb = run_backtest(cross, [_series("A", altered)], 1000.0)
    trades_a = [(t.date, t.side, t.quantity) for t in ra.trades if t.date <= date(2024, 1, 9)]
    trades_b = [(t.date, t.side, t.quantity) for t in rb.trades if t.date <= date(2024, 1, 9)]
    assert trades_a == trades_b


def test_dividend_and_split() -> None:
    s = _series(
        "A",
        [100.0, 100, 50, 50],
        extra={1: {"dividend": Decimal("2")}, 2: {"split_ratio": Decimal("2")}},
    )
    res = run_backtest(BuyAndHoldStrategy(strategy_type="buy_and_hold"), [s], 1000.0)
    # buy at t=1 close=100: ~9.9 units after fixed fee 0; dividend 2*9.9≈19.8 cash;
    # split doubles qty to ~19.8; final equity = 19.8*50 + ~39.8 cash
    # exact: 10 units bought for 1000, dividend 2*10=20, split -> 20 units;
    # final = 20*50 + 20 cash = 1020
    assert res.metrics["final_equity"] == pytest.approx(1020.0, rel=1e-6)


def test_fees_reduce_equity() -> None:
    s = _series("A", [100.0] * 5)
    free = run_backtest(BuyAndHoldStrategy(strategy_type="buy_and_hold"), [s], 1000.0)
    fee = run_backtest(
        BuyAndHoldStrategy(strategy_type="buy_and_hold"),
        [s],
        1000.0,
        fee_model=FeeModel(fixed=Decimal("10"), pct=0.01),
    )
    assert fee.metrics["final_equity"] < free.metrics["final_equity"]
    assert fee.metrics["total_costs"] == pytest.approx(10 + 0.01 * fee.trades[0].value)


def test_periodic_rebalance_trades() -> None:
    a = _series("A", [100.0, 100] + [200.0] * 68, start=date(2024, 1, 1))
    b = _series("B", [100.0] * 70, start=date(2024, 1, 1))
    strat = PeriodicRebalanceStrategy(
        strategy_type="periodic_rebalance", frequency="monthly", target_weights={"A": 0.5, "B": 0.5}
    )
    res = run_backtest(strat, [a, b], 1000.0)
    assert res.trades_total >= 2  # initial buys + rebalance sells/buys


def test_evaluation_split_and_benchmark() -> None:
    s = _series("A", [100.0, 101, 102, 103, 104, 105])
    bench = _series("B", [50.0] * 6)
    res = run_backtest(
        BuyAndHoldStrategy(strategy_type="buy_and_hold"),
        [s],
        1000.0,
        benchmark=bench,
        evaluation_start=date(2024, 1, 4),
    )
    assert "out_of_sample" in res.metrics
    assert res.benchmark_equity is not None
    assert res.benchmark_equity[-1]["equity"] == pytest.approx(1000.0)
