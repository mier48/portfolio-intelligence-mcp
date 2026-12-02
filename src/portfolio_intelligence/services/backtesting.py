"""Declarative backtesting engine.

Strategies: buy_and_hold, periodic_rebalance, sma_crossover (long/flat on a
single asset). Signals use data up to and including day ``t``'s close only;
execution happens at ``t+1`` (``next_open`` requires the open field, else
``next_close``). Dividends are credited to cash on the ex-date; a
``split_ratio`` on a raw series multiplies the held quantity on that date.
All series must share one currency, treated as the base currency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.models.domain import (
    BuyAndHoldStrategy,
    FeeModel,
    PeriodicRebalanceStrategy,
    PriceSeries,
    SmaCrossoverStrategy,
    Strategy,
)

MAX_TRADES_DEFAULT = 500
MAX_EQUITY_POINTS_DEFAULT = 366


@dataclass
class BacktestTrade:
    date: date
    instrument_id: str
    side: str
    quantity: float
    price: float
    value: float
    fee: float


@dataclass
class BacktestResult:
    equity_curve: list[dict[str, Any]]
    equity_curve_total_points: int
    equity_curve_sampled: bool
    trades: list[BacktestTrade]
    trades_total: int
    trades_has_more: bool
    metrics: dict[str, Any]
    benchmark_equity: list[dict[str, Any]] | None
    warnings: list[str] = field(default_factory=list)


def _build_calendar(
    series_list: list[PriceSeries],
) -> tuple[list[date], dict[str, dict[date, Any]]]:
    currencies = {s.currency for s in series_list}
    if len(currencies) != 1:
        raise AppError(ErrorCode.INVALID_INPUT, "All price series must share one currency")
    bars: dict[str, dict[date, Any]] = {}
    for s in series_list:
        seen: dict[date, Any] = {}
        for bar in s.bars:
            if bar.date in seen:
                raise AppError(
                    ErrorCode.INVALID_INPUT,
                    f"Duplicate bar date {bar.date} for {s.instrument_id}",
                )
            seen[bar.date] = bar
        bars[s.instrument_id] = seen
    calendar = sorted(set().union(*(set(b) for b in bars.values())))
    return calendar, bars


def _period_key(d: date, frequency: str) -> tuple[int, int]:
    if frequency == "monthly":
        return (d.year, d.month)
    if frequency == "quarterly":
        return (d.year, (d.month - 1) // 3)
    return (d.year, 0)


def run_backtest(
    strategy: Strategy,
    prices: list[PriceSeries],
    initial_capital: float,
    fee_model: FeeModel | None = None,
    slippage_bps: float = 0.0,
    execution_model: str = "next_close",
    benchmark: PriceSeries | None = None,
    evaluation_start: date | None = None,
    risk_free_rate: float | None = None,
    max_trades: int = MAX_TRADES_DEFAULT,
    max_equity_points: int = MAX_EQUITY_POINTS_DEFAULT,
) -> BacktestResult:
    warnings = [
        "SURVIVORSHIP_BIAS_POSSIBLE: only supplied instruments are simulated",
        "NO_POINT_IN_TIME_GUARANTEE: inputs are assumed free of revisions",
        "LIQUIDITY_NOT_MODELLED: fills assume full execution at the modelled price",
    ]
    fee = fee_model or FeeModel()
    fee_fixed = float(fee.fixed)
    fee_pct = float(fee.pct)
    slip = slippage_bps / 1e4

    calendar, bars_map = _build_calendar(prices)
    ids = [s.instrument_id for s in prices]
    # Precompute last-close lookup per asset
    last_close: dict[str, dict[date, float]] = {i: {} for i in ids}
    for iid, bars in bars_map.items():
        for d in sorted(bars):
            last_close[iid][d] = float(bars[d].close)

    def close(iid: str, d: date) -> float | None:
        b = bars_map[iid]
        if d in b:
            return float(b[d].close)
        earlier = [k for k in last_close[iid] if k <= d]
        return last_close[iid][max(earlier)] if earlier else None

    def exec_price(iid: str, d: date, side: str) -> float | None:
        b = bars_map[iid].get(d)
        if execution_model == "next_open":
            # fall back to close when the bar or its open is missing
            px = close(iid, d) if b is None or b.open is None else float(b.open)
        else:
            px = close(iid, d)
        if px is None:
            return None
        return px * (1 + slip) if side == "buy" else px * (1 - slip)

    cash = float(initial_capital)
    qty: dict[str, float] = dict.fromkeys(ids, 0.0)
    trades: list[BacktestTrade] = []
    equity_curve: list[dict[str, Any]] = []
    total_costs = 0.0
    bought_value = 0.0
    prev_period_key: tuple[int, int] | None = None
    pending: list[tuple[str, str, float]] = []  # (iid, side, value_target_delta)

    weights = _initial_weights(strategy, ids)
    invested_once = False

    for d in calendar:
        # 1. Execute pending orders at today's execution price.
        for iid, side, amount in pending:
            px = exec_price(iid, d, side)
            if px is None or px <= 0:
                continue
            if side == "buy":
                spend = min(amount, cash)
                if spend <= fee_fixed:
                    continue
                units = (spend - fee_fixed) / (px * (1 + fee_pct))
                if units <= 0:
                    continue
                cost = units * px
                f = fee_fixed + fee_pct * cost
                cash -= cost + f
                qty[iid] += units
                total_costs += f
                bought_value += cost
                trades.append(BacktestTrade(d, iid, "buy", units, px, cost, f))
            else:
                units = min(qty[iid], amount / px)
                if units <= 0:
                    continue
                proceeds = units * px
                f = fee_fixed + fee_pct * proceeds
                cash += proceeds - f
                qty[iid] -= units
                total_costs += f
                trades.append(BacktestTrade(d, iid, "sell", units, px, proceeds, f))
        pending = []

        # 2. Corporate actions on today's bars (raw series only).
        for s in prices:
            iid = s.instrument_id
            bar = bars_map[iid].get(d)
            if bar is None:
                continue
            if s.adjustment == "raw" and bar.split_ratio is not None:
                qty[iid] *= float(bar.split_ratio)
            if bar.dividend is not None and qty[iid] > 0:
                cash += qty[iid] * float(bar.dividend)

        # 3. Valuation at close.
        values: dict[str, float] = {}
        for iid in ids:
            c = close(iid, d)
            values[iid] = qty[iid] * c if c is not None else 0.0
        equity = cash + sum(values.values())
        equity_curve.append({"date": d.isoformat(), "equity": equity})

        # 4. Signal on data up to today's close; schedule trades for t+1.
        if isinstance(strategy, BuyAndHoldStrategy):
            if not invested_once:
                for iid in ids:
                    c = close(iid, d)
                    if c:
                        pending.append((iid, "buy", equity * weights.get(iid, 0.0)))
                invested_once = True
        elif isinstance(strategy, PeriodicRebalanceStrategy):
            key = _period_key(d, strategy.frequency)
            if prev_period_key is not None and key != prev_period_key:
                for iid in ids:
                    c = close(iid, d)
                    if c is None:
                        continue
                    target_val = equity * strategy.target_weights.get(iid, 0.0)
                    diff = target_val - qty[iid] * c
                    if abs(diff) > 0:
                        pending.append((iid, "buy" if diff > 0 else "sell", abs(diff)))
            if not invested_once:
                for iid in ids:
                    if close(iid, d):
                        pending.append((iid, "buy", equity * strategy.target_weights.get(iid, 0.0)))
                invested_once = True
            prev_period_key = key
        else:
            assert isinstance(strategy, SmaCrossoverStrategy)
            iid = strategy.instrument_id
            if iid not in bars_map:
                raise AppError(
                    ErrorCode.INVALID_INPUT,
                    f"sma_crossover instrument {iid} not present in prices",
                )
            hist = [v for k, v in last_close[iid].items() if k <= d]
            if len(hist) >= strategy.slow_window:
                fast = float(np.mean(hist[-strategy.fast_window :]))
                slow = float(np.mean(hist[-strategy.slow_window :]))
                c = close(iid, d)
                if c is not None:
                    if fast >= slow and qty[iid] == 0:
                        pending.append((iid, "buy", equity))
                    elif fast < slow and qty[iid] > 0:
                        pending.append((iid, "sell", qty[iid] * c))

    metrics = _metrics(
        equity_curve, initial_capital, total_costs, bought_value, risk_free_rate, evaluation_start
    )

    sampled = len(equity_curve) > max_equity_points
    if sampled:
        step = len(equity_curve) / max_equity_points
        idx = sorted({int(i * step) for i in range(max_equity_points)} | {len(equity_curve) - 1})
        equity_curve = [equity_curve[i] for i in idx]
        warnings.append(
            f"EQUITY_SAMPLED: curve downsampled to {len(equity_curve)} of max_equity_points points"
        )

    benchmark_equity = None
    if benchmark is not None:
        bbars = {b.date: float(b.close) for b in benchmark.bars}
        first = min(bbars)
        benchmark_equity = [
            {"date": d.isoformat(), "equity": initial_capital * bbars[d] / bbars[first]}
            for d in sorted(bbars)
        ]

    return BacktestResult(
        equity_curve=equity_curve,
        equity_curve_total_points=len(calendar),
        equity_curve_sampled=sampled,
        trades=trades[:max_trades],
        trades_total=len(trades),
        trades_has_more=len(trades) > max_trades,
        metrics=metrics,
        benchmark_equity=benchmark_equity,
        warnings=warnings,
    )


def _initial_weights(strategy: Strategy, ids: list[str]) -> dict[str, float]:
    if isinstance(strategy, BuyAndHoldStrategy):
        if strategy.target_weights:
            return strategy.target_weights
        return {i: 1.0 / len(ids) for i in ids}
    if isinstance(strategy, PeriodicRebalanceStrategy):
        return strategy.target_weights
    assert isinstance(strategy, SmaCrossoverStrategy)
    return {strategy.instrument_id: 1.0}


def _metrics(
    equity_curve: list[dict[str, Any]],
    initial_capital: float,
    total_costs: float,
    bought_value: float,
    risk_free_rate: float | None,
    evaluation_start: date | None,
) -> dict[str, Any]:
    eq = np.array([p["equity"] for p in equity_curve], dtype=np.float64)
    dates = [p["date"] for p in equity_curve]

    def window_metrics(mask: np.ndarray) -> dict[str, Any]:
        e = eq[mask]
        if e.size < 2:
            return {"observations": int(e.size)}
        rets = e[1:] / e[:-1] - 1.0
        days = (date.fromisoformat(dates[-1]) - date.fromisoformat(dates[0])).days
        years = max(days / 365.25, 1e-9)
        cagr = float((e[-1] / e[0]) ** (1 / years) - 1) if e[0] > 0 else None
        vol = float(np.std(rets, ddof=1) * np.sqrt(252)) if rets.size > 1 else None
        sharpe = None
        if risk_free_rate is not None and vol and vol > 0:
            rf_daily = (1 + risk_free_rate) ** (1 / 252) - 1
            std = float(np.std(rets, ddof=1))
            sharpe = float((np.mean(rets) - rf_daily) / std * np.sqrt(252)) if std > 0 else None
        wealth = e / e[0]
        mdd = float(1 - np.min(wealth / np.maximum.accumulate(wealth)))
        return {
            "observations": int(e.size),
            "cagr": cagr,
            "annualized_volatility": vol,
            "sharpe": sharpe,
            "max_drawdown": mdd,
        }

    full = window_metrics(np.ones(len(eq), dtype=bool))
    result: dict[str, Any] = {
        "full_period": full,
        "total_costs": total_costs,
        "turnover": float((total_costs and (2 * bought_value / max(initial_capital, 1e-9))) or 0.0),
        "final_equity": float(eq[-1]) if eq.size else initial_capital,
    }
    if evaluation_start is not None:
        mask = np.array([d >= evaluation_start.isoformat() for d in dates])
        result["in_sample"] = window_metrics(~mask)
        result["out_of_sample"] = window_metrics(mask)
    return result
