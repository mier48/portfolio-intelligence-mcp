"""Rebalancing engine: theoretical trades toward target weights.

Sells execute before buys; buys are funded by proceeds plus cash and are
rounded down to lot multiples without overspending. Taxes are never modelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.models.domain import FeeModel, Portfolio


@dataclass
class Trade:
    instrument_id: str
    side: str  # "buy" | "sell"
    quantity: Decimal
    price_base: Decimal
    value_base: Decimal
    estimated_fee: Decimal
    weight_before: float
    weight_after: float


@dataclass
class RebalanceResult:
    trades: list[Trade]
    residual_cash_base: Decimal
    total_costs_base: Decimal
    target_value_base: Decimal
    warnings: list[str] = field(default_factory=list)


def calculate_rebalancing(
    portfolio: Portfolio,
    target_weights: dict[str, float],
    fee_model: FeeModel | None = None,
    min_trade_value: Decimal = Decimal("0"),
    lot_sizes: dict[str, Decimal] | None = None,
) -> RebalanceResult:
    ids = [p.instrument_id for p in portfolio.positions]
    unknown = [k for k in target_weights if k not in ids]
    if unknown:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            f"target_weights reference instruments not in the portfolio: {unknown}",
        )
    for iid, w in target_weights.items():
        if not 0 <= w <= 1:
            raise AppError(ErrorCode.INVALID_INPUT, f"Invalid target weight {w} for {iid}")
    if sum(target_weights.values()) > 1.0 + 1e-6:
        raise AppError(
            ErrorCode.INVALID_INPUT, "Target weights sum above 1 (leverage not supported)"
        )

    fee = fee_model or FeeModel()
    values = {
        p.instrument_id: p.quantity * p.current_price * p.fx_to_base for p in portfolio.positions
    }
    total = sum(values.values(), Decimal("0")) + portfolio.cash
    if total <= 0:
        raise AppError(ErrorCode.INVALID_INPUT, "Portfolio total value is zero")

    prices = {p.instrument_id: p.current_price * p.fx_to_base for p in portfolio.positions}
    target_value = {iid: Decimal(str(w)) * total for iid, w in target_weights.items()}

    def trade_fee(value: Decimal) -> Decimal:
        return fee.fixed + Decimal(str(fee.pct)) * value

    trades: list[Trade] = []
    cash = portfolio.cash
    costs = Decimal("0")

    # Sells first (largest overweight first for determinism).
    sells = []
    for p in portfolio.positions:
        iid = p.instrument_id
        current = values[iid]
        target = target_value.get(iid, Decimal("0"))
        diff = current - target
        if diff <= 0:
            continue
        lot = (lot_sizes or {}).get(iid, Decimal("1"))
        # sell whole lots not exceeding the overweight
        lots = int((diff / prices[iid] / lot).to_integral_value(rounding=ROUND_FLOOR))
        qty = lot * lots
        value = qty * prices[iid]
        if value < min_trade_value and qty > 0:
            # try selling exact diff if below min; else skip
            qty = Decimal("0")
            value = Decimal("0")
        if qty > 0:
            sells.append((iid, qty, value))
    for iid, qty, value in sells:
        f = trade_fee(value)
        cash += value - f
        costs += f
        before = float(values[iid] / total)
        after = float((values[iid] - value) / total)
        trades.append(Trade(iid, "sell", qty, prices[iid], value, f, before, after))
        values[iid] -= value

    # Buys in descending underweight order.
    buys = []
    for p in portfolio.positions:
        iid = p.instrument_id
        diff = target_value.get(iid, Decimal("0")) - values[iid]
        if diff <= 0:
            continue
        buys.append((iid, diff))
    buys.sort(key=lambda b: b[1], reverse=True)

    for iid, diff in buys:
        lot = (lot_sizes or {}).get(iid, Decimal("1"))
        price = prices[iid]
        # affordable lots after proportional+fixed fees
        max_affordable = (cash - fee.fixed) / (price * lot * (1 + Decimal(str(fee.pct))))
        want_lots = int((diff / price / lot).to_integral_value(rounding=ROUND_FLOOR))
        lots = min(want_lots, int(max_affordable.to_integral_value(rounding=ROUND_FLOOR)))
        qty = lot * max(lots, 0)
        value = qty * price
        if qty > 0 and value < min_trade_value:
            qty = Decimal("0")
            value = Decimal("0")
        if qty == 0:
            continue
        f = trade_fee(value)
        cash -= value + f
        costs += f
        before = float(values[iid] / total)
        values[iid] += value
        after = float(values[iid] / total)
        trades.append(Trade(iid, "buy", qty, price, value, f, before, after))

    return RebalanceResult(
        trades=trades,
        residual_cash_base=cash,
        total_costs_base=costs,
        target_value_base=total,
        warnings=[
            "TAXES_NOT_INCLUDED: fiscal impact is not modelled",
            "THEORETICAL_ONLY: trades assume execution at the supplied prices",
        ],
    )
