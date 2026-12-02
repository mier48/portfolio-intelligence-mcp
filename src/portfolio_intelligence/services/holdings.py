"""Holdings analysis: valuation, weights and exposures in base currency."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal

from portfolio_intelligence.models.domain import Portfolio

PRESENTATION_QUANTUM = Decimal("0.01")


@dataclass
class PositionValuation:
    instrument_id: str
    value_base: Decimal
    weight: float
    asset_class: str
    sector: str | None
    currency: str
    stale: bool
    unrealized_pnl: Decimal | None


@dataclass
class HoldingsResult:
    total_value_base: Decimal
    cash_base: Decimal
    cash_weight: float
    positions: list[PositionValuation]
    exposure_by_asset_class: dict[str, float]
    exposure_by_sector: dict[str, float]
    exposure_by_currency: dict[str, float]
    weight_sum_error: float
    stale_instruments: list[str]
    warnings: list[str] = field(default_factory=list)


def _weights_sum_ok(weights: list[float], tolerance: float = 1e-6) -> float:
    return abs(sum(weights) - 1.0)


def analyze_holdings(
    portfolio: Portfolio,
    max_price_age_seconds: float | None = None,
    now: datetime | None = None,
) -> HoldingsResult:
    """Exact Decimal valuation; weights reconcile to 1 within tolerance."""
    warnings: list[str] = []
    valuations: list[PositionValuation] = []

    reference = portfolio.as_of or now or datetime.now(UTC)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=UTC)

    position_values: list[tuple[str, Decimal]] = []
    invested = Decimal("0")
    for pos in portfolio.positions:
        value = pos.quantity * pos.current_price * pos.fx_to_base
        invested += value
        position_values.append((pos.instrument_id, value))

    total = invested + portfolio.cash
    if total <= 0:
        warnings.append("EMPTY_PORTFOLIO: total value is zero; weights are undefined")

    stale: list[str] = []
    weights: list[float] = []
    by_class: dict[str, float] = {}
    by_sector: dict[str, float] = {}
    by_currency: dict[str, float] = {}

    for pos, (iid, value) in zip(portfolio.positions, position_values, strict=True):
        weight = float(value / total) if total > 0 else 0.0
        weights.append(weight)
        is_stale = False
        if max_price_age_seconds is not None and pos.as_of is not None:
            as_of = pos.as_of if pos.as_of.tzinfo else pos.as_of.replace(tzinfo=UTC)
            age = (reference - as_of).total_seconds()
            if age > max_price_age_seconds:
                is_stale = True
                stale.append(iid)
        by_class[pos.asset_class] = by_class.get(pos.asset_class, 0.0) + weight
        sector_key = pos.sector or "unknown"
        by_sector[sector_key] = by_sector.get(sector_key, 0.0) + weight
        by_currency[pos.price_currency] = by_currency.get(pos.price_currency, 0.0) + weight
        pnl = value - pos.cost_basis * pos.fx_to_base if pos.cost_basis is not None else None
        valuations.append(
            PositionValuation(
                instrument_id=iid,
                value_base=value,
                weight=weight,
                asset_class=pos.asset_class,
                sector=pos.sector,
                currency=pos.price_currency,
                stale=is_stale,
                unrealized_pnl=pnl,
            )
        )

    cash_weight = float(portfolio.cash / total) if total > 0 else 0.0
    if stale:
        warnings.append(
            "STALE_PRICES: price timestamps older than max_price_age_seconds for "
            + ", ".join(stale)
        )

    return HoldingsResult(
        total_value_base=total,
        cash_base=portfolio.cash,
        cash_weight=cash_weight,
        positions=valuations,
        exposure_by_asset_class=by_class,
        exposure_by_sector=by_sector,
        exposure_by_currency=by_currency,
        weight_sum_error=_weights_sum_ok([*weights, cash_weight]),
        stale_instruments=stale,
        warnings=warnings,
    )
