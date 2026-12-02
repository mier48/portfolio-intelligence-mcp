"""Domain input models per spec section 4.3."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field

from portfolio_intelligence.models.common import MoneyInput, StrictModel

Frequency = Literal["daily", "weekly", "monthly"]
ReturnType = Literal["simple", "log"]

FrequencyType = Annotated[Frequency, Field(description="Observation frequency of the series")]


class InvestorProfile(StrictModel):
    """Investor profile. Unknown fields must be left null; never default to aggressive."""

    base_currency: str | None = Field(default=None, min_length=3, max_length=3)
    investable_capital: MoneyInput | None = Field(default=None, ge=0)
    horizon_months: int | None = Field(default=None, ge=1)
    risk_tolerance: Literal["low", "medium", "high"] | None = None
    risk_capacity: Literal["low", "medium", "high"] | None = None
    max_acceptable_drawdown: float | None = Field(default=None, ge=0, le=1)
    liquidity_needs: MoneyInput | None = Field(default=None, ge=0)
    investment_objective: (
        Literal["capital_preservation", "income", "balanced", "growth", "aggressive_growth"] | None
    ) = None
    constraints: OptimizationConstraints | None = None
    existing_exposure_pct: float | None = Field(
        default=None, ge=0, description="Fraction of wealth already invested, if known"
    )


class Position(StrictModel):
    instrument_id: str = Field(min_length=1)
    quantity: MoneyInput = Field(gt=0)
    current_price: MoneyInput = Field(gt=0)
    price_currency: str = Field(min_length=3, max_length=3)
    fx_to_base: MoneyInput = Field(
        gt=0, description="Units of base currency per unit of price_currency"
    )
    as_of: datetime | None = None
    asset_class: str = Field(min_length=1)
    sector: str | None = None
    cost_basis: MoneyInput | None = Field(default=None, ge=0)
    duration: float | None = Field(
        default=None, ge=0, description="Modified duration; enables interest-rate shocks"
    )


class Portfolio(StrictModel):
    base_currency: str = Field(min_length=3, max_length=3)
    cash: MoneyInput = Field(ge=0)
    positions: list[Position] = Field(default_factory=list)
    as_of: datetime | None = None


class ReturnObservation(StrictModel):
    date: date
    value: float = Field(description="Periodic return in decimal units")


class ReturnSeries(StrictModel):
    instrument_id: str = Field(min_length=1)
    currency: str = Field(min_length=3, max_length=3)
    frequency: FrequencyType
    return_type: ReturnType = "simple"
    observations: list[ReturnObservation] = Field(min_length=2)
    source: str | None = None
    adjustment: str | None = None
    as_of: datetime | None = None


class AssetLimit(StrictModel):
    instrument_id: str
    min_weight: float = Field(default=0, ge=0, le=1)
    max_weight: float = Field(default=1, ge=0, le=1)


class GroupLimit(StrictModel):
    group: str = Field(description="asset_class value the limit applies to")
    min_weight: float = Field(default=0, ge=0, le=1)
    max_weight: float = Field(default=1, ge=0, le=1)


class OptimizationConstraints(StrictModel):
    min_weight: float = Field(default=0, ge=0, le=1)
    max_weight: float = Field(default=1, ge=0, le=1)
    asset_limits: list[AssetLimit] = Field(default_factory=list)
    group_limits: list[GroupLimit] = Field(default_factory=list)
    min_cash_weight: float = Field(default=0, ge=0, le=1)
    max_turnover: float | None = Field(
        default=None, ge=0, description="One-way turnover budget vs current_weights"
    )
    long_only: bool = True
    allow_leverage: bool = False


class FeeModel(StrictModel):
    fixed: MoneyInput = Field(default=Decimal("0"), ge=0, description="Per-trade fixed fee")
    pct: float = Field(default=0, ge=0, description="Proportional fee on traded notional")


class AssetShock(StrictModel):
    instrument_id: str
    shock: float = Field(description="Relative price shock, e.g. -0.2 for -20%")


class GroupShock(StrictModel):
    asset_class: str
    shock: float


class CurrencyShock(StrictModel):
    currency: str = Field(min_length=3, max_length=3)
    shock: float = Field(description="Relative shock applied to fx_to_base")


class Scenario(StrictModel):
    """Explicit instantaneous shock scenario on current values."""

    name: str = Field(min_length=1)
    asset_shocks: list[AssetShock] = Field(default_factory=list)
    group_shocks: list[GroupShock] = Field(default_factory=list)
    currency_shocks: list[CurrencyShock] = Field(default_factory=list)
    rate_shock: float | None = Field(
        default=None,
        description="Parallel interest-rate move in decimal (e.g. 0.01 = +1pp); "
        "applies only to positions carrying a duration",
    )
    cash_shock: float = Field(default=0, description="Relative shock applied to cash")


class InvestmentScenario(StrictModel):
    name: str = Field(min_length=1)
    annual_return: float = Field(description="Effective annual return in decimal units")


class CashFlowForecast(StrictModel):
    period: int = Field(ge=1, description="Forecast year index starting at 1")
    fcff: MoneyInput = Field(description="Free cash flow to the firm")


class PriceBar(StrictModel):
    date: date
    open: MoneyInput | None = Field(default=None, gt=0)
    close: MoneyInput = Field(gt=0)
    dividend: MoneyInput | None = Field(default=None, ge=0, description="Per-share cash dividend")
    split_ratio: MoneyInput | None = Field(
        default=None, gt=0, description="Share split factor effective on this date"
    )


class PriceSeries(StrictModel):
    instrument_id: str = Field(min_length=1)
    currency: str = Field(min_length=3, max_length=3)
    bars: list[PriceBar] = Field(min_length=2)
    asset_class: str | None = None
    adjustment: Literal["raw", "split_adjusted", "total_return"] = "raw"


class BuyAndHoldStrategy(StrictModel):
    strategy_type: Literal["buy_and_hold"]
    target_weights: dict[str, float] | None = Field(
        default=None, description="Initial weights; defaults to equal weight"
    )


class PeriodicRebalanceStrategy(StrictModel):
    strategy_type: Literal["periodic_rebalance"]
    frequency: Literal["monthly", "quarterly", "annually"]
    target_weights: dict[str, float]


class SmaCrossoverStrategy(StrictModel):
    strategy_type: Literal["sma_crossover"]
    instrument_id: str = Field(description="Single asset traded by the crossover")
    fast_window: int = Field(ge=2)
    slow_window: int = Field(ge=3)


Strategy = Annotated[
    BuyAndHoldStrategy | PeriodicRebalanceStrategy | SmaCrossoverStrategy,
    Field(discriminator="strategy_type"),
]

InvestorProfile.model_rebuild()
