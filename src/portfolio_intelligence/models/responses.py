"""Per-tool ``data`` payload models."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from portfolio_intelligence.models.common import Methodology, Money, StrictModel


class ProfileValidationData(StrictModel):
    missing_fields: list[str]
    inconsistencies: list[str]
    applicable_constraints: dict[str, float | None]
    disclaimers: list[str]
    methodology: Methodology


class PositionValueOut(StrictModel):
    instrument_id: str
    value_base: Money
    weight: float
    asset_class: str
    sector: str | None
    currency: str
    stale: bool
    unrealized_pnl: Money | None


class HoldingsData(StrictModel):
    base_currency: str
    total_value_base: Money
    cash_base: Money
    cash_weight: float
    positions: list[PositionValueOut]
    exposure_by_asset_class: dict[str, float]
    exposure_by_sector: dict[str, float]
    exposure_by_currency: dict[str, float]
    weight_sum_error: float
    stale_instruments: list[str]
    methodology: Methodology


class PositionSizeData(StrictModel):
    quantity: Money
    lots: int
    lot_size: Money
    notional_base: Money
    estimated_loss_at_stop: Money
    estimated_loss_including_costs: Money
    risk_budget_base: Money
    estimated_total_fees: Money
    position_weight: float | None
    binding_constraint: str | None
    zero_reason: str | None
    methodology: Methodology


class RiskData(StrictModel):
    observations: int
    frequency: str
    periods_per_year: int
    annualized_volatility: float | None
    annualized_return: float | None
    sharpe_ratio: float | None
    sharpe_reason: str | None
    sortino_ratio: float | None
    max_drawdown: float
    max_drawdown_peak_date: date | None
    max_drawdown_trough_date: date | None
    value_at_risk: float | None
    expected_shortfall: float | None
    confidence_level: float
    horizon: str
    tail_observations: int
    beta: float | None
    tracking_error: float | None
    benchmark_observations: int | None
    cash_weight: float
    methodology: Methodology


class CorrelationData(StrictModel):
    method: str
    instrument_ids: list[str]
    matrix: list[list[float | None]]
    reasons: list[list[str | None]]
    observations: list[list[int | None]]
    min_observations: int
    methodology: Methodology


class OptimizeData(StrictModel):
    weights: dict[str, float]
    cash_weight: float
    objective: str
    covariance_method: str
    in_sample_volatility: float
    in_sample_return: float
    in_sample_sharpe: float | None
    risk_contributions: dict[str, float]
    hhi: float
    effective_n: float
    solver_status: str
    solver_iterations: int
    shrinkage: float | None
    methodology: Methodology


class TradeOut(StrictModel):
    instrument_id: str
    side: Literal["buy", "sell"]
    quantity: Money
    price_base: Money
    value_base: Money
    estimated_fee: Money
    weight_before: float
    weight_after: float


class RebalanceData(StrictModel):
    trades: list[TradeOut]
    residual_cash_base: Money
    total_costs_base: Money
    portfolio_value_base: Money
    methodology: Methodology


class PathPointOut(StrictModel):
    month: int
    year: int
    nominal_value: Money
    real_value: Money
    cumulative_contributions: Money
    cumulative_returns: Money


class ScenarioSimOut(StrictModel):
    name: str
    annual_return: float
    final_value_nominal: Money
    final_value_real: Money
    total_contributions: Money
    total_return_nominal: Money
    path: list[PathPointOut]


class SimulateData(StrictModel):
    horizon_months: int
    monthly_contribution: Money
    scenarios: list[ScenarioSimOut]
    methodology: Methodology


class PositionImpactOut(StrictModel):
    instrument_id: str
    value_before: Money
    value_after: Money
    impact: Money
    applied_shocks: list[str]
    skipped: list[str]


class ScenarioImpactOut(StrictModel):
    name: str
    total_before: Money
    total_after: Money
    impact_base: Money
    impact_pct: float
    cash_impact: Money
    positions: list[PositionImpactOut]


class StressData(StrictModel):
    method: str
    scenarios: list[ScenarioImpactOut]
    methodology: Methodology


class MonteCarloData(StrictModel):
    simulations: int
    steps: int
    seed: int
    method: str
    horizon_months: int
    final_value_percentiles: dict[str, float]
    probability_below_initial: float
    yearly_checkpoint_percentiles: dict[str, dict[str, float]]
    max_drawdown_percentiles: dict[str, float]
    methodology: Methodology


class BacktestTradeOut(StrictModel):
    date: date
    instrument_id: str
    side: str
    quantity: float
    price: float
    value: float
    fee: float


class BacktestData(StrictModel):
    equity_curve: list[dict[str, Any]]
    equity_curve_total_points: int
    equity_curve_sampled: bool
    trades: list[BacktestTradeOut]
    trades_total: int
    trades_has_more: bool
    metrics: dict[str, Any]
    benchmark_equity: list[dict[str, Any]] | None
    methodology: Methodology


class SensitivityCell(StrictModel):
    discount_rate: float
    terminal_growth: float
    equity_value: float | None
    value_per_share: float | None
    reason: str | None


class IntrinsicValueData(StrictModel):
    currency: str
    enterprise_value: float
    equity_value: float
    value_per_share: float | None
    pv_forecasts: float
    pv_terminal: float
    terminal_value: float
    sensitivity: list[SensitivityCell]
    methodology: Methodology
