"""MCP tool registration. All tools are read-only, idempotent and closed-world
(no outbound access): the engine receives all inputs explicitly."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from portfolio_intelligence.infrastructure.rate_limit import RateLimiter
from portfolio_intelligence.infrastructure.tool_wrapper import execute_tool
from portfolio_intelligence.models.common import MoneyInput, ToolResponse
from portfolio_intelligence.models.domain import (
    CashFlowForecast,
    FeeModel,
    InvestmentScenario,
    InvestorProfile,
    OptimizationConstraints,
    Portfolio,
    PriceSeries,
    ReturnSeries,
    Scenario,
    Strategy,
)
from portfolio_intelligence.models.responses import (
    BacktestData,
    CorrelationData,
    HoldingsData,
    IntrinsicValueData,
    MonteCarloData,
    OptimizeData,
    PositionSizeData,
    ProfileValidationData,
    RebalanceData,
    RiskData,
    SimulateData,
    StressData,
)
from portfolio_intelligence.services.portfolio_service import PortfolioService

ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def register_tools(
    server: MCPServer[None], service: PortfolioService, limiter: RateLimiter
) -> None:
    """Register all 12 portfolio_* tools on the server."""

    @server.tool(
        name="portfolio_validate_profile",
        description=(
            "Consistency check of an InvestorProfile: reports missing fields, "
            "incoherences (e.g. liquidity needs above capital, short horizon for a "
            "growth objective, high tolerance with low capacity — capacity governs) "
            "and applicable constraints (e.g. a suggested max drawdown cap). "
            "Not a MiFID suitability assessment."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_validate_profile(
        profile: InvestorProfile,
    ) -> ToolResponse[ProfileValidationData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_validate_profile",
            limiter,
            lambda request_id: service.validate_profile(profile),
        )

    @server.tool(
        name="portfolio_analyze_holdings",
        description=(
            "Value a portfolio in base currency: value per position = "
            "quantity*price*fx_to_base (exact Decimal), weights (reconcile to 1 "
            "with cash), exposures by asset_class/sector/currency, liquidity = "
            "cash weight. max_price_age_seconds flags stale price timestamps "
            "relative to portfolio.as_of (or now)."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_analyze_holdings(
        portfolio: Portfolio,
        max_price_age_seconds: Annotated[
            float | None, Field(ge=0, description="Max acceptable price age in seconds")
        ] = None,
    ) -> ToolResponse[HoldingsData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_analyze_holdings",
            limiter,
            lambda request_id: service.analyze_holdings(portfolio, max_price_age_seconds),
        )

    @server.tool(
        name="portfolio_calculate_position_size",
        description=(
            "Long-only position sizing. Risk per unit in base currency = "
            "(entry_price - stop_price) * fx_to_base plus optional per-unit "
            "slippage; optional fees {fixed, pct} count against the risk budget "
            "(round trip) and against cash. Returns the maximum whole lots "
            "satisfying the risk budget, capital and max_position_weight; zero "
            "with reason when less than one lot fits. A stop is not a "
            "guaranteed exit price."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_calculate_position_size(
        capital: Annotated[MoneyInput, Field(gt=0, description="Capital in base currency")],
        risk_budget_pct: Annotated[
            float, Field(gt=0, le=1, description="Fraction of capital at risk")
        ],
        entry_price: Annotated[MoneyInput, Field(gt=0)],
        stop_price: Annotated[MoneyInput, Field(ge=0)],
        fx_to_base: Annotated[
            MoneyInput, Field(gt=0, description="Base currency units per asset currency unit")
        ],
        fees: FeeModel | None = None,
        lot_size: Annotated[MoneyInput, Field(gt=0)] = Decimal("1"),
        max_position_weight: Annotated[float | None, Field(gt=0, le=1)] = None,
        slippage_per_unit: Annotated[
            MoneyInput | None, Field(ge=0, description="Per-unit slippage in asset currency")
        ] = None,
    ) -> ToolResponse[PositionSizeData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_calculate_position_size",
            limiter,
            lambda request_id: service.calculate_position_size(
                capital=capital,
                risk_budget_pct=risk_budget_pct,
                entry_price=entry_price,
                stop_price=stop_price,
                fx_to_base=fx_to_base,
                fees=fees,
                lot_size=lot_size,
                max_position_weight=max_position_weight,
                slippage_per_unit=slippage_per_unit,
            ),
        )

    @server.tool(
        name="portfolio_calculate_risk",
        description=(
            "Historical risk metrics on aligned return series: annualized "
            "volatility (sample std x sqrt(periods/year)), geometric annualized "
            "return, Sharpe (null with reason when risk_free_rate missing), "
            "Sortino, max drawdown with peak/trough dates, historical VaR and "
            "expected shortfall on one-period losses (linear-interpolated "
            "quantile; default confidence 0.95, allowed 0.9-0.995). Optional "
            "benchmark adds beta and tracking error on the common sample. "
            "Portfolio assumes weights rebalanced each period (documented vs "
            "buy-and-hold). Weights must sum to 1 within 1e-6; cash enters via "
            "cash_weight with zero return."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_calculate_risk(
        weights: dict[str, float],
        return_series: list[ReturnSeries],
        confidence_level: Annotated[float, Field(ge=0.9, le=0.995)] = 0.95,
        risk_free_rate: Annotated[
            float | None, Field(description="Annual effective risk-free rate")
        ] = None,
        benchmark_series: ReturnSeries | None = None,
        cash_weight: Annotated[float, Field(ge=0, le=1)] = 0.0,
    ) -> ToolResponse[RiskData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_calculate_risk",
            limiter,
            lambda request_id: service.calculate_risk(
                weights,
                return_series,
                confidence_level,
                risk_free_rate,
                benchmark_series,
                cash_weight,
            ),
        )

    @server.tool(
        name="portfolio_calculate_correlation",
        description=(
            "Pearson or Spearman correlation matrix on pairwise common samples "
            "(no forward fill); reports n per pair, null + reason for constant "
            "series or pairs below min_observations (default 30)."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_calculate_correlation(
        return_series: list[ReturnSeries],
        method: Literal["pearson", "spearman"] = "pearson",
        min_observations: Annotated[int, Field(ge=2)] = 30,
    ) -> ToolResponse[CorrelationData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_calculate_correlation",
            limiter,
            lambda request_id: service.calculate_correlation(
                return_series, method, min_observations
            ),
        )

    @server.tool(
        name="portfolio_optimize_allocation",
        description=(
            "Optimize portfolio weights (SLSQP) over an aligned return matrix. "
            "Objectives: minimum_variance, maximum_sharpe (requires an explicit "
            "expected_returns map — historical means are never used as an "
            "estimate), risk_parity, equal_weight. Covariance: sample or "
            "ledoit_wolf shrinkage; the matrix must be PSD within tolerance. "
            "Constraints: long-only, no leverage, sum including cash = 1, "
            "min/max weights, per-asset and asset_class group limits, "
            "min_cash_weight, max_turnover vs current_weights. Feasibility is "
            "pre-checked with a linear program; a failed solve is never "
            "replaced by arbitrary weights (INFEASIBLE_CONSTRAINTS / "
            "COMPUTATION_LIMIT). Metrics are in-sample only."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_optimize_allocation(
        return_series: list[ReturnSeries],
        constraints: OptimizationConstraints,
        objective: Literal["minimum_variance", "maximum_sharpe", "risk_parity", "equal_weight"],
        expected_returns: dict[str, float] | None = None,
        risk_free_rate: float | None = None,
        current_weights: dict[str, float] | None = None,
        covariance_method: Literal["sample", "ledoit_wolf"] = "ledoit_wolf",
        asset_class_map: dict[str, str] | None = None,
    ) -> ToolResponse[OptimizeData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_optimize_allocation",
            limiter,
            lambda request_id: service.optimize_allocation(
                return_series,
                constraints,
                objective,
                expected_returns,
                risk_free_rate,
                current_weights,
                covariance_method,
                asset_class_map,
            ),
        )

    @server.tool(
        name="portfolio_calculate_rebalancing",
        description=(
            "Theoretical trades to reach target weights: sells execute first "
            "and fund buys; buys round down to lot_sizes without overspending "
            "cash; optional fee_model {fixed, pct} and min_trade_value. "
            "Returns per-asset trades, residual cash and estimated costs. "
            "Taxes are never modelled (TAXES_NOT_INCLUDED)."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_calculate_rebalancing(
        portfolio: Portfolio,
        target_weights: dict[str, Annotated[float, Field(ge=0, le=1)]],
        fee_model: FeeModel | None = None,
        min_trade_value: MoneyInput = Decimal("0"),
        lot_sizes: dict[str, MoneyInput] | None = None,
    ) -> ToolResponse[RebalanceData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_calculate_rebalancing",
            limiter,
            lambda request_id: service.calculate_rebalancing(
                portfolio, target_weights, fee_model, min_trade_value, lot_sizes
            ),
        )

    @server.tool(
        name="portfolio_simulate_investment",
        description=(
            "Deterministic scenarios [{name, annual_return}] with month-end "
            "contributions: monthly rate (1+r)^(1/12)-1, fees (annual pct "
            "converted the same way), optional inflation for real values, "
            "breakdown of contributions vs returns and a yearly path "
            "(include_monthly for monthly rows, capped)."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_simulate_investment(
        initial_capital: Annotated[MoneyInput, Field(ge=0)],
        monthly_contribution: Annotated[MoneyInput, Field(ge=0)],
        horizon_months: Annotated[int, Field(ge=1, le=1200)],
        scenarios: list[InvestmentScenario],
        fee_annual_pct: Annotated[float, Field(ge=0, le=1)] = 0.0,
        inflation_rate: Annotated[float | None, Field(ge=-1)] = None,
        include_monthly: bool = False,
    ) -> ToolResponse[SimulateData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_simulate_investment",
            limiter,
            lambda request_id: service.simulate_investment(
                initial_capital,
                monthly_contribution,
                horizon_months,
                scenarios,
                fee_annual_pct,
                inflation_rate,
                include_monthly,
            ),
        )

    @server.tool(
        name="portfolio_stress_test",
        description=(
            "Apply explicit scenarios as a linear instantaneous shock on "
            "current values: shocks by instrument_id, asset_class, currency "
            "(applied to fx_to_base) and cash. A rate_shock moves prices by "
            "-duration*rate_move only for positions carrying a duration; other "
            "positions skip it with an explicit reason."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_stress_test(
        portfolio: Portfolio,
        scenarios: list[Scenario],
    ) -> ToolResponse[StressData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_stress_test",
            limiter,
            lambda request_id: service.stress_test(portfolio, scenarios),
        )

    @server.tool(
        name="portfolio_monte_carlo",
        description=(
            "Monte Carlo via bootstrap resampling of whole cross-sectional "
            "return vectors (preserves contemporaneous dependence) or "
            "block_bootstrap with block_size. Seed is required and results are "
            "reproducible. Horizon in months converts to steps via "
            "periods-per-month (daily 21, weekly 4, monthly 1). Outputs "
            "percentiles of final value and of yearly checkpoints, probability "
            "of ending below initial capital and the max-drawdown "
            "distribution — all conditional on the model."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_monte_carlo(
        initial_capital: Annotated[MoneyInput, Field(gt=0)],
        weights: dict[str, float],
        return_series: list[ReturnSeries],
        horizon_months: Annotated[int, Field(ge=1, le=1200)],
        simulations: Annotated[int, Field(ge=1)],
        seed: int,
        method: Literal["bootstrap", "block_bootstrap"] = "bootstrap",
        block_size: Annotated[int, Field(ge=1)] = 20,
        monthly_contribution: MoneyInput = Decimal("0"),
        cash_weight: Annotated[float, Field(ge=0, le=1)] = 0.0,
    ) -> ToolResponse[MonteCarloData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_monte_carlo",
            limiter,
            lambda request_id: service.monte_carlo(
                initial_capital,
                weights,
                return_series,
                horizon_months,
                simulations,
                seed,
                method,
                block_size,
                monthly_contribution,
                cash_weight,
            ),
        )

    @server.tool(
        name="portfolio_backtest_strategy",
        description=(
            "Declarative backtesting only: buy_and_hold, periodic_rebalance "
            "(monthly|quarterly|annually with target weights) and sma_crossover "
            "(single asset, fast/slow windows, long/flat). Signals use data up "
            "to t close only; execution at t+1 via next_open (requires open) "
            "or next_close. Raw series honour split_ratio (position rescale) "
            "and dividend (cash credit). fee_model {fixed, pct} plus "
            "slippage_bps. Optional benchmark and evaluation_start for "
            "in/out-of-sample metrics. Equity curve may be downsampled to "
            "max_equity_points; trades are capped with trades_has_more."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_backtest_strategy(
        strategy: Strategy,
        prices: list[PriceSeries],
        initial_capital: Annotated[MoneyInput, Field(gt=0)],
        fee_model: FeeModel | None = None,
        slippage_bps: Annotated[float, Field(ge=0)] = 0.0,
        execution_model: Literal["next_open", "next_close"] = "next_close",
        benchmark: PriceSeries | None = None,
        evaluation_start: date | None = None,
        risk_free_rate: float | None = None,
        max_trades: Annotated[int, Field(ge=1, le=10000)] = 500,
        max_equity_points: Annotated[int, Field(ge=10, le=5000)] = 366,
    ) -> ToolResponse[BacktestData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_backtest_strategy",
            limiter,
            lambda request_id: service.backtest_strategy(
                strategy,
                prices,
                initial_capital,
                fee_model,
                slippage_bps,
                execution_model,
                benchmark,
                evaluation_start,
                risk_free_rate,
                max_trades,
                max_equity_points,
            ),
        )

    @server.tool(
        name="portfolio_calculate_intrinsic_value",
        description=(
            "DCF on FCFF forecasts [{period, fcff}] discounted at "
            "discount_rate (WACC) with a Gordon terminal value "
            "(terminal_growth must be below discount_rate); enterprise value "
            "minus net_debt over diluted_shares. Optional mid-year convention. "
            "Sensitivity matrix over WACC +-0.5/1.0pp and g +-0.5pp (invalid "
            "cells return null with reason). cash_flow_type must be 'fcff'; "
            "'fcfe' is rejected to avoid mixing equity flows with WACC."
        ),
        annotations=ANNOTATIONS,
        structured_output=True,
    )
    async def portfolio_calculate_intrinsic_value(
        cash_flow_forecasts: list[CashFlowForecast],
        discount_rate: Annotated[float, Field(gt=0, lt=1)],
        terminal_growth: float,
        net_debt: MoneyInput,
        diluted_shares: Annotated[MoneyInput, Field(gt=0)],
        currency: Annotated[str, Field(min_length=3, max_length=3)],
        valuation_date: date,
        cash_flow_type: Literal["fcff", "fcfe"] = "fcff",
        mid_year_convention: bool = False,
    ) -> ToolResponse[IntrinsicValueData]:
        return await execute_tool(  # type: ignore[return-value]
            "portfolio_calculate_intrinsic_value",
            limiter,
            lambda request_id: service.calculate_intrinsic_value(
                cash_flow_forecasts,
                discount_rate,
                terminal_growth,
                net_debt,
                diluted_shares,
                currency,
                valuation_date,
                cash_flow_type,
                mid_year_convention,
            ),
        )
