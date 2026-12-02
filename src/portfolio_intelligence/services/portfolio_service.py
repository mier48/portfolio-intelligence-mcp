"""Thin service layer: orchestrates engines and builds response payloads."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np

from portfolio_intelligence.config import Settings
from portfolio_intelligence.infrastructure.compute import run_compute
from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.models.common import Methodology, ToolResponse, WarningItem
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
    BacktestTradeOut,
    CorrelationData,
    HoldingsData,
    IntrinsicValueData,
    MonteCarloData,
    OptimizeData,
    PathPointOut,
    PositionImpactOut,
    PositionSizeData,
    PositionValueOut,
    ProfileValidationData,
    RebalanceData,
    RiskData,
    ScenarioImpactOut,
    ScenarioSimOut,
    SensitivityCell,
    SimulateData,
    StressData,
    TradeOut,
)
from portfolio_intelligence.services import (
    alignment,
    backtesting,
    holdings,
    monte_carlo,
    optimizer,
    profile,
    rebalancing,
    risk,
    simulation,
    sizing,
    stress,
    valuation,
)

METHOD_VERSION = "portfolio-methods/1.0"


def _m(parameters: dict[str, Any], assumptions: list[str]) -> Methodology:
    return Methodology(version=METHOD_VERSION, parameters=parameters, assumptions=assumptions)


def _warn(codes: list[str]) -> list[WarningItem]:
    return [WarningItem(code=c.split(":")[0], message=c) for c in codes]


class PortfolioService:
    def __init__(self, settings: Settings) -> None:
        self._s = settings

    # -- helpers ---------------------------------------------------------

    def _align(
        self,
        series_list: list[ReturnSeries],
        base_currency: str | None = None,
        min_common: int = 2,
    ) -> alignment.AlignedSeries:
        return alignment.align_series(
            series_list,
            base_currency=base_currency,
            max_assets=self._s.portfolio_max_assets,
            max_observations_per_asset=self._s.portfolio_max_observations_per_asset,
            max_total_observations=self._s.portfolio_max_total_observations,
            trading_days_per_year=self._s.portfolio_trading_days_per_year,
            min_common_observations=min_common,
        )

    def _limits_kwargs(self) -> dict[str, Any]:
        return {
            "timeout_seconds": self._s.portfolio_compute_timeout_seconds,
            "compute_mode": self._s.portfolio_compute_mode,
        }

    # -- tools -----------------------------------------------------------

    async def validate_profile(self, p: InvestorProfile) -> ToolResponse[ProfileValidationData]:
        res = profile.validate_profile(p)
        data = ProfileValidationData(
            missing_fields=res.missing_fields,
            inconsistencies=res.inconsistencies,
            applicable_constraints=res.applicable_constraints,
            disclaimers=res.disclaimers,
            methodology=_m(
                {"capacity_drawdown_caps": profile.CAPACITY_DRAWDOWN_CAP},
                [
                    "Unknown profile fields remain null; no aggressive default is assumed",
                    "risk_capacity governs over subjective risk_tolerance",
                ],
            ),
        )
        return ToolResponse(data=data, warnings=_warn(res.warnings))

    async def analyze_holdings(
        self, portfolio: Portfolio, max_price_age_seconds: float | None
    ) -> ToolResponse[HoldingsData]:
        res = holdings.analyze_holdings(portfolio, max_price_age_seconds)
        data = HoldingsData(
            base_currency=portfolio.base_currency,
            total_value_base=res.total_value_base,
            cash_base=res.cash_base,
            cash_weight=res.cash_weight,
            positions=[
                PositionValueOut(
                    instrument_id=p.instrument_id,
                    value_base=p.value_base,
                    weight=p.weight,
                    asset_class=p.asset_class,
                    sector=p.sector,
                    currency=p.currency,
                    stale=p.stale,
                    unrealized_pnl=p.unrealized_pnl,
                )
                for p in res.positions
            ],
            exposure_by_asset_class=res.exposure_by_asset_class,
            exposure_by_sector=res.exposure_by_sector,
            exposure_by_currency=res.exposure_by_currency,
            weight_sum_error=res.weight_sum_error,
            stale_instruments=res.stale_instruments,
            methodology=_m(
                {"valuation": "value = quantity * price * fx_to_base (Decimal, exact)"},
                ["Weights reconcile to 1 within 1e-6 including cash"],
            ),
        )
        return ToolResponse(
            data=data,
            warnings=_warn(res.warnings),
            status="partial" if res.stale_instruments else "ok",
        )

    async def calculate_position_size(
        self,
        *,
        capital: Decimal,
        risk_budget_pct: float,
        entry_price: Decimal,
        stop_price: Decimal,
        fx_to_base: Decimal,
        fees: FeeModel | None,
        lot_size: Decimal,
        max_position_weight: float | None,
        slippage_per_unit: Decimal | None,
    ) -> ToolResponse[PositionSizeData]:
        res = sizing.calculate_position_size(
            capital=capital,
            risk_budget_pct=risk_budget_pct,
            entry_price=entry_price,
            stop_price=stop_price,
            fx_to_base=fx_to_base,
            fees=fees,
            lot_size=lot_size,
            max_position_weight=max_position_weight,
            slippage_per_unit=slippage_per_unit,
        )
        data = PositionSizeData(
            quantity=res.quantity,
            lots=res.lots,
            lot_size=res.lot_size,
            notional_base=res.notional_base,
            estimated_loss_at_stop=res.estimated_loss_at_stop,
            estimated_loss_including_costs=res.estimated_loss_including_costs,
            risk_budget_base=res.risk_budget_base,
            estimated_total_fees=res.estimated_total_fees,
            position_weight=res.position_weight,
            binding_constraint=res.binding_constraint,
            zero_reason=res.zero_reason,
            methodology=_m(
                {
                    "risk_per_unit": "(entry - stop + slippage_per_unit) * fx_to_base",
                    "fees": "fixed and pct counted on entry and exit legs",
                    "rounding": "floor to whole lots",
                },
                ["Long-only, no leverage; stop is not a guaranteed exit price"],
            ),
        )
        return ToolResponse(data=data, warnings=_warn(res.warnings))

    async def calculate_risk(
        self,
        weights: dict[str, float],
        return_series: list[ReturnSeries],
        confidence_level: float,
        risk_free_rate: float | None,
        benchmark_series: ReturnSeries | None,
        cash_weight: float,
    ) -> ToolResponse[RiskData]:
        aligned = self._align(return_series)
        w = _weights_vector(weights, aligned.instrument_ids)
        risk.validate_weights(w, aligned.instrument_ids, cash_weight)

        bench_vec: np.ndarray | None = None
        if benchmark_series is not None:
            bvals = _series_values(benchmark_series)
            vec = [bvals.get(d) for d in aligned.dates]
            if any(v is None for v in vec):
                # align benchmark onto common dates via intersection
                common = [d for d in aligned.dates if d in bvals]
                if len(common) < 2:
                    raise AppError(
                        ErrorCode.INSUFFICIENT_DATA,
                        "Benchmark shares fewer than 2 dates with the portfolio series",
                    )
                keep = [aligned.dates.index(d) for d in common]
                matrix = aligned.matrix[keep]
                dates = [aligned.dates[i] for i in keep]
                bench_vec = np.array([bvals[d] for d in common], dtype=np.float64)
                aligned = alignment.AlignedSeries(
                    matrix=matrix,
                    dates=dates,
                    instrument_ids=aligned.instrument_ids,
                    frequency=aligned.frequency,
                    periods_per_year=aligned.periods_per_year,
                    warnings=aligned.warnings,
                )
            else:
                bench_vec = np.array([v for v in vec if v is not None], dtype=np.float64)

        res = await run_compute(
            risk.compute_risk,
            aligned.matrix,
            aligned.dates,
            w,
            aligned.periods_per_year,
            confidence_level,
            risk_free_rate,
            bench_vec,
            **self._limits_kwargs(),
        )
        data = RiskData(
            observations=len(res.dates),
            frequency=aligned.frequency,
            periods_per_year=aligned.periods_per_year,
            annualized_volatility=res.annualized_volatility,
            annualized_return=res.annualized_return,
            sharpe_ratio=res.sharpe_ratio,
            sharpe_reason=res.sharpe_reason,
            sortino_ratio=res.sortino_ratio,
            max_drawdown=res.max_drawdown,
            max_drawdown_peak_date=res.max_drawdown_peak_date,
            max_drawdown_trough_date=res.max_drawdown_trough_date,
            value_at_risk=res.var,
            expected_shortfall=res.expected_shortfall,
            confidence_level=res.confidence_level,
            horizon=res.horizon,
            tail_observations=res.tail_observations,
            beta=res.beta,
            tracking_error=res.tracking_error,
            benchmark_observations=res.benchmark_observations,
            cash_weight=cash_weight,
            methodology=_m(
                {
                    "portfolio_returns": "rebalanced each period (not buy-and-hold)",
                    "var_method": "historical loss quantile, linear interpolation",
                    "es_method": "mean of losses >= VaR",
                    "sharpe": "(mean(r)-rf_periodic)/std*sqrt(ppy)",
                },
                [
                    "VaR/ES are one-period historical metrics, not worst-case losses",
                    "cash earns zero return in the MVP",
                ],
            ),
        )
        warnings = _warn(aligned.warnings + res.warnings)
        return ToolResponse(data=data, warnings=warnings)

    async def calculate_correlation(
        self,
        return_series: list[ReturnSeries],
        method: str,
        min_observations: int,
    ) -> ToolResponse[CorrelationData]:
        # Validation of frequency/currency via alignment (min 2 common),
        # correlation itself uses pairwise common samples.
        aligned = self._align(return_series, min_common=2)
        dicts = [_series_values(s, convert_log=True) for s in return_series]
        out = risk.compute_correlation_matrix(
            dicts, aligned.instrument_ids, method, min_observations
        )
        data = CorrelationData(
            method=method,
            instrument_ids=aligned.instrument_ids,
            matrix=out["matrix"],
            reasons=out["reasons"],
            observations=out["observations"],
            min_observations=min_observations,
            methodology=_m(
                {"method": method, "sample": "pairwise common dates, no forward fill"},
                ["Constant series yield null correlation with reason"],
            ),
        )
        return ToolResponse(data=data, warnings=_warn(aligned.warnings + out["warnings"]))

    async def optimize_allocation(
        self,
        return_series: list[ReturnSeries],
        constraints: OptimizationConstraints,
        objective: str,
        expected_returns: dict[str, float] | None,
        risk_free_rate: float | None,
        current_weights: dict[str, float] | None,
        covariance_method: str,
        asset_class_map: dict[str, str] | None,
    ) -> ToolResponse[OptimizeData]:
        aligned = self._align(return_series)
        ids = aligned.instrument_ids

        if constraints.allow_leverage:
            raise AppError(
                ErrorCode.INVALID_INPUT,
                "allow_leverage is not supported in the MVP",
            )
        spec = optimizer.ConstraintSpec(
            min_weight=constraints.min_weight,
            max_weight=constraints.max_weight,
            min_cash_weight=constraints.min_cash_weight,
            max_turnover=constraints.max_turnover,
        )
        for al in constraints.asset_limits:
            if al.instrument_id not in ids:
                raise AppError(
                    ErrorCode.INVALID_INPUT,
                    f"asset_limits reference unknown instrument {al.instrument_id}",
                )
            idx = ids.index(al.instrument_id)
            spec.asset_min[idx] = al.min_weight
            spec.asset_max[idx] = al.max_weight
        if constraints.group_limits:
            if asset_class_map is None:
                raise AppError(
                    ErrorCode.INVALID_INPUT,
                    "group_limits require asset_class_map (instrument_id -> asset_class)",
                )
            for gl in constraints.group_limits:
                indices = [i for i, iid in enumerate(ids) if asset_class_map.get(iid) == gl.group]
                if not indices:
                    raise AppError(
                        ErrorCode.INVALID_INPUT,
                        f"group_limits reference asset_class {gl.group} with no member instruments",
                    )
                spec.group_limits.append((indices, gl.min_weight, gl.max_weight))
        if current_weights is not None:
            cw = _weights_vector(current_weights, ids)
            spec.current_weights = np.array(cw, dtype=np.float64)
        elif constraints.max_turnover is not None:
            raise AppError(
                ErrorCode.INVALID_INPUT,
                "max_turnover requires current_weights",
            )

        mu = None
        if expected_returns is not None:
            missing = [i for i in ids if i not in expected_returns]
            if missing:
                raise AppError(
                    ErrorCode.INVALID_INPUT,
                    f"expected_returns missing instruments: {missing}",
                )
            mu = np.array([expected_returns[i] for i in ids], dtype=np.float64)
        rf_periodic = (
            (1.0 + risk_free_rate) ** (1.0 / aligned.periods_per_year) - 1.0
            if risk_free_rate is not None
            else 0.0
        )

        res = await run_compute(
            optimizer.optimize,
            aligned.matrix,
            objective,
            spec,
            expected_returns=mu,
            risk_free_rate_periodic=rf_periodic,
            covariance_method=covariance_method,
            ppy=aligned.periods_per_year,
            **self._limits_kwargs(),
        )
        data = OptimizeData(
            weights={iid: res.weights[i] for i, iid in enumerate(ids)},
            cash_weight=res.cash_weight,
            objective=objective,
            covariance_method=covariance_method,
            in_sample_volatility=res.in_sample_volatility,
            in_sample_return=res.in_sample_return,
            in_sample_sharpe=res.in_sample_sharpe,
            risk_contributions={iid: res.risk_contributions[i] for i, iid in enumerate(ids)},
            hhi=res.hhi,
            effective_n=res.effective_n,
            solver_status=res.solver_status,
            solver_iterations=res.solver_iterations,
            shrinkage=res.shrinkage,
            methodology=_m(
                {
                    "objective": objective,
                    "covariance": covariance_method,
                    "solver": "scipy SLSQP with linprog feasibility pre-check",
                    "expected_returns_source": "explicit input"
                    if expected_returns
                    else "sample mean (descriptive only)",
                },
                [
                    "In-sample metrics do not prove predictive capacity",
                    "Historical means are descriptive statistics, not forecasts",
                ],
            ),
        )
        return ToolResponse(data=data, warnings=_warn(aligned.warnings + res.warnings))

    async def calculate_rebalancing(
        self,
        portfolio: Portfolio,
        target_weights: dict[str, float],
        fee_model: FeeModel | None,
        min_trade_value: Decimal,
        lot_sizes: dict[str, Decimal] | None,
    ) -> ToolResponse[RebalanceData]:
        res = rebalancing.calculate_rebalancing(
            portfolio, target_weights, fee_model, min_trade_value, lot_sizes
        )
        data = RebalanceData(
            trades=[
                TradeOut(
                    instrument_id=t.instrument_id,
                    side=t.side,  # type: ignore[arg-type]
                    quantity=t.quantity,
                    price_base=t.price_base,
                    value_base=t.value_base,
                    estimated_fee=t.estimated_fee,
                    weight_before=t.weight_before,
                    weight_after=t.weight_after,
                )
                for t in res.trades
            ],
            residual_cash_base=res.residual_cash_base,
            total_costs_base=res.total_costs_base,
            portfolio_value_base=res.target_value_base,
            methodology=_m(
                {
                    "order": "sells fund buys; buys rounded down to lots without overspending",
                    "cash": "residual cash may remain when lots do not fit targets exactly",
                },
                ["Taxes are not modelled"],
            ),
        )
        return ToolResponse(data=data, warnings=_warn(res.warnings))

    async def simulate_investment(
        self,
        initial_capital: Decimal,
        monthly_contribution: Decimal,
        horizon_months: int,
        scenarios: list[InvestmentScenario],
        fee_annual_pct: float,
        inflation_rate: float | None,
        include_monthly: bool,
    ) -> ToolResponse[SimulateData]:
        if horizon_months < 1 or horizon_months > 1200:
            raise AppError(ErrorCode.INVALID_INPUT, "horizon_months must be within [1, 1200]")
        outs = [
            simulation.simulate_scenario(
                s.name,
                s.annual_return,
                initial_capital,
                monthly_contribution,
                horizon_months,
                fee_annual_pct,
                inflation_rate,
                include_monthly,
            )
            for s in scenarios
        ]
        data = SimulateData(
            horizon_months=horizon_months,
            monthly_contribution=monthly_contribution,
            scenarios=[
                ScenarioSimOut(
                    name=o.name,
                    annual_return=o.annual_return,
                    final_value_nominal=o.final_value_nominal,
                    final_value_real=o.final_value_real,
                    total_contributions=o.total_contributions,
                    total_return_nominal=o.total_return_nominal,
                    path=[
                        PathPointOut(
                            month=p.month,
                            year=p.year,
                            nominal_value=p.nominal_value,
                            real_value=p.real_value,
                            cumulative_contributions=p.cumulative_contributions,
                            cumulative_returns=p.cumulative_returns,
                        )
                        for p in o.path
                    ],
                )
                for o in outs
            ],
            methodology=_m(
                {
                    "monthly_rate": "(1+annual)^(1/12)-1",
                    "contributions": "month end",
                    "fees": "annual pct converted to monthly the same way",
                },
                ["Deterministic scenario arithmetic; not a forecast"],
            ),
        )
        return ToolResponse(data=data)

    async def stress_test(
        self, portfolio: Portfolio, scenarios: list[Scenario]
    ) -> ToolResponse[StressData]:
        results = stress.run_stress_test(portfolio, scenarios)
        data = StressData(
            method="linear instantaneous shock on current values",
            scenarios=[
                ScenarioImpactOut(
                    name=r.name,
                    total_before=r.total_before,
                    total_after=r.total_after,
                    impact_base=r.impact_base,
                    impact_pct=r.impact_pct,
                    cash_impact=r.cash_impact,
                    positions=[
                        PositionImpactOut(
                            instrument_id=p.instrument_id,
                            value_before=p.value_before,
                            value_after=p.value_after,
                            impact=p.impact,
                            applied_shocks=p.applied_shocks,
                            skipped=p.skipped,
                        )
                        for p in r.positions
                    ],
                )
                for r in results
            ],
            methodology=_m(
                {
                    "method": "additive relative shocks on current values; "
                    "rate shocks apply -duration*dy only to positions with duration"
                },
                ["Linear approximation; no second-order or correlation effects"],
            ),
        )
        skipped = [
            f"RATE_SHOCK_SKIPPED: {p.instrument_id}"
            for r in results
            for p in r.positions
            if p.skipped
        ]
        return ToolResponse(data=data, warnings=_warn(skipped))

    async def monte_carlo(
        self,
        initial_capital: Decimal,
        weights: dict[str, float],
        return_series: list[ReturnSeries],
        horizon_months: int,
        simulations: int,
        seed: int,
        method: str,
        block_size: int,
        monthly_contribution: Decimal,
        cash_weight: float,
    ) -> ToolResponse[MonteCarloData]:
        if not 1 <= simulations <= self._s.portfolio_max_simulations:
            raise AppError(
                ErrorCode.COMPUTATION_LIMIT,
                f"simulations must be within [1, {self._s.portfolio_max_simulations}]",
            )
        if horizon_months < 1:
            raise AppError(ErrorCode.INVALID_INPUT, "horizon_months must be >= 1")
        aligned = self._align(return_series, min_common=5)
        w = _weights_vector(weights, aligned.instrument_ids)
        risk.validate_weights(w, aligned.instrument_ids, cash_weight)

        res = await run_compute(
            monte_carlo.run_monte_carlo,
            aligned.matrix,
            np.asarray(w, dtype=np.float64),
            float(initial_capital),
            horizon_months,
            simulations,
            seed,
            aligned.frequency,
            method,
            block_size,
            float(monthly_contribution),
            None,
            self._s.portfolio_max_simulation_steps,
            **self._limits_kwargs(),
        )
        data = MonteCarloData(
            simulations=res.simulations,
            steps=res.steps,
            seed=res.seed,
            method=method,
            horizon_months=horizon_months,
            final_value_percentiles=res.final_value_percentiles,
            probability_below_initial=res.probability_below_initial,
            yearly_checkpoint_percentiles=res.yearly_checkpoint_percentiles,
            max_drawdown_percentiles=res.max_drawdown_percentiles,
            methodology=_m(
                {
                    "method": method,
                    "generator": "numpy PCG64",
                    "weights": "rebalanced each simulated period",
                    "contribution": "monthly_contribution spread evenly across steps",
                },
                ["Percentiles are conditional on the model; stationarity assumed"],
            ),
        )
        return ToolResponse(data=data, warnings=_warn(aligned.warnings + res.warnings))

    async def backtest_strategy(
        self,
        strategy: Strategy,
        prices: list[PriceSeries],
        initial_capital: Decimal,
        fee_model: FeeModel | None,
        slippage_bps: float,
        execution_model: str,
        benchmark: PriceSeries | None,
        evaluation_start: date | None,
        risk_free_rate: float | None,
        max_trades: int,
        max_equity_points: int,
    ) -> ToolResponse[BacktestData]:
        res = await run_compute(
            backtesting.run_backtest,
            strategy,
            prices,
            float(initial_capital),
            fee_model,
            slippage_bps,
            execution_model,
            benchmark,
            evaluation_start,
            risk_free_rate,
            max_trades,
            max_equity_points,
            **self._limits_kwargs(),
        )
        data = BacktestData(
            equity_curve=res.equity_curve,
            equity_curve_total_points=res.equity_curve_total_points,
            equity_curve_sampled=res.equity_curve_sampled,
            trades=[
                BacktestTradeOut(
                    date=t.date,
                    instrument_id=t.instrument_id,
                    side=t.side,
                    quantity=t.quantity,
                    price=t.price,
                    value=t.value,
                    fee=t.fee,
                )
                for t in res.trades
            ],
            trades_total=res.trades_total,
            trades_has_more=res.trades_has_more,
            metrics=res.metrics,
            benchmark_equity=res.benchmark_equity,
            methodology=_m(
                {
                    "execution": f"signals on close(t), fill at t+1 ({execution_model})",
                    "corporate_actions": "raw series: split_ratio rescales quantity, "
                    "dividend credited to cash on ex-date",
                    "metrics": "returns on daily closes; CAGR over calendar time",
                },
                [
                    "No real orders are executed",
                    "Prices may be forward-filled for valuation on dates with no bar",
                ],
            ),
        )
        return ToolResponse(data=data, warnings=_warn(res.warnings))

    async def calculate_intrinsic_value(
        self,
        cash_flow_forecasts: list[CashFlowForecast],
        discount_rate: float,
        terminal_growth: float,
        net_debt: Decimal,
        diluted_shares: Decimal,
        currency: str,
        valuation_date: date,
        cash_flow_type: str,
        mid_year_convention: bool,
    ) -> ToolResponse[IntrinsicValueData]:
        res = valuation.calculate_intrinsic_value(
            cash_flow_forecasts,
            discount_rate,
            terminal_growth,
            net_debt,
            diluted_shares,
            cash_flow_type,
            mid_year_convention,
        )
        data = IntrinsicValueData(
            currency=currency,
            enterprise_value=res.enterprise_value,
            equity_value=res.equity_value,
            value_per_share=res.value_per_share,
            pv_forecasts=res.pv_forecasts,
            pv_terminal=res.pv_terminal,
            terminal_value=res.terminal_value,
            sensitivity=[SensitivityCell.model_validate(c) for c in res.sensitivity],
            methodology=_m(
                {
                    "type": "FCFF DCF with Gordon terminal value",
                    "mid_year_convention": mid_year_convention,
                    "valuation_date": valuation_date.isoformat(),
                    "sensitivity": "WACC +-0.5/1.0pp, g +-0.5pp",
                },
                [
                    "Terminal value requires discount_rate > terminal_growth",
                    "FCFE is rejected to avoid mixing equity flows with WACC",
                ],
            ),
        )
        return ToolResponse(data=data)


def _weights_vector(weights: dict[str, float], instrument_ids: list[str]) -> list[float]:
    unknown = [k for k in weights if k not in instrument_ids]
    if unknown:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            f"weights reference instruments not in return_series: {unknown}",
        )
    for iid, w in weights.items():
        if not math.isfinite(w):
            raise AppError(ErrorCode.INVALID_INPUT, f"Non-finite weight for {iid}")
    return [weights.get(iid, 0.0) for iid in instrument_ids]


def _series_values(series: ReturnSeries, convert_log: bool = False) -> dict[date, float]:
    values: dict[date, float] = {}
    for obs in series.observations:
        v = obs.value
        if convert_log and series.return_type == "log":
            v = math.exp(v) - 1.0
        values[obs.date] = v
    return values
