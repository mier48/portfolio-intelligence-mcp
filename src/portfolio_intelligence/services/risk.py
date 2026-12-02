"""Risk metrics engine.

Portfolio returns assume fixed target weights rebalanced to every period
(hypothetical rebalancing); this differs from buy-and-hold where weights drift.
Annualization uses ``periods_per_year`` (daily=252 configurable, weekly=52,
monthly=12). VaR/ES are one-period historical metrics on the loss
distribution: VaR is the empirical quantile of losses with linear
interpolation (numpy default), ES the mean of losses >= VaR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode

WEIGHT_TOLERANCE = 1e-6


@dataclass
class RiskResult:
    portfolio_returns: list[float]
    dates: list[date]
    annualized_volatility: float | None
    annualized_return: float | None
    sharpe_ratio: float | None
    sharpe_reason: str | None
    sortino_ratio: float | None
    max_drawdown: float
    max_drawdown_peak_date: date | None
    max_drawdown_trough_date: date | None
    var: float | None
    expected_shortfall: float | None
    confidence_level: float
    horizon: str
    tail_observations: int
    beta: float | None = None
    tracking_error: float | None = None
    benchmark_observations: int | None = None
    warnings: list[str] = field(default_factory=list)


def validate_weights(
    weights: list[float],
    instrument_ids: list[str],
    cash_weight: float,
    long_only: bool = True,
) -> None:
    if len(weights) != len(instrument_ids):
        raise AppError(
            ErrorCode.INVALID_INPUT,
            "weights must have exactly one entry per return series",
        )
    if long_only and any(w < -WEIGHT_TOLERANCE for w in weights):
        raise AppError(ErrorCode.INVALID_INPUT, "Negative weights are not supported in the MVP")
    if cash_weight < -WEIGHT_TOLERANCE:
        raise AppError(ErrorCode.INVALID_INPUT, "cash_weight cannot be negative")
    total = sum(weights) + cash_weight
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            f"weights plus cash_weight must sum to 1 (got {total:.8f})",
        )


def portfolio_returns(matrix: np.ndarray, weights: list[float]) -> np.ndarray:
    """Rebalanced-each-period portfolio returns (simple returns)."""
    return matrix @ np.asarray(weights, dtype=np.float64)


def max_drawdown(returns: np.ndarray, dates: list[date]) -> tuple[float, date | None, date | None]:
    wealth = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(wealth)
    drawdowns = wealth / running_max - 1.0
    trough_idx = int(np.argmin(drawdowns))
    mdd = float(-drawdowns[trough_idx])
    if mdd <= 0:
        return 0.0, None, None
    peak_idx = int(np.argmax(wealth[: trough_idx + 1]))
    return mdd, dates[peak_idx], dates[trough_idx]


def compute_risk(
    matrix: np.ndarray,
    dates: list[date],
    weights: list[float],
    ppy: int,
    confidence_level: float = 0.95,
    risk_free_rate: float | None = None,
    benchmark_returns: np.ndarray | None = None,
) -> RiskResult:
    """matrix: (n_obs, n_assets) simple returns; weights rebalanced each period."""
    if not 0.9 <= confidence_level <= 0.995:
        raise AppError(ErrorCode.INVALID_INPUT, "confidence_level must be within [0.9, 0.995]")
    r = portfolio_returns(matrix, weights)
    n = r.size
    warnings: list[str] = []

    vol = float(np.std(r, ddof=1) * np.sqrt(ppy)) if n > 1 else None

    growth = float(np.prod(1.0 + r))
    ann_return = growth ** (ppy / n) - 1.0 if growth > 0 else -1.0

    sharpe: float | None = None
    sharpe_reason: str | None = None
    periodic_rf = 0.0
    if risk_free_rate is None:
        sharpe_reason = "risk_free_rate not provided"
    else:
        periodic_rf = (1.0 + risk_free_rate) ** (1.0 / ppy) - 1.0
    std = float(np.std(r, ddof=1))
    if risk_free_rate is not None:
        if std == 0.0:
            sharpe_reason = "zero return dispersion"
        else:
            sharpe = float((np.mean(r) - periodic_rf) / std * np.sqrt(ppy))

    downside = r - periodic_rf
    downside = downside[downside < 0]
    sortino: float | None = None
    if downside.size > 0 and std > 0:
        dd = float(np.sqrt(np.mean(downside**2)))
        if dd > 0:
            sortino = float((np.mean(r) - periodic_rf) / dd * np.sqrt(ppy))

    mdd, peak, trough = max_drawdown(r, dates)

    losses = -r
    var = float(np.quantile(losses, confidence_level, method="linear"))
    tail = losses[losses >= var]
    es = float(np.mean(tail)) if tail.size else None
    tail_n = int(tail.size)
    if tail_n < 10:
        warnings.append(
            f"SMALL_TAIL_SAMPLE: only {tail_n} observations at/above VaR; "
            "tail estimates are unreliable"
        )

    beta: float | None = None
    tracking_error: float | None = None
    bench_n: int | None = None
    if benchmark_returns is not None:
        # benchmark_returns must already be aligned to `dates`
        b = np.asarray(benchmark_returns, dtype=np.float64)
        bench_n = int(b.size)
        var_b = float(np.var(b, ddof=1))
        if var_b > 0 and n > 1:
            beta = float(np.cov(r, b, ddof=1)[0, 1] / var_b)
        if n > 1:
            tracking_error = float(np.std(r - b, ddof=1) * np.sqrt(ppy))

    return RiskResult(
        portfolio_returns=[float(x) for x in r],
        dates=dates,
        annualized_volatility=vol,
        annualized_return=ann_return,
        sharpe_ratio=sharpe,
        sharpe_reason=sharpe_reason,
        sortino_ratio=sortino,
        max_drawdown=mdd,
        max_drawdown_peak_date=peak,
        max_drawdown_trough_date=trough,
        var=var,
        expected_shortfall=es,
        confidence_level=confidence_level,
        horizon="1 period",
        tail_observations=tail_n,
        beta=beta,
        tracking_error=tracking_error,
        benchmark_observations=bench_n,
        warnings=warnings,
    )


def pairwise_common(
    series: list[dict[date, float]],
) -> dict[tuple[int, int], tuple[int, np.ndarray, np.ndarray]]:
    """Return pairwise aligned vectors {(i,j): (n, x, y)} for i<j."""
    out: dict[tuple[int, int], tuple[int, np.ndarray, np.ndarray]] = {}
    for i in range(len(series)):
        for j in range(i + 1, len(series)):
            common = sorted(set(series[i]) & set(series[j]))
            if common:
                x = np.array([series[i][d] for d in common])
                y = np.array([series[j][d] for d in common])
                out[(i, j)] = (len(common), x, y)
            else:
                out[(i, j)] = (0, np.array([]), np.array([]))
    return out


def correlation_pair(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float | None, str | None]:
    from scipy import stats

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, "CONSTANT_SERIES: correlation undefined for a constant series"
    res = stats.pearsonr(x, y) if method == "pearson" else stats.spearmanr(x, y)
    value = float(res.statistic)  # type: ignore[union-attr]
    if not np.isfinite(value):
        return None, "Correlation is not finite for this sample"
    return value, None


def compute_correlation_matrix(
    series: list[dict[date, float]],
    instrument_ids: list[str],
    method: str,
    min_observations: int,
) -> dict[str, Any]:
    n = len(instrument_ids)
    matrix: list[list[float | None]] = [[None] * n for _ in range(n)]
    reasons: list[list[str | None]] = [[None] * n for _ in range(n)]
    ns: list[list[int | None]] = [[None] * n for _ in range(n)]
    warnings: list[str] = []
    pairs = pairwise_common(series)
    for i in range(n):
        matrix[i][i] = 1.0
        ns[i][i] = len(series[i])
    for (i, j), (count, x, y) in pairs.items():
        ns[i][j] = ns[j][i] = count
        if count < min_observations:
            reason = f"INSUFFICIENT_DATA: {count} common observations < {min_observations}"
            reasons[i][j] = reasons[j][i] = reason
            warnings.append(f"{instrument_ids[i]}/{instrument_ids[j]}: {reason}")
            continue
        value, reason = correlation_pair(x, y, method)
        matrix[i][j] = matrix[j][i] = value
        if reason:
            reasons[i][j] = reasons[j][i] = reason
            warnings.append(f"{instrument_ids[i]}/{instrument_ids[j]}: {reason}")
    return {
        "matrix": matrix,
        "reasons": reasons,
        "observations": ns,
        "warnings": warnings,
    }
