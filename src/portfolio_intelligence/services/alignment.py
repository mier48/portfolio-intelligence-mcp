"""Return-series validation and calendar alignment.

Rules (documented decisions):
- All series must share the same frequency and the same currency (the declared
  base currency of the request; the MVP performs no implicit FX conversion).
- Dates are sorted ascending; duplicates are rejected (INVALID_INPUT).
- No forward fill: alignment is the intersection of dates across series.
- Log returns are converted to simple returns via ``exp(r) - 1`` and a warning
  is emitted when mixing conventions.
- Non-finite values and returns <= -1 (total loss beyond -100%) are rejected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.models.domain import ReturnSeries

PERIODS_PER_YEAR = {"daily": 252, "weekly": 52, "monthly": 12}


@dataclass
class AlignedSeries:
    """Aligned simple-return matrix plus metadata."""

    matrix: np.ndarray  # shape (n_obs, n_assets)
    dates: list[date]
    instrument_ids: list[str]
    frequency: str
    periods_per_year: int
    warnings: list[str] = field(default_factory=list)


def periods_per_year(frequency: str, trading_days: int = 252) -> int:
    if frequency == "daily":
        return trading_days
    if frequency == "weekly":
        return 52
    if frequency == "monthly":
        return 12
    raise AppError(ErrorCode.INVALID_INPUT, f"Unknown frequency {frequency!r}")


def _clean_series(
    series: ReturnSeries,
    max_observations: int,
    warnings: list[str],
) -> dict[date, float]:
    if len(series.observations) > max_observations:
        raise AppError(
            ErrorCode.COMPUTATION_LIMIT,
            f"Series {series.instrument_id} has {len(series.observations)} observations "
            f"(max {max_observations})",
        )
    values: dict[date, float] = {}
    for obs in series.observations:
        if obs.date in values:
            raise AppError(
                ErrorCode.INVALID_INPUT,
                f"Duplicate date {obs.date} in series {series.instrument_id}",
            )
        v = obs.value
        if not math.isfinite(v):
            raise AppError(
                ErrorCode.INVALID_INPUT,
                f"Non-finite return in series {series.instrument_id} on {obs.date}",
            )
        if series.return_type == "log":
            v = math.exp(v) - 1.0
            warnings.append(
                f"LOG_RETURNS_CONVERTED: series {series.instrument_id} log returns "
                "converted to simple via exp(r)-1"
            )
        if v <= -1.0:
            raise AppError(
                ErrorCode.INVALID_INPUT,
                f"Return <= -100% in series {series.instrument_id} on {obs.date}",
            )
        values[obs.date] = v
    return values


def align_series(
    series_list: list[ReturnSeries],
    *,
    base_currency: str | None = None,
    max_assets: int = 50,
    max_observations_per_asset: int = 5000,
    max_total_observations: int = 100_000,
    trading_days_per_year: int = 252,
    min_common_observations: int = 2,
) -> AlignedSeries:
    if not series_list:
        raise AppError(ErrorCode.INVALID_INPUT, "At least one return series is required")
    if len(series_list) > max_assets:
        raise AppError(
            ErrorCode.COMPUTATION_LIMIT,
            f"{len(series_list)} assets exceeds the limit of {max_assets}",
        )
    total = sum(len(s.observations) for s in series_list)
    if total > max_total_observations:
        raise AppError(
            ErrorCode.COMPUTATION_LIMIT,
            f"{total} total observations exceeds the limit of {max_total_observations}",
        )

    frequencies = {s.frequency for s in series_list}
    if len(frequencies) != 1:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            "All return series must share the same frequency",
        )
    frequency = series_list[0].frequency

    currencies = {s.currency for s in series_list}
    if len(currencies) != 1:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            "All return series must be denominated in the same currency; "
            "the MVP performs no implicit FX conversion",
        )
    if base_currency is not None and currencies != {base_currency}:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            f"Series currency {sorted(currencies)} does not match base currency {base_currency}",
        )

    warnings: list[str] = []
    per_series: list[dict[date, float]] = [
        _clean_series(s, max_observations_per_asset, warnings) for s in series_list
    ]
    # Deduplicate warnings
    warnings = sorted(set(warnings))

    common_dates = sorted(set.intersection(*(set(d) for d in per_series)))
    if len(common_dates) < min_common_observations:
        raise AppError(
            ErrorCode.INSUFFICIENT_DATA,
            f"Only {len(common_dates)} common observations across series "
            f"(need >= {min_common_observations})",
        )

    matrix = np.array(
        [[values[d] for values in per_series] for d in common_dates], dtype=np.float64
    )
    return AlignedSeries(
        matrix=matrix,
        dates=common_dates,
        instrument_ids=[s.instrument_id for s in series_list],
        frequency=frequency,
        periods_per_year=periods_per_year(frequency, trading_days_per_year),
        warnings=warnings,
    )
