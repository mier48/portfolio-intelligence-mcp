from __future__ import annotations

import math

import pytest

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.services import alignment, risk
from tests.conftest import make_series


def test_duplicate_dates_rejected() -> None:
    s = make_series("A", [0.01, 0.02])
    s.observations[1] = s.observations[0].model_copy()
    with pytest.raises(AppError) as e:
        alignment.align_series([s])
    assert e.value.code == ErrorCode.INVALID_INPUT


def test_frequency_mismatch_rejected() -> None:
    a = make_series("A", [0.01] * 5)
    b = make_series("B", [0.01] * 5, frequency="monthly", step_days=30)
    with pytest.raises(AppError) as e:
        alignment.align_series([a, b])
    assert e.value.code == ErrorCode.INVALID_INPUT


def test_currency_mismatch_rejected() -> None:
    a = make_series("A", [0.01] * 5)
    b = make_series("B", [0.01] * 5, currency="USD")
    with pytest.raises(AppError):
        alignment.align_series([a, b])


def test_non_finite_and_total_loss_rejected() -> None:
    # NaN is rejected at model construction (allow_inf_nan=False)
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        make_series("A", [0.01, float("nan"), 0.0])
    with pytest.raises(AppError):
        alignment.align_series([make_series("A", [0.01, -1.0, 0.0])])


def test_log_returns_converted_with_warning() -> None:
    s = make_series("A", [math.log(1.01), math.log(1.02), math.log(0.99)], return_type="log")
    out = alignment.align_series([s])
    assert out.matrix[0, 0] == pytest.approx(0.01)
    assert any("LOG_RETURNS_CONVERTED" in w for w in out.warnings)


def test_common_intersection() -> None:
    a = make_series("A", [0.01, 0.02, 0.03, 0.04])
    b = make_series("B", [0.0, 0.05, 0.01, 0.02], start=a.observations[1].date)
    out = alignment.align_series([a, b])
    assert len(out.dates) == 3


def test_limits() -> None:
    a = make_series("A", [0.01] * 10)
    with pytest.raises(AppError) as e:
        alignment.align_series([a], max_total_observations=5)
    assert e.value.code == ErrorCode.COMPUTATION_LIMIT


def test_correlation_perfect_and_constant() -> None:
    xa = dict(
        zip(
            [o.date for o in make_series("A", [0] * 6).observations],
            [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            strict=True,
        )
    )
    xb = {d: 2 * v for d, v in xa.items()}
    xc = dict.fromkeys(xa, 0.01)
    out = risk.compute_correlation_matrix([xa, xb, xc], ["A", "B", "C"], "pearson", 3)
    assert out["matrix"][0][1] == pytest.approx(1.0)
    assert out["matrix"][0][2] is None
    assert "CONSTANT_SERIES" in (out["reasons"][0][2] or "")


def test_correlation_min_observations() -> None:
    xs = make_series("A", [0.01, 0.02, 0.03])
    xa = {o.date: o.value for o in xs.observations}
    out = risk.compute_correlation_matrix([xa, xa], ["A", "B"], "pearson", 30)
    assert out["matrix"][0][1] is None
    assert "INSUFFICIENT_DATA" in (out["reasons"][0][1] or "")
