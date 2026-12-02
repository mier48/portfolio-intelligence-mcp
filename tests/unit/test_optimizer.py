from __future__ import annotations

import numpy as np
import pytest

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.services import optimizer
from portfolio_intelligence.services.optimizer import ConstraintSpec


def test_ledoit_wolf_matches_sklearn_reference() -> None:
    """Reference computed once with sklearn.covariance.ledoit_wolf."""
    rng = np.random.RandomState(42)
    x = rng.randn(60, 4) @ np.array(
        [[1, 0.5, 0.2, 0.1], [0.5, 1, 0.3, 0], [0.2, 0.3, 1, 0.4], [0.1, 0, 0.4, 1]]
    )
    cov, shrink = optimizer.ledoit_wolf_covariance(x)
    assert shrink == pytest.approx(0.1040657503305321, abs=1e-12)
    expected = np.array(
        [
            [1.0030868176, 0.8514085139, 0.4924130394, 0.2871144051],
            [0.8514085139, 1.3137347964, 0.6284925591, 0.3045330314],
            [0.4924130394, 0.6284925591, 1.2755484043, 0.8035614267],
            [0.2871144051, 0.3045330314, 0.8035614267, 1.2100411168],
        ]
    )
    np.testing.assert_allclose(cov, expected, atol=1e-8)


def test_equal_weight() -> None:
    m = np.random.RandomState(0).randn(40, 3) * 0.01
    res = optimizer.optimize(m, "equal_weight", ConstraintSpec(), ppy=12)
    assert res.weights == pytest.approx([1 / 3] * 3)
    assert sum(res.weights) + res.cash_weight == pytest.approx(1.0)


def test_min_variance_uncorrelated_prefers_low_vol() -> None:
    # Asset 0 low vol, asset 1 high vol, independent -> min var tilts to 0.
    rng = np.random.RandomState(1)
    a = rng.randn(200) * 0.01
    b = rng.randn(200) * 0.05
    m = np.column_stack([a, b])
    res = optimizer.optimize(m, "minimum_variance", ConstraintSpec(), ppy=12)
    assert res.weights[0] > res.weights[1]
    assert abs(sum(res.weights) + res.cash_weight - 1) < 1e-6
    assert res.in_sample_volatility >= 0


def test_max_sharpe_requires_expected_returns() -> None:
    m = np.random.RandomState(0).randn(30, 2) * 0.01
    with pytest.raises(AppError) as e:
        optimizer.optimize(m, "maximum_sharpe", ConstraintSpec(), ppy=12)
    assert e.value.code == ErrorCode.INVALID_INPUT
    res = optimizer.optimize(
        m, "maximum_sharpe", ConstraintSpec(), expected_returns=np.array([0.02, 0.01]), ppy=12
    )
    assert abs(sum(res.weights) + res.cash_weight - 1) < 1e-6


def test_infeasible_constraints() -> None:
    m = np.random.RandomState(0).randn(30, 2) * 0.01
    spec = ConstraintSpec(min_weight=0.9, max_weight=1.0)
    with pytest.raises(AppError) as e:
        optimizer.optimize(m, "minimum_variance", spec, ppy=12)
    assert e.value.code == ErrorCode.INFEASIBLE_CONSTRAINTS


def test_weight_bounds_honored() -> None:
    rng = np.random.RandomState(2)
    m = np.column_stack([rng.randn(100) * 0.01, rng.randn(100) * 0.05])
    spec = ConstraintSpec(asset_max={0: 0.3})
    res = optimizer.optimize(m, "minimum_variance", spec, ppy=12)
    assert res.weights[0] <= 0.3 + 1e-6


def test_turnover_constraint() -> None:
    rng = np.random.RandomState(3)
    m = np.column_stack([rng.randn(100) * 0.01, rng.randn(100) * 0.05])
    spec = ConstraintSpec(max_turnover=0.1, current_weights=np.array([0.5, 0.5]))
    res = optimizer.optimize(m, "minimum_variance", spec, ppy=12)
    turnover = sum(abs(w - c) for w, c in zip(res.weights, [0.5, 0.5], strict=True)) / 2
    assert turnover <= 0.1 + 1e-6


def test_psd_rejected() -> None:
    # Perfectly collinear series -> singular but still PSD (eig 0); craft
    # a non-PSD matrix by feeding inconsistent data via direct call:
    bad = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalue -1
    with pytest.raises(AppError):
        optimizer.check_psd(bad)


def test_risk_parity_runs() -> None:
    rng = np.random.RandomState(4)
    m = np.column_stack([rng.randn(150) * 0.01, rng.randn(150) * 0.03])
    res = optimizer.optimize(m, "risk_parity", ConstraintSpec(), ppy=12)
    assert abs(sum(res.weights) + res.cash_weight - 1) < 1e-6
    # risk contributions roughly balanced
    total = sum(res.risk_contributions)
    assert total == pytest.approx(res.in_sample_volatility / np.sqrt(12), rel=0.05)
