from __future__ import annotations

import numpy as np
import pytest

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.services import monte_carlo


def _matrix() -> np.ndarray:
    rng = np.random.RandomState(7)
    return np.column_stack([rng.randn(120) * 0.01, rng.randn(120) * 0.02])


def test_reproducibility() -> None:
    m = _matrix()
    w = np.array([0.5, 0.5])
    r1 = monte_carlo.run_monte_carlo(m, w, 1000.0, 12, 500, seed=42, frequency="monthly")
    r2 = monte_carlo.run_monte_carlo(m, w, 1000.0, 12, 500, seed=42, frequency="monthly")
    assert r1.final_value_percentiles == r2.final_value_percentiles
    assert r1.max_drawdown_percentiles == r2.max_drawdown_percentiles
    r3 = monte_carlo.run_monte_carlo(m, w, 1000.0, 12, 500, seed=43, frequency="monthly")
    assert r3.final_value_percentiles != r1.final_value_percentiles


def test_step_convention() -> None:
    m = _matrix()
    res = monte_carlo.run_monte_carlo(
        m, np.array([1.0, 0.0]), 100.0, 12, 10, seed=1, frequency="daily"
    )
    assert res.steps == 12 * 21


def test_block_bootstrap() -> None:
    m = _matrix()
    res = monte_carlo.run_monte_carlo(
        m,
        np.array([0.5, 0.5]),
        100.0,
        6,
        50,
        seed=1,
        frequency="monthly",
        method="block_bootstrap",
        block_size=6,
    )
    assert res.steps == 6
    assert set(res.final_value_percentiles) == {"5", "10", "25", "50", "75", "90", "95"}


def test_budget_limit() -> None:
    m = _matrix()
    with pytest.raises(AppError) as e:
        monte_carlo.run_monte_carlo(
            m, np.array([0.5, 0.5]), 100.0, 12, 100, seed=1, frequency="daily", max_steps=100
        )
    assert e.value.code == ErrorCode.COMPUTATION_LIMIT
