from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.services import risk


def _dates(n: int) -> list[date]:
    return [date(2024, 1, 1) + timedelta(days=i) for i in range(n)]


def test_compute_risk_matches_numpy() -> None:
    ra = [0.01, 0.02, -0.01, 0.03, -0.005, 0.012, 0.0, 0.008]
    rb = [0.005, -0.01, 0.02, 0.01, 0.0, -0.002, 0.015, 0.004]
    matrix = np.array([ra, rb]).T
    w = [0.6, 0.4]
    ppy = 252
    res = risk.compute_risk(matrix, _dates(len(ra)), w, ppy, risk_free_rate=0.02)

    r = matrix @ np.array(w)
    assert res.annualized_volatility == pytest.approx(float(np.std(r, ddof=1) * np.sqrt(ppy)))
    growth = float(np.prod(1 + r))
    assert res.annualized_return == pytest.approx(growth ** (ppy / len(r)) - 1)
    rf_p = (1.02) ** (1 / ppy) - 1
    assert res.sharpe_ratio == pytest.approx((r.mean() - rf_p) / np.std(r, ddof=1) * np.sqrt(ppy))
    # VaR / ES on losses with linear interpolation
    losses = -r
    var = float(np.quantile(losses, 0.95, method="linear"))
    assert res.var == pytest.approx(var)
    tail = losses[losses >= var]
    assert res.expected_shortfall == pytest.approx(float(np.mean(tail)))
    assert res.tail_observations == tail.size
    assert "SMALL_TAIL_SAMPLE" in " ".join(res.warnings)


def test_max_drawdown_dates() -> None:
    r = np.array([0.10, -0.20, 0.05, 0.05])
    mdd, peak, trough = risk.max_drawdown(r, _dates(4))
    # wealth: 1.1, 0.88, 0.924, 0.9702 -> mdd = 1-0.88/1.1 = 0.2
    assert mdd == pytest.approx(0.2)
    assert peak == date(2024, 1, 1)
    assert trough == date(2024, 1, 2)


def test_sharpe_null_without_rf() -> None:
    matrix = np.array([[0.01], [0.02], [0.0]])
    res = risk.compute_risk(matrix, _dates(3), [1.0], 12)
    assert res.sharpe_ratio is None
    assert res.sharpe_reason is not None


def test_beta_and_tracking_error() -> None:
    market = [0.01, -0.02, 0.03, 0.0, 0.01, -0.01]
    asset = [2 * m + 0.001 for m in market]
    matrix = np.array([[a] for a in asset])
    b = np.array(market)
    res = risk.compute_risk(matrix, _dates(6), [1.0], 252, benchmark_returns=b)
    assert res.beta == pytest.approx(2.0)
    # active returns = r - b = market + 0.001 -> TE = std(market)*sqrt(252)
    assert res.tracking_error == pytest.approx(float(np.std(market, ddof=1) * np.sqrt(252)))


def test_weights_validation() -> None:
    with pytest.raises(AppError) as e:
        risk.validate_weights([0.5, 0.4], ["a", "b"], 0.0)
    assert e.value.code == ErrorCode.INVALID_INPUT
    risk.validate_weights([0.5, 0.4], ["a", "b"], 0.1)
    with pytest.raises(AppError):
        risk.validate_weights([0.5, -0.1], ["a", "b"], 0.6)


def test_confidence_bounds() -> None:
    matrix = np.array([[0.01], [0.02], [0.0]])
    with pytest.raises(AppError):
        risk.compute_risk(matrix, _dates(3), [1.0], 12, confidence_level=0.5)
