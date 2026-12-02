from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.models.domain import CashFlowForecast
from portfolio_intelligence.services.valuation import calculate_intrinsic_value


def test_closed_form() -> None:
    # single flow 110, wacc 10%, g 2% -> pv = 110/1.1 = 100;
    # tv = 110*1.02/0.08 = 1402.5; pv_tv = 1402.5/1.1 = 1275; EV = 1375
    res = calculate_intrinsic_value(
        [CashFlowForecast(period=1, fcff=Decimal("110"))],
        0.10,
        0.02,
        Decimal("375"),
        Decimal("100"),
    )
    assert res.pv_forecasts == pytest.approx(100.0)
    assert res.terminal_value == pytest.approx(1402.5)
    assert res.pv_terminal == pytest.approx(1275.0)
    assert res.enterprise_value == pytest.approx(1375.0)
    assert res.equity_value == pytest.approx(1000.0)
    assert res.value_per_share == pytest.approx(10.0)


def test_growth_above_rate_rejected() -> None:
    with pytest.raises(AppError) as e:
        calculate_intrinsic_value(
            [CashFlowForecast(period=1, fcff=Decimal("1"))], 0.05, 0.05, Decimal("0"), Decimal("1")
        )
    assert e.value.code == ErrorCode.INVALID_INPUT


def test_fcfe_rejected() -> None:
    with pytest.raises(AppError) as e:
        calculate_intrinsic_value(
            [CashFlowForecast(period=1, fcff=Decimal("1"))],
            0.10,
            0.02,
            Decimal("0"),
            Decimal("1"),
            cash_flow_type="fcfe",
        )
    assert e.value.code == ErrorCode.INVALID_INPUT
    assert "FCFE" in e.value.message


def test_sensitivity_invalid_cells() -> None:
    res = calculate_intrinsic_value(
        [CashFlowForecast(period=1, fcff=Decimal("110"))], 0.10, 0.02, Decimal("0"), Decimal("100")
    )
    assert len(res.sensitivity) == 5 * 3
    # all cells valid here (g+0.5pp=0.025 < wacc-1pp=0.09)
    assert all(c["equity_value"] is not None for c in res.sensitivity)
    # A tighter growth/rate gap forces invalid cells:
    res2 = calculate_intrinsic_value(
        [CashFlowForecast(period=1, fcff=Decimal("110"))], 0.03, 0.029, Decimal("0"), Decimal("100")
    )
    assert any(c["equity_value"] is None for c in res2.sensitivity)
