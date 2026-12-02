from __future__ import annotations

from decimal import Decimal

import pytest

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.models.domain import FeeModel
from portfolio_intelligence.services.sizing import calculate_position_size


def test_spec_example() -> None:
    res = calculate_position_size(
        capital=Decimal("5000"),
        risk_budget_pct=0.01,
        entry_price=Decimal("100"),
        stop_price=Decimal("95"),
        fx_to_base=Decimal("1"),
        lot_size=Decimal("1"),
        max_position_weight=0.20,
    )
    assert res.quantity == Decimal("10")
    assert res.notional_base == Decimal("1000")
    assert res.estimated_loss_at_stop == Decimal("50")
    assert res.risk_budget_base == Decimal("50.00")
    assert res.position_weight == pytest.approx(0.20)
    assert res.binding_constraint == "risk_budget"
    assert "STOP_NOT_GUARANTEED" in res.warnings
    assert "FEES_NOT_INCLUDED" in res.warnings


def test_weight_constraint_binds() -> None:
    res = calculate_position_size(
        capital=Decimal("5000"),
        risk_budget_pct=0.5,  # loose risk budget
        entry_price=Decimal("100"),
        stop_price=Decimal("95"),
        fx_to_base=Decimal("1"),
        max_position_weight=0.10,
    )
    assert res.notional_base == Decimal("500")
    assert res.quantity == Decimal("5")
    assert res.binding_constraint == "max_position_weight"


def test_lot_rounding() -> None:
    res = calculate_position_size(
        capital=Decimal("5000"),
        risk_budget_pct=0.01,
        entry_price=Decimal("100"),
        stop_price=Decimal("95"),
        fx_to_base=Decimal("1"),
        lot_size=Decimal("3"),
        max_position_weight=0.20,
    )
    assert res.quantity == Decimal("9")  # floor(10/3)*3
    assert res.lots == 3


def test_fees_reduce_size_and_warn_absent() -> None:
    fees = FeeModel(fixed=Decimal("5"), pct=0.001)
    res = calculate_position_size(
        capital=Decimal("5000"),
        risk_budget_pct=0.01,
        entry_price=Decimal("100"),
        stop_price=Decimal("95"),
        fx_to_base=Decimal("1"),
        fees=fees,
        max_position_weight=0.20,
    )
    # risk: q*5 + 10 + 0.2*q <= 50 -> q <= 7.69 -> 7
    assert res.quantity == Decimal("7")
    assert "FEES_NOT_INCLUDED" not in res.warnings
    assert res.estimated_total_fees > 0


def test_zero_lot_reason() -> None:
    res = calculate_position_size(
        capital=Decimal("100"),
        risk_budget_pct=0.01,
        entry_price=Decimal("500"),
        stop_price=Decimal("495"),
        fx_to_base=Decimal("1"),
    )
    assert res.quantity == Decimal("0")
    assert res.zero_reason is not None


def test_rejects() -> None:
    with pytest.raises(AppError) as e:
        calculate_position_size(
            capital=Decimal("1000"),
            risk_budget_pct=0.01,
            entry_price=Decimal("100"),
            stop_price=Decimal("100"),
            fx_to_base=Decimal("1"),
        )
    assert e.value.code == ErrorCode.INVALID_INPUT
    with pytest.raises(AppError):
        calculate_position_size(
            capital=Decimal("1000"),
            risk_budget_pct=0.01,
            entry_price=Decimal("100"),
            stop_price=Decimal("95"),
            fx_to_base=Decimal("0"),
        )


def test_fx_conversion() -> None:
    res = calculate_position_size(
        capital=Decimal("5000"),
        risk_budget_pct=0.01,
        entry_price=Decimal("100"),
        stop_price=Decimal("95"),
        fx_to_base=Decimal("0.9"),
        max_position_weight=0.20,
    )
    # per-unit risk 4.5 -> q <= 11.1; weight cap 1000/90=11.1 -> 11
    assert res.quantity == Decimal("11")
    assert res.notional_base == Decimal("990.0")
