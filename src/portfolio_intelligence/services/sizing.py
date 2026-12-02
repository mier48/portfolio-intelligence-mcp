"""Position sizing engine (long-only, no leverage), spec section 4.4."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.models.domain import FeeModel


@dataclass
class SizingResult:
    quantity: Decimal
    lots: int
    lot_size: Decimal
    notional_base: Decimal
    estimated_loss_at_stop: Decimal
    estimated_loss_including_costs: Decimal
    risk_budget_base: Decimal
    estimated_total_fees: Decimal
    position_weight: float | None
    binding_constraint: str | None
    zero_reason: str | None
    warnings: list[str] = field(default_factory=list)


def calculate_position_size(
    *,
    capital: Decimal,
    risk_budget_pct: float,
    entry_price: Decimal,
    stop_price: Decimal,
    fx_to_base: Decimal,
    fees: FeeModel | None = None,
    lot_size: Decimal = Decimal("1"),
    max_position_weight: float | None = None,
    slippage_per_unit: Decimal | None = None,
) -> SizingResult:
    """Maximum whole lots satisfying risk budget, cash and weight cap."""
    if capital <= 0:
        raise AppError(ErrorCode.INVALID_INPUT, "capital must be positive")
    if not 0 < risk_budget_pct <= 1:
        raise AppError(ErrorCode.INVALID_INPUT, "risk_budget_pct must be within (0, 1]")
    if entry_price <= 0:
        raise AppError(ErrorCode.INVALID_INPUT, "entry_price must be positive")
    if stop_price >= entry_price:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            "stop_price must be below entry_price for long positions",
        )
    if stop_price < 0:
        raise AppError(ErrorCode.INVALID_INPUT, "stop_price cannot be negative")
    if fx_to_base <= 0:
        raise AppError(ErrorCode.INVALID_INPUT, "fx_to_base must be positive")
    if lot_size <= 0:
        raise AppError(ErrorCode.INVALID_INPUT, "lot_size must be positive")
    if max_position_weight is not None and not 0 < max_position_weight <= 1:
        raise AppError(ErrorCode.INVALID_INPUT, "max_position_weight must be within (0, 1]")
    if slippage_per_unit is not None and slippage_per_unit < 0:
        raise AppError(ErrorCode.INVALID_INPUT, "slippage_per_unit cannot be negative")

    warnings = ["STOP_NOT_GUARANTEED"]
    if fees is None:
        warnings.append("FEES_NOT_INCLUDED")
        fee_fixed = Decimal("0")
        fee_pct = Decimal("0")
    else:
        fee_fixed = fees.fixed
        fee_pct = Decimal(str(fees.pct))

    risk_budget = capital * Decimal(str(risk_budget_pct))
    # Risk per unit in base currency: price distance plus optional per-unit slippage.
    per_unit = (entry_price - stop_price + (slippage_per_unit or Decimal("0"))) * fx_to_base
    unit_notional = entry_price * fx_to_base

    def round_trip_fees(quantity: Decimal) -> Decimal:
        # Fixed fee charged on entry and exit; proportional fee on both legs.
        return fee_fixed * 2 + fee_pct * unit_notional * quantity * 2

    def fits(quantity: Decimal) -> tuple[bool, str | None]:
        if quantity * unit_notional + fee_fixed + fee_pct * unit_notional * quantity > capital:
            return False, "capital"
        if quantity * per_unit + round_trip_fees(quantity) > risk_budget:
            return False, "risk_budget"
        if (
            max_position_weight is not None
            and quantity * unit_notional > Decimal(str(max_position_weight)) * capital
        ):
            return False, "max_position_weight"
        return True, None

    # Closed-form bounds per constraint, then take the binding minimum.
    candidates: list[tuple[Decimal, str]] = []
    # Cash: q * notional * (1 + pct) + fixed <= capital
    denom = unit_notional * (1 + fee_pct)
    if denom > 0:
        candidates.append(((capital - fee_fixed) / denom, "capital"))
    # Risk: q * (per_unit + 2*pct*notional) + 2*fixed <= budget
    rdenom = per_unit + 2 * fee_pct * unit_notional
    if rdenom > 0:
        candidates.append(((risk_budget - fee_fixed * 2) / rdenom, "risk_budget"))
    if max_position_weight is not None:
        candidates.append(
            (
                Decimal(str(max_position_weight)) * capital / unit_notional,
                "max_position_weight",
            )
        )

    max_qty, binding = min(candidates, key=lambda c: c[0])
    if max_qty < 0:
        max_qty = Decimal("0")
    # Floor to lot multiples.
    lots = int((max_qty / lot_size).to_integral_value(rounding=ROUND_FLOOR))
    quantity = lot_size * lots
    # Verify (paranoia against float fuzz); shrink until all constraints hold.
    while quantity > 0:
        ok, binding_reason = fits(quantity)
        if ok:
            binding = binding or binding_reason
            break
        lots -= 1
        quantity = lot_size * lots
    else:
        binding = binding

    if quantity <= 0:
        reason = (
            f"No whole lot satisfies the binding constraint ({binding}); "
            "increase capital, widen the risk budget or relax limits"
        )
        return SizingResult(
            quantity=Decimal("0"),
            lots=0,
            lot_size=lot_size,
            notional_base=Decimal("0"),
            estimated_loss_at_stop=Decimal("0"),
            estimated_loss_including_costs=Decimal("0"),
            risk_budget_base=risk_budget,
            estimated_total_fees=Decimal("0"),
            position_weight=0.0,
            binding_constraint=binding,
            zero_reason=reason,
            warnings=warnings,
        )

    notional = quantity * unit_notional
    return SizingResult(
        quantity=quantity,
        lots=lots,
        lot_size=lot_size,
        notional_base=notional,
        estimated_loss_at_stop=quantity * (entry_price - stop_price) * fx_to_base,
        estimated_loss_including_costs=(quantity * per_unit + round_trip_fees(quantity)),
        risk_budget_base=risk_budget,
        estimated_total_fees=round_trip_fees(quantity),
        position_weight=float(notional / capital),
        binding_constraint=binding,
        zero_reason=None,
        warnings=warnings,
    )
