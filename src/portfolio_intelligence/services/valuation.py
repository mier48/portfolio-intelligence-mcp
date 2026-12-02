"""DCF valuation on FCFF with Gordon terminal value.

``cash_flow_type`` must be ``"fcff"``; FCFE is rejected because it must not
be mixed with WACC. Terminal value requires ``discount_rate > terminal_growth``.
With ``mid_year_convention`` both the forecast flows and the terminal value
are discounted half a period earlier (terminal at n - 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode
from portfolio_intelligence.models.domain import CashFlowForecast

WACC_OFFSETS = (-0.01, -0.005, 0.0, 0.005, 0.01)
GROWTH_OFFSETS = (-0.005, 0.0, 0.005)


@dataclass
class DcfResult:
    enterprise_value: float
    equity_value: float
    value_per_share: float | None
    pv_forecasts: float
    pv_terminal: float
    terminal_value: float
    sensitivity: list[dict[str, float | str | None]] = field(default_factory=list)


def _dcf(
    flows: list[float],
    wacc: float,
    growth: float,
    mid_year: bool,
) -> tuple[float, float, float] | None:
    if growth >= wacc:
        return None
    n = len(flows)
    shift = 0.5 if mid_year else 0.0
    pv_f = sum(f / (1 + wacc) ** (i + 1 - shift) for i, f in enumerate(flows))
    tv = flows[-1] * (1 + growth) / (wacc - growth)
    pv_t = tv / (1 + wacc) ** (n - shift)
    return pv_f + pv_t, pv_f, tv


def calculate_intrinsic_value(
    cash_flow_forecasts: list[CashFlowForecast],
    discount_rate: float,
    terminal_growth: float,
    net_debt: Decimal,
    diluted_shares: Decimal,
    cash_flow_type: str = "fcff",
    mid_year_convention: bool = False,
) -> DcfResult:
    if cash_flow_type != "fcff":
        raise AppError(
            ErrorCode.INVALID_INPUT,
            f"cash_flow_type='{cash_flow_type}' is not supported: FCFE flows must "
            "not be discounted with WACC; supply FCFF forecasts",
        )
    if not cash_flow_forecasts:
        raise AppError(ErrorCode.INVALID_INPUT, "cash_flow_forecasts cannot be empty")
    if not 0 < discount_rate < 1:
        raise AppError(ErrorCode.INVALID_INPUT, "discount_rate must be within (0, 1)")
    if terminal_growth >= discount_rate:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            "terminal_growth must be strictly below discount_rate",
        )
    if diluted_shares <= 0:
        raise AppError(ErrorCode.INVALID_INPUT, "diluted_shares must be positive")
    # Negative net_debt represents a net-cash position and is accepted.

    flows = [float(f.fcff) for f in sorted(cash_flow_forecasts, key=lambda f: f.period)]
    res = _dcf(flows, discount_rate, terminal_growth, mid_year_convention)
    assert res is not None  # growth < wacc enforced above
    ev, pv_f, tv = res
    equity = ev - float(net_debt)
    per_share = equity / float(diluted_shares)

    sensitivity: list[dict[str, float | str | None]] = []
    for dw in WACC_OFFSETS:
        wacc = discount_rate + dw
        for dg in GROWTH_OFFSETS:
            g = terminal_growth + dg
            if wacc <= 0 or g >= wacc:
                sensitivity.append(
                    {
                        "discount_rate": wacc,
                        "terminal_growth": g,
                        "equity_value": None,
                        "value_per_share": None,
                        "reason": "invalid: growth >= discount_rate or non-positive rate",
                    }
                )
                continue
            r = _dcf(flows, wacc, g, mid_year_convention)
            if r is None:
                sensitivity.append(
                    {
                        "discount_rate": wacc,
                        "terminal_growth": g,
                        "equity_value": None,
                        "value_per_share": None,
                        "reason": "invalid cell",
                    }
                )
                continue
            eq = r[0] - float(net_debt)
            sensitivity.append(
                {
                    "discount_rate": wacc,
                    "terminal_growth": g,
                    "equity_value": eq,
                    "value_per_share": eq / float(diluted_shares),
                    "reason": None,
                }
            )

    return DcfResult(
        enterprise_value=ev,
        equity_value=equity,
        value_per_share=per_share,
        pv_forecasts=pv_f,
        pv_terminal=ev - pv_f,
        terminal_value=tv,
        sensitivity=sensitivity,
    )
