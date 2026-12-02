"""Investor-profile validation: missing fields, inconsistencies, constraints.

This is a consistency check, not a MiFID suitability assessment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from portfolio_intelligence.models.domain import InvestorProfile

# Heuristic capacity-to-drawdown caps used only to *suggest* a constraint.
CAPACITY_DRAWDOWN_CAP = {"low": 0.10, "medium": 0.25, "high": 0.50}
_SHORT_HORIZON_MONTHS = 12


@dataclass
class ProfileValidationResult:
    missing_fields: list[str]
    inconsistencies: list[str]
    applicable_constraints: dict[str, float | None]
    disclaimers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_profile(profile: InvestorProfile) -> ProfileValidationResult:
    missing: list[str] = []
    inconsistencies: list[str] = []
    warnings: list[str] = []

    for name in (
        "base_currency",
        "investable_capital",
        "horizon_months",
        "risk_tolerance",
        "risk_capacity",
        "max_acceptable_drawdown",
        "liquidity_needs",
        "investment_objective",
    ):
        if getattr(profile, name) is None:
            missing.append(name)

    if (
        profile.liquidity_needs is not None
        and profile.investable_capital is not None
        and profile.liquidity_needs > profile.investable_capital
    ):
        inconsistencies.append(
            "liquidity_needs exceeds investable_capital: the stated liquidity "
            "requirement cannot be funded from the declared capital"
        )

    if (
        profile.horizon_months is not None
        and profile.investment_objective in ("growth", "aggressive_growth")
        and profile.horizon_months < _SHORT_HORIZON_MONTHS
    ):
        inconsistencies.append(
            f"horizon_months={profile.horizon_months} is short for objective "
            f"'{profile.investment_objective}': growth objectives normally require "
            "a longer horizon"
        )

    if profile.risk_tolerance == "high" and profile.risk_capacity == "low":
        inconsistencies.append(
            "risk_tolerance=high but risk_capacity=low: economic capacity "
            "governs; treat the effective risk level as low"
        )
        warnings.append("CAPACITY_GOVERNS: risk_capacity overrides subjective tolerance")

    applicable: dict[str, float | None] = {}
    cap = (
        CAPACITY_DRAWDOWN_CAP[profile.risk_capacity] if profile.risk_capacity is not None else None
    )
    if profile.max_acceptable_drawdown is not None or cap is not None:
        candidates = [v for v in (profile.max_acceptable_drawdown, cap) if v is not None]
        applicable["suggested_max_drawdown_cap"] = min(candidates)
    if profile.liquidity_needs is not None and profile.investable_capital:
        applicable["suggested_min_cash_weight"] = float(
            profile.liquidity_needs / profile.investable_capital
        )
    if profile.constraints is not None:
        if profile.constraints.max_weight < 1:
            applicable["max_weight"] = profile.constraints.max_weight
        applicable["min_cash_weight"] = profile.constraints.min_cash_weight

    return ProfileValidationResult(
        missing_fields=missing,
        inconsistencies=inconsistencies,
        applicable_constraints=applicable,
        disclaimers=[
            "This is a consistency check of declared inputs, not a MiFID "
            "suitability assessment; consult a regulated adviser for personal "
            "recommendations."
        ],
        warnings=warnings,
    )
