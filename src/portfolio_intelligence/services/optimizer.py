"""Allocation optimizer: SLSQP objectives over a regularized covariance.

- Covariance: sample (ddof=1) or Ledoit-Wolf shrinkage toward a scaled
  identity, implemented directly in numpy.
- A PSD check on eigenvalues precedes optimization.
- Feasibility is pre-checked with ``scipy.optimize.linprog`` over the linear
  constraints (bounds, sum=1, group limits, L1 turnover linearized with
  auxiliary variables). An infeasible LP yields INFEASIBLE_CONSTRAINTS.
- After SLSQP, constraints are re-verified; a failed solve is never replaced
  by arbitrary weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linprog, minimize

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode

PSD_TOLERANCE = -1e-10
CONSTRAINT_TOLERANCE = 1e-6


def ledoit_wolf_covariance(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage toward scaled identity.

    returns: (n_obs, n_assets) matrix. Returns (shrunk covariance, shrinkage).
    Implements the estimator of Ledoit & Wolf (2004) as in sklearn's
    ``ledoit_wolf`` (empirical covariance with 1/n).
    """
    n, p = returns.shape
    if n < 2:
        raise AppError(ErrorCode.INSUFFICIENT_DATA, "Need at least 2 observations for covariance")
    x = returns - returns.mean(axis=0)
    emp_cov = (x.T @ x) / n
    mu = float(np.trace(emp_cov) / p)
    delta2 = float(np.sum((emp_cov - mu * np.eye(p)) ** 2) / p)
    # beta: average squared distance of per-sample cross-products to emp_cov
    x2 = x[:, :, None] * x[:, None, :]  # (n, p, p)
    beta2 = float(np.sum((x2 - emp_cov) ** 2) / (n * n * p))
    shrinkage = min(beta2 / delta2, 1.0) if delta2 > 0 else 0.0
    shrunk = (1.0 - shrinkage) * emp_cov + shrinkage * mu * np.eye(p)
    return shrunk, shrinkage


def sample_covariance(returns: np.ndarray) -> np.ndarray:
    if returns.shape[0] < 2:
        raise AppError(ErrorCode.INSUFFICIENT_DATA, "Need at least 2 observations for covariance")
    return np.asarray(np.cov(returns, rowvar=False, ddof=1), dtype=np.float64)


def check_psd(cov: np.ndarray) -> None:
    eigvals = np.linalg.eigvalsh(cov)
    if float(eigvals.min()) < PSD_TOLERANCE:
        raise AppError(
            ErrorCode.INVALID_INPUT,
            f"Covariance matrix is not PSD (min eigenvalue {float(eigvals.min()):.3e}); "
            "use covariance_method='ledoit_wolf' shrinkage",
            details={"min_eigenvalue": float(eigvals.min())},
        )


@dataclass
class ConstraintSpec:
    min_weight: float = 0.0
    max_weight: float = 1.0
    asset_min: dict[int, float] = field(default_factory=dict)
    asset_max: dict[int, float] = field(default_factory=dict)
    group_limits: list[tuple[list[int], float, float]] = field(default_factory=list)
    min_cash_weight: float = 0.0
    max_turnover: float | None = None
    current_weights: np.ndarray | None = None


def _linear_constraints(spec: ConstraintSpec, n: int) -> tuple[Any, Any, Any]:
    """Build linprog A_ub/b_ub and bounds for feasibility check.

    With turnover, variables are [w_1..w_n, d_1..d_n], d_i >= |w_i - w0_i|.
    """
    use_turnover = spec.max_turnover is not None and spec.current_weights is not None
    m = 2 * n if use_turnover else n

    bounds = []
    for i in range(n):
        lo = max(spec.min_weight, spec.asset_min.get(i, 0.0))
        hi = min(spec.max_weight, spec.asset_max.get(i, 1.0))
        if lo > hi + CONSTRAINT_TOLERANCE:
            raise AppError(
                ErrorCode.INFEASIBLE_CONSTRAINTS,
                f"min_weight > max_weight for asset index {i}",
            )
        bounds.append((lo, hi))
    if use_turnover:
        bounds.extend([(0.0, None)] * n)

    a_ub: list[list[float]] = []
    b_ub: list[float] = []
    a_eq: list[list[float]] = []
    b_eq: list[float] = []

    # Invested weights plus cash equal 1; cash is fixed at min_cash_weight
    # (fully invested otherwise) -> sum(w) == 1 - min_cash_weight.
    row = [1.0] * n + [0.0] * (m - n)
    a_eq.append(row)
    b_eq.append(1.0 - spec.min_cash_weight)

    for indices, lo, hi in spec.group_limits:
        grow = [0.0] * m
        for i in indices:
            grow[i] = 1.0
        a_ub.append(grow)
        b_ub.append(hi)
        a_ub.append([-v for v in grow])
        b_ub.append(-lo)

    if use_turnover:
        w0 = np.asarray(spec.current_weights, dtype=np.float64)
        for i in range(n):
            r1 = [0.0] * m
            r1[i] = 1.0
            r1[n + i] = -1.0
            a_ub.append(r1)
            b_ub.append(float(w0[i]))
            r2 = [0.0] * m
            r2[i] = -1.0
            r2[n + i] = -1.0
            a_ub.append(r2)
            b_ub.append(-float(w0[i]))
        r3 = [0.0] * m
        for i in range(n):
            r3[n + i] = 1.0
        a_ub.append(r3)
        # one-way turnover: sum |w-w0| / 2 <= max_turnover -> sum d <= 2T
        assert spec.max_turnover is not None  # implied by use_turnover
        b_ub.append(2.0 * spec.max_turnover)

    c = [0.0] * m
    res = linprog(
        c,
        A_ub=np.array(a_ub) if a_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(a_eq) if a_eq else None,
        b_eq=np.array(b_eq) if b_eq else None,
        bounds=bounds,
        method="highs",
    )
    return res, bounds, use_turnover


def check_feasibility(spec: ConstraintSpec, n: int) -> None:
    res, _, _ = _linear_constraints(spec, n)
    if not res.success:
        raise AppError(
            ErrorCode.INFEASIBLE_CONSTRAINTS,
            "Constraint set is infeasible (linear pre-check failed)",
            details={"solver_status": res.message},
        )
    invested = float(np.sum(res.x[:n])) if res.x is not None else 0.0
    _ = invested


@dataclass
class OptimizeResult:
    weights: list[float]
    cash_weight: float
    in_sample_volatility: float
    in_sample_return: float
    in_sample_sharpe: float | None
    risk_contributions: list[float]
    hhi: float
    effective_n: float
    solver_status: str
    solver_iterations: int
    shrinkage: float | None
    warnings: list[str] = field(default_factory=list)


def _verify_solution(w: np.ndarray, spec: ConstraintSpec, n: int) -> None:
    if np.any(w < -CONSTRAINT_TOLERANCE):
        raise AppError(ErrorCode.INFEASIBLE_CONSTRAINTS, "Solver returned negative weights")
    for i in range(n):
        lo = max(spec.min_weight, spec.asset_min.get(i, 0.0)) - CONSTRAINT_TOLERANCE
        hi = min(spec.max_weight, spec.asset_max.get(i, 1.0)) + CONSTRAINT_TOLERANCE
        if w[i] < lo or w[i] > hi:
            raise AppError(
                ErrorCode.INFEASIBLE_CONSTRAINTS,
                f"Solver violated weight bounds on asset {i}",
            )
    for indices, lo, hi in spec.group_limits:
        gsum = float(np.sum(w[indices])) if indices else 0.0
        if gsum < lo - CONSTRAINT_TOLERANCE or gsum > hi + CONSTRAINT_TOLERANCE:
            raise AppError(ErrorCode.INFEASIBLE_CONSTRAINTS, "Solver violated a group limit")
    if spec.max_turnover is not None and spec.current_weights is not None:
        turnover = float(np.sum(np.abs(w - spec.current_weights)) / 2.0)
        if turnover > spec.max_turnover + CONSTRAINT_TOLERANCE:
            raise AppError(
                ErrorCode.INFEASIBLE_CONSTRAINTS,
                "Solver violated the turnover constraint",
            )


def optimize(
    matrix: np.ndarray,
    objective: str,
    spec: ConstraintSpec,
    *,
    expected_returns: np.ndarray | None = None,
    risk_free_rate_periodic: float = 0.0,
    covariance_method: str = "sample",
    ppy: int = 252,
) -> OptimizeResult:
    """Optimize weights over the aligned return matrix."""
    n = matrix.shape[1]
    if n == 0:
        raise AppError(ErrorCode.INVALID_INPUT, "No assets supplied")

    if covariance_method == "ledoit_wolf":
        cov, shrinkage = ledoit_wolf_covariance(matrix)
    elif covariance_method == "sample":
        cov, shrinkage = sample_covariance(matrix), None
    else:
        raise AppError(ErrorCode.INVALID_INPUT, f"Unknown covariance_method {covariance_method!r}")
    check_psd(cov)

    if objective == "maximum_sharpe":
        if expected_returns is None:
            raise AppError(
                ErrorCode.INVALID_INPUT,
                "objective='maximum_sharpe' requires an explicit expected_returns map; "
                "historical means are not used as an estimate by default",
            )
        mu = np.asarray(expected_returns, dtype=np.float64)
    else:
        mu = matrix.mean(axis=0)

    check_feasibility(spec, n)

    w0 = (
        np.asarray(spec.current_weights, dtype=np.float64)
        if spec.current_weights is not None
        else np.full(n, (1.0 - spec.min_cash_weight) / n)
    )
    w0 = np.clip(w0, 0.0, 1.0)

    if objective == "equal_weight":
        w = np.full(n, (1.0 - spec.min_cash_weight) / n)
        _verify_solution(w, spec, n)
        return _result(
            w,
            cov,
            mu,
            matrix,
            spec,
            ppy,
            risk_free_rate_periodic,
            "equal_weight (no solver)",
            0,
            shrinkage,
        )

    if objective == "minimum_variance":

        def obj(w: np.ndarray) -> float:
            return float(w @ cov @ w)

        def grad(w: np.ndarray) -> np.ndarray:
            return 2.0 * cov @ w

    elif objective == "maximum_sharpe":

        def obj(w: np.ndarray) -> float:
            vol = float(np.sqrt(max(w @ cov @ w, 1e-18)))
            return -float((w @ mu - risk_free_rate_periodic) / vol)

        def grad(w: np.ndarray) -> np.ndarray:
            vol = float(np.sqrt(max(w @ cov @ w, 1e-18)))
            excess = float(w @ mu - risk_free_rate_periodic)
            return -(mu - excess * (cov @ w) / (vol * vol)) / vol

    elif objective == "risk_parity":

        def obj(w: np.ndarray) -> float:
            vol = float(np.sqrt(max(w @ cov @ w, 1e-18)))
            rc = w * (cov @ w) / vol
            target = vol / n
            return float(np.sum((rc - target) ** 2))

        def grad(w: np.ndarray) -> np.ndarray:
            vol = float(np.sqrt(max(w @ cov @ w, 1e-18)))
            mrc = cov @ w
            rc = w * mrc / vol
            target = vol / n
            # numeric gradient fallback via finite differences for stability
            eps = 1e-8
            g = np.zeros_like(w)
            for i in range(n):
                dw = w.copy()
                dw[i] += eps
                vol2 = float(np.sqrt(max(dw @ cov @ dw, 1e-18)))
                rc2 = dw * (cov @ dw) / vol2
                g[i] = (np.sum((rc2 - vol2 / n) ** 2) - np.sum((rc - target) ** 2)) / eps
            _ = mrc
            return g

    else:
        raise AppError(ErrorCode.INVALID_INPUT, f"Unknown objective {objective!r}")

    bounds = []
    for i in range(n):
        lo = max(spec.min_weight, spec.asset_min.get(i, 0.0))
        hi = min(spec.max_weight, spec.asset_max.get(i, 1.0))
        bounds.append((lo, hi))

    invested = 1.0 - spec.min_cash_weight
    constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w, t=invested: float(np.sum(w)) - t},
    ]
    for indices, lo, hi in spec.group_limits:
        idx = np.asarray(indices, dtype=int)
        constraints.append(
            {"type": "ineq", "fun": lambda w, idx=idx, hi=hi: hi - float(np.sum(w[idx]))}
        )
        constraints.append(
            {"type": "ineq", "fun": lambda w, idx=idx, lo=lo: float(np.sum(w[idx])) - lo}
        )
    if spec.max_turnover is not None and spec.current_weights is not None:
        wcur = np.asarray(spec.current_weights, dtype=np.float64)
        budget = spec.max_turnover
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, wcur=wcur, budget=budget: (
                    budget - float(np.sum(np.abs(w - wcur)) / 2.0)
                ),
            }
        )

    res = minimize(
        obj,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not res.success or res.x is None:
        raise AppError(
            ErrorCode.COMPUTATION_LIMIT,
            f"Solver failed to converge: {res.message}",
            details={"solver_status": str(res.message)},
        )
    w = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, None)
    _verify_solution(w, spec, n)

    return _result(
        w,
        cov,
        mu,
        matrix,
        spec,
        ppy,
        risk_free_rate_periodic,
        str(res.message),
        int(getattr(res, "nit", 0)),
        shrinkage,
    )


def _result(
    w: np.ndarray,
    cov: np.ndarray,
    mu: np.ndarray,
    matrix: np.ndarray,
    spec: ConstraintSpec,
    ppy: int,
    rf_periodic: float,
    status: str,
    iterations: int,
    shrinkage: float | None,
) -> OptimizeResult:
    vol_p = float(np.sqrt(max(w @ cov @ w, 0.0)))
    ann_vol = vol_p * float(np.sqrt(ppy))
    ann_ret = float(w @ mu * ppy)
    sharpe = float((w @ mu - rf_periodic) / vol_p * np.sqrt(ppy)) if vol_p > 0 else None
    rc = w * (cov @ w) / vol_p if vol_p > 0 else np.zeros_like(w)
    hhi = float(np.sum(w**2))
    return OptimizeResult(
        weights=[float(x) for x in w],
        cash_weight=float(1.0 - np.sum(w)),
        in_sample_volatility=ann_vol,
        in_sample_return=ann_ret,
        in_sample_sharpe=sharpe,
        risk_contributions=[float(x) for x in rc],
        hhi=hhi,
        effective_n=1.0 / hhi if hhi > 0 else 0.0,
        solver_status=status,
        solver_iterations=iterations,
        shrinkage=shrinkage,
        warnings=[
            "IN_SAMPLE_ONLY: metrics are in-sample and do not demonstrate predictive capacity"
        ],
    )
