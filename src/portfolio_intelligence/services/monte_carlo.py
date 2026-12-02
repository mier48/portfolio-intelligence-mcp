"""Monte Carlo engine: bootstrap resampling of cross-sectional return vectors.

- ``bootstrap``: iid resampling of whole multi-asset observation vectors,
  preserving contemporaneous dependence.
- ``block_bootstrap``: contiguous blocks of ``block_size`` observations.
- Portfolio weights are rebalanced each simulated period.
- Horizon is expressed in months; steps = horizon_months * (ppy / 12) rounded
  (daily -> 21, weekly -> 4, monthly -> 1), an explicit convention.
- Percentiles are conditional on the model; stationarity is assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from portfolio_intelligence.infrastructure.errors import AppError, ErrorCode

PERIODS_PER_MONTH = {"daily": 21, "weekly": 4, "monthly": 1}
PERCENTILES = (5, 10, 25, 50, 75, 90, 95)


@dataclass
class MonteCarloResult:
    final_value_percentiles: dict[str, float]
    probability_below_initial: float
    yearly_checkpoint_percentiles: dict[str, dict[str, float]]
    max_drawdown_percentiles: dict[str, float]
    simulations: int
    steps: int
    seed: int
    warnings: list[str]


def run_monte_carlo(
    matrix: np.ndarray,
    weights: np.ndarray,
    initial_capital: float,
    horizon_months: int,
    simulations: int,
    seed: int,
    frequency: str,
    method: str = "bootstrap",
    block_size: int = 20,
    monthly_contribution: float = 0.0,
    contribution_per_step: float | None = None,
    max_steps: int = 10_000_000,
) -> MonteCarloResult:
    n_obs, n_assets = matrix.shape
    per_month = PERIODS_PER_MONTH[frequency]
    steps = int(horizon_months * per_month)
    if steps * simulations * max(n_assets, 1) > max_steps:
        raise AppError(
            ErrorCode.COMPUTATION_LIMIT,
            f"Simulation budget exceeded: {simulations} sims x {steps} steps x "
            f"{n_assets} assets > {max_steps}",
        )
    contrib_step = (
        contribution_per_step
        if contribution_per_step is not None
        else monthly_contribution / per_month
    )

    rng = np.random.Generator(np.random.PCG64(seed))
    # Portfolio returns per observation (rebalanced each period).
    port_returns = matrix @ weights

    paths = np.empty((simulations, steps + 1), dtype=np.float64)
    paths[:, 0] = initial_capital

    if method == "bootstrap":
        idx = rng.integers(0, n_obs, size=(simulations, steps))
        sampled = port_returns[idx]  # (sims, steps)
        for t in range(steps):
            paths[:, t + 1] = paths[:, t] * (1.0 + sampled[:, t]) + contrib_step
    elif method == "block_bootstrap":
        if not 1 <= block_size <= n_obs:
            raise AppError(ErrorCode.INVALID_INPUT, "Invalid block_size for sample length")
        for s in range(simulations):
            t = 0
            while t < steps:
                start = int(rng.integers(0, n_obs))
                block = np.arange(start, start + block_size) % n_obs
                take = min(block_size, steps - t)
                rets = port_returns[block[:take]]
                for k in range(take):
                    paths[s, t + 1] = paths[s, t] * (1.0 + rets[k]) + contrib_step
                    t += 1
    else:
        raise AppError(ErrorCode.INVALID_INPUT, f"Unknown method {method!r}")

    final = paths[:, -1]
    pcts = {str(p): float(np.percentile(final, p)) for p in PERCENTILES}
    prob_below = float(np.mean(final < initial_capital))

    yearly: dict[str, dict[str, float]] = {}
    for year in range(1, horizon_months // 12 + 1):
        step = min(year * 12 * per_month, steps)
        col = paths[:, step]
        yearly[str(year)] = {str(p): float(np.percentile(col, p)) for p in PERCENTILES}

    running_max = np.maximum.accumulate(paths, axis=1)
    dd = 1.0 - paths / running_max
    mdd = dd.max(axis=1)
    mdd_pcts = {str(p): float(np.percentile(mdd, p)) for p in PERCENTILES}

    return MonteCarloResult(
        final_value_percentiles=pcts,
        probability_below_initial=prob_below,
        yearly_checkpoint_percentiles=yearly,
        max_drawdown_percentiles=mdd_pcts,
        simulations=simulations,
        steps=steps,
        seed=seed,
        warnings=[
            "STATIONARITY_ASSUMED: resampled history is assumed representative; "
            "percentiles are conditional on the model, not objective probabilities",
            f"STEP_CONVENTION: horizon uses {per_month} periods per month "
            f"({steps} steps for {horizon_months} months)",
        ],
    )
