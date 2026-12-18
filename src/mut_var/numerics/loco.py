"""Quadratic chromosome deletions and unequal-group jackknife standard errors."""

from __future__ import annotations

import numpy as np

from mut_var.numerics.mixsqp import build_constraints_matrix, solve_qp_nonneg, solve_qp_ordered
from mut_var.types import RESULTS, Solution

_BLOCK_ROWS = 65_536


def _block_information(likelihood: np.ndarray, rows: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Sum unnormalized rank-one information terms with bounded temporary storage."""
    # Integer indexing copies each chunk so in-place normalization leaves the
    # shared full-data likelihood matrix intact for later thresholds.
    info = np.zeros((len(x), len(x)))
    for start in range(0, len(rows), _BLOCK_ROWS):
        scores = likelihood[rows[start : start + _BLOCK_ROWS]]
        # Rescale before division when the dominant column was filtered out.
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            scores /= scores.max(axis=1, keepdims=True)
            scores /= (scores @ x)[:, None]
            info += scores.T @ scores
    return info


def _stationarity(gradient: np.ndarray, y: np.ndarray, previous: np.ndarray | None, constrain_spike: bool) -> float:
    """Check dual feasibility and complementarity for the unregularized QP cone."""
    if previous is None:
        minimum = gradient.min()
    else:
        # Nonincreasing enrichment ratios generate rays given by prefixes
        # of the previous distribution. An unconstrained spike is a separate ray.
        start = 0 if constrain_spike and previous[0] > 0 else 1
        weights = previous[start:]
        mass = np.cumsum(weights)
        costs = np.cumsum(weights * gradient[start:])
        minimum = np.min(costs[mass > 0] / mass[mass > 0], initial=gradient[0])
    return float(max(0.0, -minimum, abs(gradient @ y)))


def _quadratic_step(
    h: np.ndarray, x: np.ndarray, previous: np.ndarray | None, constrain_spike: bool
) -> tuple[np.ndarray, float, float]:
    """Solve at the full-data center, starting at a feasible deletion-specific point."""
    # Each normalized score has inner product one with x. Thus Hx is the
    # mean score, g = 1 - Hx, and the absolute-coordinate QP uses g - Hx.
    a = 1 - 2 * (h @ x)
    if previous is None:
        y = solve_qp_nonneg(h, a, x.copy())
        constraints = np.empty((0, len(x)))
    else:
        constraints = build_constraints_matrix(previous, constrain_spike=constrain_spike)
        y = solve_qp_ordered(h, a, constraints, previous.copy())
    if not np.all(np.isfinite(y)) or y.min() < -1e-10:
        raise ArithmeticError("invalid quadratic deletion weights")
    y = np.maximum(y, 0)
    if previous is not None:
        # Preserve the absorbing zero constraint exactly across the path.
        y[1:] = np.where(previous[1:] == 0, 0.0, y[1:])
    mass = y.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise ArithmeticError("invalid quadratic deletion mass")
    pi = y / mass
    violation = float(np.max(constraints @ pi, initial=0.0))
    if violation > 1e-10:
        raise ArithmeticError(f"quadratic deletion violates ordering by {violation:g}")
    return pi, violation, _stationarity(h @ y + a, y, previous, constrain_spike)


def _quadratic_paths(
    likelihood: np.ndarray,
    af: np.ndarray,
    chrom: np.ndarray,
    grid: np.ndarray,
    centers: np.ndarray,
    prior_counts: np.ndarray,
    constrain_spike: bool,
) -> dict[int, Solution]:
    """Compute one path per chromosome on the full fit's retained variance grid.

    Row zero of centers is the baseline. Remaining rows follow increasing MAF.
    Each step expands about the full fit while its constraints come from the
    previous deletion estimate. Success indicates a feasible approximation,
    not convergence of the original deleted-data likelihood.
    """
    groups = np.unique(chrom)
    indices = [np.flatnonzero(chrom == c) for c in groups]
    paths = np.empty((len(groups), *centers.shape))
    failures = {}
    violations = np.zeros(len(groups))
    residuals = np.zeros(len(groups))
    for t, x in enumerate(centers):
        # Thresholds increase, so the row lists only shrink.
        if t:
            floor = grid[t - 1]
            indices = [ix[(af[ix] >= floor) & (af[ix] <= 1 - floor)] for ix in indices]
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                blocks = np.array([_block_information(likelihood, ix, x) for ix in indices])
                # Prior pseudorows are never deleted, including at the refit thresholds.
                prior = np.diag(np.divide(prior_counts, x * x, out=np.zeros_like(x), where=prior_counts > 0))
                if not np.isfinite(blocks).all() or not np.isfinite(prior).all():
                    raise FloatingPointError("nonfinite curvature")
        except FloatingPointError as exc:
            reason = f"cannot expand full fit at step {t}: {exc}"
            return {int(c): Solution(None, RESULTS.nonfinite_objective, stats={"reason": reason}) for c in groups}
        counts = np.array([len(ix) for ix in indices])
        for j, c in enumerate(groups):
            if c in failures:
                continue
            n = counts.sum() - counts[j]
            if not n:
                failures[c] = Solution(None, RESULTS.empty_subset, stats={"reason": f"empty deletion at step {t}"})
                continue
            # Sum retained blocks directly to avoid cancellation for a dominant chromosome.
            h = (blocks[groups != c].sum(axis=0) + prior) / (n + prior_counts.sum())
            previous = paths[j, t - 1] if t else None
            try:
                paths[j, t], violation, residual = _quadratic_step(h, x, previous, constrain_spike)
                residuals[j] = max(residuals[j], residual)
                violations[j] = max(violations[j], violation)
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                failures[c] = Solution(None, RESULTS.invalid_input, stats={"reason": f"step {t}: {exc}"})
    return {
        int(c): failures[c]
        if c in failures
        else Solution(
            paths[j],
            RESULTS.successful,
            stats={"max_constraint_violation": float(violations[j]), "max_qp_residual": float(residuals[j])},
        )
        for j, c in enumerate(groups)
    }


def _jackknife_se(full: np.ndarray, deleted: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Compute count-weighted SEs across the first (chromosome) axis.

    Trailing dimensions index estimates. A missing value propagates only
    to its own estimate so missing thresholds never change the block count.
    """
    if counts.ndim != 1 or counts.size < 2 or not np.isfinite(counts).all() or np.any(counts <= 0):
        raise ValueError("expected finite positive counts for at least two chromosomes")
    if deleted.ndim == 0 or len(deleted) != len(counts):
        raise ValueError("expected at least two complete, positive-size deletion groups")
    # Patterson (2005), equations 3-4. Center pseudovalues relative to the
    # full estimate to preserve precision for small deletion effects.
    fractions = (counts / counts.sum()).reshape((-1,) + (1,) * (deleted.ndim - 1))
    ratio = (1 - fractions) / fractions
    shifts = (full - deleted) * ratio
    centered = shifts - np.sum(fractions * shifts, axis=0)
    return np.sqrt(np.mean(centered**2 / ratio, axis=0))
