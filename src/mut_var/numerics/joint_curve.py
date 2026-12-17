"""Joint multinomial drift-barrier curves."""

from __future__ import annotations

from typing import get_args, Literal, NamedTuple

import numpy as np

from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from mut_var.types import RESULTS, Solution

JointCurveMethod = Literal[
    "constant_size_cutoff", "constant_size_smooth", "growth_cutoff", "growth_smooth", "varying_spectrum"
]


class JointCurveFitResult(NamedTuple):
    """Zero-frequency shares, selection scales and an optional shared transition threshold."""

    method: JointCurveMethod
    mutation_proportion: np.ndarray
    selection: np.ndarray
    transition_maf: float | None = None


def _log_weights(fit: JointCurveFitResult, maf: np.ndarray):
    """Log weights and derivatives with respect to log selection and log transition MAF."""
    t = maf[:, None]
    x = t * fit.selection
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        if fit.method == "growth_smooth":
            return -x, -x, None
        if fit.method == "growth_cutoff":
            weight = np.maximum(1 - x, 0)
            return np.log(weight), np.where(weight > 0, -x / weight, 0.0), None

        # Compute log(St) even when the product underflows.
        log_x = np.log(t) + np.log(fit.selection)
        if fit.method == "constant_size_cutoff":
            weight = np.maximum(-np.where(x > 0, np.log(x), log_x), 0.0)
            grad = np.where(weight > 0, -1 / weight, 0.0)
        elif fit.method == "constant_size_smooth":
            weight = np.logaddexp(0.0, -log_x)
            grad = -1 / (1 + x) / weight
        else:
            assert fit.transition_maf is not None
            alpha = fit.transition_maf / (fit.transition_maf + t)
            # h = -log(1-exp(-x)). For large x the weight tends to exp(-x).
            h = np.where(x < 0.5, -np.log(-np.expm1(-x)), -np.log1p(-np.exp(-x)))
            u = np.where(x == 0, 1.0, alpha * h)
            weight = -np.expm1(-u) / alpha
            ratio = u * np.exp(-u) / (-np.expm1(-u))
            grad = -ratio * x * np.exp(-x) / (-np.expm1(-x)) / h
            transition_grad = np.where(x > 40, 0.0, (1 - alpha) * (ratio - 1))
            return (
                np.where(x == 0, 0.0, np.where(x > 40, -x, np.log(weight))),
                np.where(x == 0, 0.0, np.where(x > 40, -x, grad)),
                np.where(x == 0, 0.0, transition_grad),
            )
        # Both constant-size weights diverge like log(1/t), a common factor at zero.
        return np.where(t == 0, 0.0, np.log(weight)), grad, None


def _thresholds(maf):
    """Validate a one-dimensional vector of evaluation or fitting thresholds."""
    t = np.asarray(maf, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any((t < 0) | (t >= 1)):
        raise ValueError("expected a finite MAF vector in [0, 1)")
    return t


def evaluate_joint_curve_fit(fit: JointCurveFitResult, maf: np.ndarray) -> np.ndarray:
    r"""Evaluate normalized component proportions, returning the mutation distribution at zero.

    **Arguments:**

    - `fit`: Joint parameters in component order. Constant-size and varying models require positive selection.
    - `maf`: Vector of thresholds in $[0,1)$.

    **Returns:**

    A threshold-by-component probability matrix.

    **Raises:**

    - `ValueError`: Invalid parameters or no surviving component at a requested threshold.
    """
    t = _thresholds(maf)
    p = np.asarray(fit.mutation_proportion, dtype=float)
    s = np.asarray(fit.selection, dtype=float)
    if fit.method not in get_args(JointCurveMethod):
        raise ValueError("unknown joint curve method")
    if p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1, rtol=0, atol=1e-10):
        raise ValueError("mutation proportions must be nonnegative and sum to one")
    if (
        s.shape != p.shape
        or not np.isfinite(s).all()
        or np.any(s < 0)
        or (not fit.method.startswith("growth") and np.any(s == 0))
    ):
        raise ValueError("invalid selection vector")
    tc = fit.transition_maf
    if fit.method == "varying_spectrum" and (tc is None or not np.isfinite(tc) or tc <= 0):
        raise ValueError("expected a finite positive transition MAF")
    log_w, _, _ = _log_weights(fit, t)
    with np.errstate(divide="ignore"):
        scores = log_w + np.log(p)
    if not np.isfinite(scores).any(axis=1).all():
        raise ValueError("all components are beyond the cutoff")
    prediction = softmax(scores, axis=1)
    prediction[t == 0] = p
    return prediction


def fit_joint_curve_model(
    maf: np.ndarray, value: np.ndarray, *, method: JointCurveMethod, fix_singletons: bool = False
) -> Solution:
    r"""Fit a multinomial curve by minimizing equally weighted threshold cross-entropies.

    **Arguments:**

    - `maf`: Distinct thresholds in $[0,1)$.
    - `value`: Threshold-by-component matrix of proportions, each row summing to one.
    - `method`: Constant size or growth with cutoff or smoothing, or `varying_spectrum`.
    - `fix_singletons`: Fix mutation shares with one positive observation to that observation.

    **Returns:**

    A `Solution` carrying a `JointCurveFitResult`. Smooth growth reports selection relative
    to the minimum. The varying model estimates one shared transition MAF.
    Stats report the component-wise mutation share range across candidate fits
    within $10^{-8}$ of the best mean cross-entropy. `unstable_components`
    lists indices with a range of at least $10^{-3}$ or a twofold change
    spanning at least $10^{-6}$. These ranges are sensitivity diagnostics.

    **Failure Modes:**

    Invalid grids return `invalid_input` or `empty_subset`. An iteration limit returns
    `max_steps_reached` with a finite fit. Failed optimization returns `nonfinite_objective`.
    """
    try:
        t = _thresholds(maf)
        y = np.asarray(value, dtype=float)
        if method not in get_args(JointCurveMethod) or not isinstance(fix_singletons, bool):
            raise ValueError("invalid joint method or singleton option")
        if not t.size:
            return Solution(None, RESULTS.empty_subset)
        if y.ndim != 2 or y.shape[0] != t.size or y.shape[1] < 2 or t.size < 2 or np.unique(t).size != t.size:
            raise ValueError("expected at least two distinct thresholds and two aligned components")
        if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)) or not np.allclose(y.sum(1), 1, atol=1e-8, rtol=0):
            raise ValueError("component proportions must be in [0,1] and sum to one per threshold")
        y = y / y.sum(1, keepdims=True)
        counts = (y > 0).sum(0)
        if np.any(counts == 0):
            raise ValueError("each component needs a positive observation")
        fixed = (counts == 1) & fix_singletons
        if fixed.all() or y.max(0)[fixed].sum() >= 1:
            raise ValueError("fixed singleton shares leave no free probability mass")
    except (TypeError, ValueError) as exc:
        return Solution(None, RESULTS.invalid_input, {"reason": str(exc)})
    return _optimize(t, y, method, fixed)


def _optimize(t: np.ndarray, y: np.ndarray, method: JointCurveMethod, fixed: np.ndarray) -> Solution:
    """Search deterministic starting points and assess sensitivity across near-optimal fits."""
    k = y.shape[1]
    positive = y > 0
    free = np.flatnonzero(~fixed)
    n = len(free) - 1
    shares = np.where(fixed, y.max(0), 0.0)
    remaining = 1 - shares.sum()
    varying = method == "varying_spectrum"
    last = np.where(positive, t[:, None], 0.0).max(0)
    first = t[t > 0].min()
    # Upper bounds keep every positive observation strictly inside its barrier.
    # Cap the scale for subnormal MAFs to keep the search finite.
    scale_floor = max(first, 1e-300)
    upper = np.full(k, 1e4 / scale_floor)
    if method.endswith("cutoff"):
        np.divide(1 - 1e-10, last, out=upper, where=last >= 1e-300)
    bounds = [(None, None)] * n + [(np.log(1e-10), np.log(u)) for u in upper]
    if varying:
        bounds.append((np.log(1e-12), 0.0))

    # One reference logit removes the arbitrary shift among free shares.
    def decode(q, order):
        """Recover normalized free shares and positive scales from optimizer coordinates."""
        log_p = np.log(shares, where=fixed, out=np.zeros(k))
        log_p[order] = np.log(remaining) + log_softmax(np.r_[q[:n], 0.0])
        p = shares.copy()
        p[order] = np.exp(log_p[order])
        tc = float(np.exp(q[-1])) if varying else None
        return JointCurveFitResult(method, p, np.exp(q[n : n + k]), tc), log_p

    def objective(q, order):
        """Return summed cross-entropy and its gradient in the optimizer coordinates."""
        fit, log_p = decode(q, order)
        log_w, ds, dc = _log_weights(fit, t)
        log_pred = log_softmax(log_p + log_w, axis=1)
        # Exclude 0 log 0 terms at hard barriers.
        loss = -np.sum(y[positive] * log_pred[positive])
        residual = np.exp(log_pred) - y
        mass_grad = residual[:, order].sum(0)
        mass_grad -= mass_grad.sum() * fit.mutation_proportion[order] / remaining
        grad = np.r_[mass_grad[:n], (residual * ds).sum(0)]
        if dc is not None:
            grad = np.r_[grad, np.sum(residual * dc)]
        return loss, grad

    candidates = []

    def run_start(scale, order):
        """Retain finite converged or iteration-limited fits for one initialization."""
        initial = np.log(np.maximum(y[np.argmin(t), order], 1e-10))
        s = np.minimum(scale / np.maximum(last, scale_floor), upper * 0.98)
        start = np.r_[initial[:n] - initial[-1], np.log(s)]
        if varying:
            start = np.r_[start, 0.5 * (np.log(first) + np.log(t.max()))]
        result = minimize(
            objective,
            start,
            args=(order,),
            jac=True,
            bounds=bounds,
            method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10, "maxls": 60, "maxcor": 30},
        )
        if np.isfinite(result.fun) and np.isfinite(result.x).all() and (result.success or result.status == 1):
            candidate, _ = decode(result.x, order)
            candidates.append((result, candidate, scale))

    for scale in (0.05, 0.65, 2.0):
        run_start(scale, free)
    if not candidates:
        return Solution(None, RESULTS.nonfinite_objective, {"reason": "joint curve optimization failed"})
    # Change the reference logit without changing the model or column order.
    # This probes flat directions even if only one start approached the optimum.
    if n:
        run_start(min(candidates, key=lambda item: item[0].fun)[2], free[::-1])
    best, fit, _ = min(candidates, key=lambda item: item[0].fun)
    near = np.stack(
        [
            candidate.mutation_proportion
            for result, candidate, _ in candidates
            if (result.fun - best.fun) / len(t) <= 1e-8
        ]
    )
    low, high = near.min(axis=0), near.max(axis=0)
    spread = high - low
    unstable = (spread >= 1e-3) | ((spread >= 1e-6) & (high >= 2 * low))
    if method == "growth_smooth":
        fit = fit._replace(selection=fit.selection - fit.selection.min())
    stats = {
        "cross_entropy": float(best.fun),
        "near_optimal_count": len(near),
        "mutation_proportion_min": low.tolist(),
        "mutation_proportion_max": high.tolist(),
        "unstable_components": np.flatnonzero(unstable).tolist(),
        "iterations": int(best.nit),
        "at_bound": any(np.isclose(x, lo) or np.isclose(x, hi) for x, (lo, hi) in zip(best.x[n:], bounds[n:])),
    }
    return Solution(fit, RESULTS.successful if best.success else RESULTS.max_steps_reached, stats)
