"""Prepare Gaussian likelihoods and translate mix-SQP outcomes into solver statuses."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral, Real
from typing import Any, NamedTuple

import numpy as np

from scipy.stats import norm as scipy_norm

from mut_var.numerics.mixsqp import (
    build_constraints_matrix,
    mix_sqp,
    mix_sqp_ordered,
)
from mut_var.types import InferenceConfig, RESULTS, Solution


class Params(NamedTuple):
    """Mixture weights including the spike, with means and variances for signals only."""

    pi: np.ndarray
    mu_k: np.ndarray
    var_k: np.ndarray


class FitState(NamedTuple):
    """Baseline initialization and row-scaled likelihoods shared across MAF thresholds."""

    likelihood_matrix: np.ndarray
    initial_params: Params


def _inference_config_error(config: InferenceConfig) -> str | None:
    """Return a validation message for invalid solver controls, or None on success."""
    for name, minimum in (("num_clusters", 2), ("max_iter", 1)):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            return f"{name} must be an integer >= {minimum}"
    for name in ("atol", "rtol", "filter_threshold"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            return f"{name} must be finite and nonnegative"
    if config.filter_threshold > 1:
        return "filter_threshold must be <= 1"
    if not isinstance(config.constrain_spike, (bool, np.bool_)):
        return "constrain_spike must be boolean"
    return None


_BLOCK_ROWS = 65536


def _build_likelihood_matrix(
    beta_hat: np.ndarray,
    s2: np.ndarray,
    mu_k: np.ndarray,
    var_k: np.ndarray,
) -> np.ndarray:
    """Return relative normal densities with a unit maximum in each observation."""
    likelihood = np.empty((len(beta_hat), len(var_k) + 1), dtype=float)
    # Reuse the output buffer for log densities. Subtracting a common log
    # density per observation changes the objective only by a constant.
    for start in range(0, len(beta_hat), _BLOCK_ROWS):
        rows = slice(start, start + _BLOCK_ROWS)
        block = likelihood[rows]
        block[:, 0] = scipy_norm.logpdf(beta_hat[rows], scale=np.sqrt(s2[rows]))
        for k, (mean, variance) in enumerate(zip(mu_k, var_k), start=1):
            block[:, k] = scipy_norm.logpdf(beta_hat[rows], loc=mean, scale=np.sqrt(s2[rows] + variance))
        with np.errstate(invalid="ignore", under="ignore"):
            block -= block.max(axis=1, keepdims=True)
            np.exp(block, out=block)
    return likelihood


def _filtered_likelihood_matrix(
    likelihood: np.ndarray, keep: np.ndarray, params: Params, beta_hat: np.ndarray, s2: np.ndarray
) -> np.ndarray:
    """Restore relative support when filtering drops the dominant component."""
    if keep.all():
        return likelihood
    retained = likelihood[:, keep]
    for start in range(0, len(beta_hat), _BLOCK_ROWS):
        rows = slice(start, start + _BLOCK_ROWS)
        # A subnormal maximum can lose relative precision even before all
        # retained densities round to zero. Recenter those rows in log space.
        affected = np.flatnonzero(retained[rows].max(axis=1) < np.finfo(float).tiny) + start
        if affected.size:
            restored = _build_likelihood_matrix(beta_hat[affected], s2[affected], params.mu_k, params.var_k)
            if not np.isfinite(restored).all():
                raise RuntimeError("filtered likelihood matrix contains non-finite values")
            retained[affected] = restored
    return retained


def _fit_inputs(likelihood: Any, params: Params, prior: np.ndarray | None) -> tuple[np.ndarray, Params, np.ndarray]:
    """Align the component grid with the actual matrix width, including filtered refits."""
    L = np.asarray(likelihood, dtype=float)
    if L.ndim != 2 or L.shape[1] == 0:
        raise ValueError("expected a likelihood matrix with at least one component")
    k = L.shape[1]
    pi = np.asarray(params.pi, dtype=float)
    mu = np.asarray(params.mu_k, dtype=float)
    var = np.asarray(params.var_k, dtype=float)
    if pi.shape != (k,) or not np.isfinite(pi).all() or np.any(pi < 0) or not np.isclose(pi.sum(), 1):
        raise ValueError("expected one nonnegative proportion per likelihood column, summing to one")
    if (
        mu.shape != (k - 1,)
        or var.shape != (k - 1,)
        or not np.isfinite(mu).all()
        or not np.isfinite(var).all()
        or np.any(var < 0)
    ):
        raise ValueError("expected a finite mean and nonnegative variance per signal component")
    prior_arr = np.ones(k) if prior is None else np.asarray(prior, dtype=float)
    if prior_arr.shape != (k,) or not np.isfinite(prior_arr).all() or np.any(prior_arr < 1):
        raise ValueError("expected one finite prior entry >= 1 per likelihood column")
    return L, Params(pi, mu, var), prior_arr


def _augment_with_prior(L: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Return ``(L_aug, w_aug)`` encoding a Dirichlet(prior) log-prior on pi.

    Matches ashr's ``rbind(diag(k), matrix_lik)`` trick: for each component ``k``
    append a single ``e_k`` row and set its weight to ``prior_k - 1``. Rows with
    zero weight (``prior_k == 1``) are dropped so the solver skips them.

    Only real ``prior_k >= 1`` is supported. Values in ``(0, 1)`` flip the sign
    of the log-barrier and break convexity of the solver's objective.
    """
    K = L.shape[1]
    weights = prior - 1.0
    n = L.shape[0]
    data_w = np.ones(n, dtype=float)
    keep = weights > 0.0
    if not keep.any():
        return L, data_w
    aug_rows = np.eye(K, dtype=float)[keep]
    aug_w = weights[keep]
    return np.vstack([L, aug_rows]), np.concatenate([data_w, aug_w])


def _validate_array_inputs(beta_hat: Any, s2: Any) -> Solution:
    """Validate aligned effect estimates and positive sampling variances."""
    if hasattr(beta_hat, "columns") or hasattr(s2, "columns"):
        return Solution(
            value=None,
            result=RESULTS.invalid_input,
            stats={"reason": "mixture kernel expects arrays, not tabular objects"},
        )

    beta_hat_arr = np.asarray(beta_hat, dtype=float)
    s2_arr = np.asarray(s2, dtype=float)

    if beta_hat_arr.ndim != 1 or s2_arr.ndim != 1 or beta_hat_arr.shape[0] != s2_arr.shape[0]:
        return Solution(
            value=None,
            result=RESULTS.invalid_input,
            stats={"reason": "beta_hat and s2 must be 1D arrays of equal length"},
        )

    if beta_hat_arr.shape[0] == 0:
        return Solution(
            value=None,
            result=RESULTS.empty_subset,
            stats={"reason": "no variants available"},
        )

    if not np.isfinite(beta_hat_arr).all() or not np.isfinite(s2_arr).all():
        return Solution(
            value=None,
            result=RESULTS.invalid_input,
            stats={"reason": "inputs contain non-finite values"},
        )

    if (s2_arr <= 0.0).any():
        return Solution(
            value=None,
            result=RESULTS.invalid_input,
            stats={"reason": "s2 must be strictly positive"},
        )

    return Solution(value=(beta_hat_arr, s2_arr), result=RESULTS.successful)


def _build_baseline_params(beta_hat: np.ndarray, s2: np.ndarray, config: InferenceConfig) -> Params:
    """Initialize zero-mean signals on a data-dependent log-spaced scale grid."""
    # Component grid spans from well below the noise floor to above the
    # largest plausible true variance, on a log scale. Using a method-of-moments
    # upper bound keeps the grid adaptive to the data without overshooting.
    std_err = np.sqrt(s2)
    min_val = float(np.min(std_err)) / 10.0
    # max(beta^2 - s2) is a method-of-moments upper bound on the true effect variance.
    max_candidate = float(np.max(beta_hat**2 - s2))
    if max_candidate <= 0.0 or not np.isfinite(max_candidate):
        # Fallback spans a factor of 64 in variance above the lower bound.
        max_val = 8.0 * min_val
    else:
        # 2× the MOM estimate gives comfortable headroom above the observed signal.
        max_val = 2.0 * np.sqrt(max_candidate)
    if not np.isfinite(max_val) or max_val <= min_val:
        max_val = 8.0 * min_val

    # Squared because var_k stores variances, not standard deviations.
    var_k = np.exp(np.linspace(np.log(min_val), np.log(max_val), config.num_clusters - 1)) ** 2
    mu_k = np.zeros(config.num_clusters - 1)
    pi = np.ones(config.num_clusters, dtype=float) / float(config.num_clusters)
    return Params(pi=pi, mu_k=mu_k, var_k=var_k)


def prepare_fit_state(
    beta_hat: Any,
    s2: Any,
    config: InferenceConfig,
) -> Solution:
    r"""Construct baseline fit state from validated array-like inputs.

    **Arguments:**

    - `beta_hat`: Effect-size estimate array.
    - `s2`: Sampling-variance array.
    - `config`: Inference numerics configuration.

    **Returns:**

    - `Solution` whose `value` is a `FitState` on success. Likelihoods are relative to each row maximum.

    **Failure Modes:**

    - Returns `RESULTS.invalid_input` for non-array, non-finite, or shape-invalid
      inputs or invalid configuration (integer counts, finite nonnegative
      tolerances, filter threshold in `[0, 1]`, and boolean spike constraint).
    - Returns `RESULTS.empty_subset` when no observations are available.
    - Returns `RESULTS.nonfinite_objective` when the likelihood matrix is non-finite.
    """
    config_error = _inference_config_error(config)
    if config_error is not None:
        return Solution(
            value=None,
            result=RESULTS.invalid_input,
            stats={"reason": config_error},
        )

    validated = _validate_array_inputs(beta_hat, s2)
    if not validated.ok:
        return validated
    beta_hat_arr, s2_arr = validated.value

    params = _build_baseline_params(beta_hat_arr, s2_arr, config)
    L = _build_likelihood_matrix(beta_hat_arr, s2_arr, params.mu_k, params.var_k)
    if not np.isfinite(L).all():
        # Non-finite likelihoods indicate a broken component grid or extreme
        # inputs that slipped past the boundary checks; escalate as a numerics
        # failure rather than silently masking.
        return Solution(
            value=None,
            result=RESULTS.nonfinite_objective,
            stats={"reason": "likelihood matrix contains non-finite values"},
        )

    return Solution(
        value=FitState(likelihood_matrix=L, initial_params=params),
        result=RESULTS.successful,
        stats={
            "num_observations": int(beta_hat_arr.shape[0]),
            "num_components": int(params.pi.shape[0]),
        },
    )


def fit_baseline(
    state: FitState,
    config: InferenceConfig,
    verbose: bool | Callable[..., None] = False,
    prior: np.ndarray | None = None,
) -> Solution:
    r"""Fit baseline mixture weights via mix-SQP on a prepared likelihood matrix.

    **Arguments:**

    - `state`: Prepared fit state containing a likelihood matrix and initial component grid.
    - `config`: Inference numerics configuration.
    - `verbose`: Optional mix-SQP progress callback.
    - `prior`: Optional per-component Dirichlet prior vector; defaults to ones (no penalty).

    **Returns:**

    - `Solution` whose `value` is fitted `Params` on recoverable or successful runs.
      Its stats include the iteration count and final feasible-direction optimality gap.

    **Failure Modes:**

    - Returns `RESULTS.invalid_input` for incompatible arrays, invalid weights, priors or configuration.
    - Returns `RESULTS.empty_subset` for a matrix with no observations.
    - Returns `RESULTS.nonfinite_objective` when mix-SQP fails or returns a non-finite objective.
    """
    config_error = _inference_config_error(config)
    if config_error is not None:
        return Solution(None, RESULTS.invalid_input, stats={"reason": config_error})
    try:
        L, params, prior_arr = _fit_inputs(state.likelihood_matrix, state.initial_params, prior)
    except (TypeError, ValueError, OverflowError) as exc:
        return Solution(None, RESULTS.invalid_input, stats={"reason": str(exc)})
    if not L.shape[0]:
        return Solution(None, RESULTS.empty_subset, stats={"reason": "baseline is empty"})
    L_aug, w_aug = _augment_with_prior(L, prior_arr)
    try:
        pi, info = mix_sqp(
            L_aug,
            w=w_aug,
            max_iter=config.max_iter,
            atol=config.atol,
            rtol=config.rtol,
            verbose=verbose,
        )
    except ValueError as exc:
        return Solution(None, RESULTS.invalid_input, stats={"reason": str(exc)})
    except Exception as exc:
        # A solver exception has no usable iterate. Only a finite fit at the
        # iteration limit can continue through the refit pipeline.
        return Solution(
            value=None,
            result=RESULTS.nonfinite_objective,
            stats={"reason": f"mix-SQP failed: {exc}"},
        )

    if not np.isfinite(info["objective"]):
        return Solution(None, RESULTS.nonfinite_objective, stats={"reason": "non-finite mixture objective"})
    result = RESULTS.successful if info["converged"] else RESULTS.max_steps_reached
    fitted = Params(pi=pi, mu_k=params.mu_k, var_k=params.var_k)
    return Solution(
        value=fitted,
        result=result,
        stats={
            "epoch_count": info["n_iter"],
            "objective": info["objective"],
            "optimality_gap": info.get("optimality_gap"),
            "converged": info["converged"],
            "num_observations": int(L.shape[0]),
            "used_full_batch_objective": True,
        },
    )


def fit_refit_step(
    L_sub: Any,
    prev_params: Params,
    config: InferenceConfig,
    verbose: bool | Callable[..., None] = False,
    prior: np.ndarray | None = None,
) -> Solution:
    r"""Fit one ordered refit step on a likelihood submatrix.

    **Arguments:**

    - `L_sub`: Likelihood submatrix for one threshold subset.
    - `prev_params`: Previous threshold parameters used as ordered baseline.
    - `config`: Inference numerics configuration.
    - `verbose`: Optional mix-SQP-ordered progress callback.
    - `prior`: Optional per-component Dirichlet prior vector; defaults to ones (no penalty).

    **Returns:**

    - `Solution` whose `value` is the updated `Params` on recoverable or successful runs.
      Its stats include the iteration count and final feasible-direction optimality gap.

    **Failure Modes:**

    - Returns `RESULTS.invalid_input` for incompatible arrays, invalid weights, priors or configuration.
    - Returns `RESULTS.empty_subset` when no observations are selected.
    - Returns `RESULTS.nonfinite_objective` when ordered mix-SQP fails or returns a non-finite objective.
    """
    config_error = _inference_config_error(config)
    if config_error is not None:
        return Solution(None, RESULTS.invalid_input, stats={"reason": config_error})
    try:
        L_sub_arr, prev_params, prior_arr = _fit_inputs(L_sub, prev_params, prior)
    except (TypeError, ValueError, OverflowError) as exc:
        return Solution(None, RESULTS.invalid_input, stats={"reason": str(exc)})
    if L_sub_arr.shape[0] == 0:
        return Solution(
            value=None,
            result=RESULTS.empty_subset,
            stats={"reason": "refit subset is empty"},
        )

    A = build_constraints_matrix(prev_params.pi, constrain_spike=config.constrain_spike)

    L_aug, w_aug = _augment_with_prior(L_sub_arr, prior_arr)
    try:
        pi, info = mix_sqp_ordered(
            L_aug,
            A=A,
            baseline=prev_params.pi,
            w=w_aug,
            max_iter=config.max_iter,
            atol=config.atol,
            rtol=config.rtol,
            verbose=verbose,
        )
    except ValueError as exc:
        return Solution(None, RESULTS.invalid_input, stats={"reason": str(exc)})
    except Exception as exc:
        return Solution(
            value=None,
            result=RESULTS.nonfinite_objective,
            stats={"reason": f"mix-SQP-ordered failed: {exc}"},
        )

    if not np.isfinite(info["objective"]):
        return Solution(None, RESULTS.nonfinite_objective, stats={"reason": "non-finite mixture objective"})
    result = RESULTS.successful if info["converged"] else RESULTS.max_steps_reached
    return Solution(
        value=Params(pi=pi, mu_k=prev_params.mu_k, var_k=prev_params.var_k),
        result=result,
        stats={
            "epoch_count": info["n_iter"],
            "objective": info["objective"],
            "optimality_gap": info.get("optimality_gap"),
            "converged": info["converged"],
            "n_obs_used": int(L_sub_arr.shape[0]),
            "likelihood_shape": (
                int(L_sub_arr.shape[0]),
                int(L_sub_arr.shape[1]),
            ),
        },
    )


__all__ = ["FitState", "Params", "fit_baseline", "fit_refit_step", "prepare_fit_state"]
