"""Fit joint or independent component curves and prepare reusable parameter tables."""

from __future__ import annotations

import logging

from pathlib import Path
from typing import Any, cast, get_args, NamedTuple

import numpy as np
import polars as pl

from mut_var.numerics.curve_fit import CurveFitResult, CurveMethod, evaluate_curve_fit, fit_curve_model
from mut_var.numerics.joint_curve import (
    evaluate_joint_curve_fit,
    fit_joint_curve_model,
    JointCurveFitResult,
    JointCurveMethod,
)
from mut_var.types import RESULTS, Solution


def _to_scalar_var(variance) -> float:
    """Extract a variance from a scalar or single-column Polars group key."""
    if isinstance(variance, tuple):
        return float(variance[0])
    return float(variance)


def _parameter_rows(var0: float, fit: CurveFitResult) -> list[dict[str, str | float]]:
    """Encode coefficients or indexed support knots as method-neutral parameter rows."""
    if fit.method in ("sigmoid", "invlog_linear", "invlog_logit", "invlog_sigmoid"):
        names: tuple[str, ...]
        if fit.method == "sigmoid":
            names = ("left", "right", "rate", "midpoint")
        elif fit.method == "invlog_sigmoid":
            names = ("lower", "upper", "a", "b")
        else:
            names = ("a", "b")
        values = np.asarray(fit.payload, dtype=float)
        return [
            {
                "var0": var0,
                "method": fit.method,
                "param_name": name,
                "param_value": float(value),
            }
            for name, value in zip(names, values, strict=True)
        ]

    # Isotonic and mono_spline fits share the same tabular shape: a direction
    # flag plus paired (x_i, y_i) rows on the unique MAF support. The downstream
    # consumer reassembles the step function (isotonic) or the PCHIP-interpolated
    # curve (mono_spline) from this representation.
    rows: list[dict[str, str | float]] = [
        {
            "var0": var0,
            "method": fit.method,
            "param_name": "increasing",
            "param_value": float(bool(fit.increasing)),
        }
    ]
    support = np.asarray(fit.support, dtype=float)
    payload = np.asarray(fit.payload, dtype=float)
    for idx, (x_val, y_val) in enumerate(zip(support, payload, strict=True)):
        rows.append(
            {
                "var0": var0,
                "method": fit.method,
                "param_name": f"x_{idx}",
                "param_value": float(x_val),
            }
        )
        rows.append(
            {
                "var0": var0,
                "method": fit.method,
                "param_name": f"y_{idx}",
                "param_value": float(y_val),
            }
        )
    return rows


def _parameters_dataframe(rows: list[dict[str, str | float]]) -> pl.DataFrame:
    """Preserve column order and types even when no parameters were fitted."""
    if not rows:
        return pl.DataFrame(
            schema={
                "var0": pl.Float64,
                "method": pl.Utf8,
                "param_name": pl.Utf8,
                "param_value": pl.Float64,
            }
        )
    return pl.DataFrame(rows).select(["var0", "method", "param_name", "param_value"])


def _reason_from_solution(solution: Solution, var0: float) -> str:
    """Prefer the solver diagnostic and identify the failed variance in the fallback message."""
    if isinstance(solution.stats, dict):
        reason = solution.stats.get("reason")
        if isinstance(reason, str) and reason.strip():
            return reason
    return f"curve fit failed with status '{solution.result.value}' at var0={var0}."


def _plot_path(input_path: str, prefix: str | None, method: str, label: str) -> Path:
    """Build a component PNG path and prevent overwriting the source table."""
    target = Path(f"{input_path}_{method}_{label}.png" if prefix is None else f"{prefix}.{method}.{label}.png")
    if target.exists() and target.samefile(input_path):
        raise ValueError("Input and plot output must not refer to the same file.")
    return target


class _JointFit(NamedTuple):
    """Selected joint fit with its ordered input grid, portable parameters and diagnostics."""

    parameters: pl.DataFrame
    fit: JointCurveFitResult
    maf: np.ndarray
    variances: np.ndarray
    values: np.ndarray
    stats: dict[str, Any]


def _fit_joint(df: pl.DataFrame, method: JointCurveMethod, fix_singletons: bool, log: logging.Logger) -> _JointFit:
    """Validate a complete rectangular grid and fit all variance components together."""
    grid = df.sort(["maf", "var0"])
    maf = grid["maf"].unique(maintain_order=True).to_numpy()
    variances = grid["var0"].unique(maintain_order=True).to_numpy()
    if not grid.height or grid.height != len(maf) * len(variances) or grid.select("maf", "var0").is_duplicated().any():
        raise ValueError("joint curves require exactly one observation per MAF and variance pair")
    # Sorting by threshold first makes every row of the reshaped matrix
    # follow the same variance order as the parameter table.
    values = grid["value"].to_numpy().reshape(len(maf), len(variances))
    log.info("curve pipeline: fitting %s across %d components", method, len(variances))
    sol = fit_joint_curve_model(maf, values, method=method, fix_singletons=fix_singletons)
    stats = sol.stats or {}
    if sol.result in (RESULTS.invalid_input, RESULTS.empty_subset):
        raise ValueError(stats.get("reason", "invalid joint curve data"))
    if sol.result == RESULTS.max_steps_reached:
        log.warning("%s joint fit reached iteration limit, using last finite iterate", method)
    elif not sol.ok:
        raise RuntimeError(stats.get("reason", "joint curve fit failed"))
    if stats.get("at_bound"):
        log.warning("%s joint fit reached a parameter bound, extrapolated proportions may be unreliable", method)
    for index in stats.get("unstable_components", []):
        log.warning(
            "%s: Unstable mutation proportion at var0=%.8g across %d near-optimal fits (%.8g to %.8g).",
            method,
            variances[index],
            stats["near_optimal_count"],
            stats["mutation_proportion_min"][index],
            stats["mutation_proportion_max"][index],
        )
    sparse = variances[(values > 0).sum(axis=0) == 1]
    if sparse.size:
        log.warning(
            "One positive observation at var0=%s. Mutation shares %s.",
            sparse,
            "fixed" if fix_singletons else "freely estimated",
        )
    fit = sol.value
    rows: list[tuple[float | None, str, str, float]] = [
        (float(v), method, name, float(param))
        for v, p, s in zip(variances, fit.mutation_proportion, fit.selection)
        for name, param in (("mutation_proportion", p), ("selection", s))
    ]
    if fit.transition_maf is not None:
        rows.append((None, method, "transition_maf", fit.transition_maf))
    params = pl.DataFrame(rows, schema=["var0", "method", "param_name", "param_value"], orient="row")
    return _JointFit(params, fit, maf, variances, values, dict(stats, converged=sol.ok))


def _read_curve_input(input_path: str, bounded: bool, workflow_log: logging.Logger) -> pl.DataFrame:
    """Load a finite curve table and enforce probability bounds for bounded methods."""
    workflow_log.info("curve pipeline: loading input data from '%s'", input_path)
    if not Path(input_path).exists():
        raise FileNotFoundError(f"input file does not exist: {input_path}")

    try:
        df = pl.read_csv(input_path, separator="\t")
    except Exception as exc:
        raise ValueError(f"could not read curve input file: {exc}") from exc
    workflow_log.info("curve pipeline: data loaded (%d rows)", df.height)

    workflow_log.info("curve pipeline: validating required columns")
    required = {"maf", "value", "var0"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"missing required curve columns: {', '.join(sorted(missing))}")
    try:
        df = df.with_columns(pl.col("maf", "value", "var0").cast(pl.Float64))
    except (pl.exceptions.PolarsError, TypeError, ValueError) as exc:
        raise ValueError(f"curve columns must be numeric: {exc}") from exc
    for column in ("maf", "value", "var0"):
        if df[column].null_count() or not df[column].is_finite().all():
            raise ValueError(f"curve column '{column}' must contain finite, non-null values")
    if ((df["maf"] < 0) | (df["maf"] >= 1)).any():
        raise ValueError("curve MAF values must be within [0, 1)")
    if (df["var0"] < 0).any():
        raise ValueError("curve variances must be nonnegative")
    if bounded and ((df["value"] < 0) | (df["value"] > 1)).any():
        raise ValueError("bounded curve observations must be within [0, 1]")
    workflow_log.info("curve pipeline: input validation complete")
    return df


def run_curve_pipeline(
    input_path: str,
    *,
    generate_plots: bool,
    method: CurveMethod | JointCurveMethod = "sigmoid",
    fix_singletons: bool = False,
    log: logging.Logger | None = None,
    plot_prefix: str | None = None,
) -> pl.DataFrame:
    r"""Fit component curves independently or jointly from tabular input.

    **Arguments:**

    - `input_path`: Tab-delimited input path with `maf`, `value`, and `var0` columns.
    - `plot_prefix`: Optional PNG prefix. If omitted, use the input path and original underscore naming.
    - `generate_plots`: When `True`, render one PNG per `var0` group.
    - `fix_singletons`: For joint fits, fix mutation shares with one positive observation to its value.
    - Joint methods `constant_size_cutoff`, `constant_size_smooth`, `growth_cutoff`, `growth_smooth`,
      and `varying_spectrum` require a complete grid of proportions normalized per MAF.
      The pipeline logs warnings for unstable extrapolations across near-optimal fits.
    - `method` (independent): `sigmoid`, `isotonic`, `mono_spline`, `invlog_linear`, `invlog_logit`,
      or `invlog_sigmoid`.
      Two-parameter inverse-log methods fit each component independently and report `a`, `b`;
      zero-frequency limits are `a` (linear) or `expit(a)` (logit), without renormalization.
      `invlog_sigmoid` reports `lower`, `upper`, `a`, `b` and has zero-frequency
      limit `lower + (upper - lower) * expit(a)`.
    - `log`: Optional logger for workflow diagnostics.

    **Returns:**

    - Method-neutral parameter dataframe (`var0`, `method`, `param_name`, `param_value`).

    **Raises:**

    - `FileNotFoundError`: Input path does not exist.
    - `ValueError`: Unknown method, invalid-fit status, or invalid input. Required
      columns must be finite and non-null, with MAF in $[0,1)$, nonnegative
      `var0`, and values in $[0,1]$ except for `invlog_linear`.
    - `RuntimeError`: Non-recoverable fitting failure.
    """
    if method not in get_args(CurveMethod) + get_args(JointCurveMethod):
        raise ValueError(f"unknown curve method: {method!r}")
    if not isinstance(fix_singletons, bool) or (fix_singletons and method not in get_args(JointCurveMethod)):
        raise ValueError("fix_singletons is a boolean option for joint curves only")
    workflow_log = logging.getLogger(__name__) if log is None else log

    df = _read_curve_input(input_path, method != "invlog_linear", workflow_log)
    workflow_log.info("curve pipeline: using method '%s'", method)

    parameter_rows: list[dict[str, str | float]] = []

    workflow_log.info("curve pipeline: starting curve fitting")
    if method in get_args(JointCurveMethod):
        joint = _fit_joint(df, cast(JointCurveMethod, method), fix_singletons, workflow_log)
        maf, variances, values, fit = joint.maf, joint.variances, joint.values, joint.fit
        if generate_plots:
            from mut_var.plotting.curve_plots import render_curve_plot

            positive = maf[maf > 0]
            space = np.geomspace(positive.min(), positive.max(), 200)
            predictions = evaluate_joint_curve_fit(fit, space)
            for j, v in enumerate(variances):
                render_curve_plot(
                    maf=maf,
                    value=values[:, j],
                    maf_space=space,
                    fitted_values=predictions[:, j],
                    title=f"{method} | var_{j} = {v:.6g}",
                    output_path=_plot_path(input_path, plot_prefix, method, f"var_{j}"),
                )
        return joint.parameters
    grouped = df.sort(["var0", "maf"]).group_by("var0", maintain_order=True)
    for component_idx, (variance, df_sub) in enumerate(grouped):
        var0 = _to_scalar_var(variance)
        component_label = f"var_{component_idx}"
        workflow_log.debug("curve pipeline: fitting variance bin var0=%s", var0)
        maf = np.asarray(df_sub["maf"].to_numpy(), dtype=float)
        value = np.asarray(df_sub["value"].to_numpy(), dtype=float)

        fit_solution = fit_curve_model(maf, value, method=cast(CurveMethod, method))
        fit_stats = dict(fit_solution.stats or {})
        if fit_solution.result not in (RESULTS.successful, RESULTS.max_steps_reached):
            reason = _reason_from_solution(fit_solution, var0)
            if fit_solution.result in (RESULTS.invalid_input, RESULTS.empty_subset):
                raise ValueError(reason)
            raise RuntimeError(reason)
        if fit_solution.result == RESULTS.max_steps_reached:
            workflow_log.warning("curve pipeline: max steps reached at var0=%s; using last finite iterate", var0)
        if bool(fit_stats.get("poor_fit")):
            workflow_log.warning(
                "curve pipeline: poor-fit diagnostics at var0=%s (rmse=%.6g, max_abs_error=%.6g, sign_changes=%s)",
                var0,
                float(fit_stats.get("rmse", float("nan"))),
                float(fit_stats.get("max_abs_error", float("nan"))),
                fit_stats.get("data_sign_changes"),
            )

        fit_result = fit_solution.value
        parameter_rows.extend(_parameter_rows(var0, fit_result))

        if generate_plots:
            from mut_var.plotting.curve_plots import render_curve_plot

            workflow_log.debug("curve pipeline: rendering plot for var0=%s", var0)
            positive_maf = maf[maf > 0.0]
            maf_min = float(np.min(positive_maf)) if positive_maf.size > 0 else 1e-12
            maf_max = float(np.max(maf)) if maf.size > 0 else maf_min
            maf_space = np.geomspace(max(maf_min, 1e-12), max(maf_max, maf_min), 200)
            fitted_values = evaluate_curve_fit(fit_result, maf_space)
            out_path = _plot_path(input_path, plot_prefix, method, component_label)
            _ = render_curve_plot(
                maf=maf,
                value=value,
                maf_space=maf_space,
                fitted_values=fitted_values,
                title=f"{method} | {component_label} = {var0:.6g}",
                output_path=out_path,
            )

    workflow_log.info("curve pipeline: curve fitting completed")
    workflow_log.info("curve pipeline: preparing output dataframe")
    param_df = _parameters_dataframe(parameter_rows)
    workflow_log.info("curve pipeline: output dataframe prepared (%d rows)", param_df.height)
    return param_df


__all__ = ["run_curve_pipeline"]
