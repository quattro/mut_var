"""Autosomal deletion estimates and diagnostics."""

from __future__ import annotations

import logging

from collections.abc import Callable

import numpy as np
import polars as pl

from mut_var.numerics import evaluate_joint_curve_fit, JointCurveMethod
from mut_var.numerics.loco import _jackknife_se, _quadratic_paths
from mut_var.numerics.mixture_fit import FitState
from mut_var.pipelines.artifacts import AnalysisArtifacts
from mut_var.pipelines.curve import _JointFit
from mut_var.pipelines.inference import _SPIKE_PRIOR_COUNT

_Infer = Callable[[int], tuple[pl.DataFrame, bool]]
_Estimate = Callable[[pl.DataFrame, JointCurveMethod, bool], tuple[dict, _JointFit]]


def _quadratic_inference(
    state: FitState, af: np.ndarray, chrom: np.ndarray, frame: pl.DataFrame, stats: dict, constrain_spike: bool
) -> tuple[_Infer, dict]:
    """Prepare all deletion paths once and expose each in the full inference table layout."""
    grid = np.asarray(stats["maf_grid"])
    base = state.initial_params.pi
    template = frame.sort("maf", "var0")
    weights = template["value"].to_numpy().reshape(-1, len(base))
    # The baseline is emitted only when its MAF lies below the first threshold.
    # The QP path always needs it, even if the table begins with a refit.
    centers = np.vstack([base, weights[-len(grid) :]])
    prior = np.zeros_like(base)
    prior[0] = _SPIKE_PRIOR_COUNT
    paths = _quadratic_paths(state.likelihood_matrix, af, chrom, grid, centers, prior, constrain_spike)

    def infer(c: int) -> tuple[pl.DataFrame, bool]:
        """Restore the same baseline inclusion rule used by the full-data table."""
        sol = paths[c]
        if not sol.ok:
            raise RuntimeError((sol.stats or {}).get("reason", sol.result.value))
        values = sol.value[-len(weights) :].ravel()
        return template.with_columns(value=pl.Series(values)), stats["converged"]

    return infer, {str(c): sol.stats for c, sol in paths.items()}


def _deletion_predictions(c: int, frame: pl.DataFrame, fit: _JointFit, grid: pl.DataFrame) -> pl.DataFrame:
    """Evaluate on full-data keys and keep missing observed thresholds distinct from zeros."""
    frequencies = grid["maf"].unique().sort().to_numpy()
    prediction = evaluate_joint_curve_fit(fit.fit, frequencies)
    supported = pl.DataFrame(
        {
            "maf": np.repeat(frequencies, len(fit.variances)),
            "var0": np.tile(fit.variances, len(frequencies)),
            "predicted": prediction.ravel(),
        }
    )
    observed = frame.select("maf", "var0", observed="value")
    keys = ["maf", "var0"]
    return (
        grid.join(observed, on=keys, how="left", maintain_order="left")
        .join(supported, on=keys, how="left", maintain_order="left")
        .with_columns(
            chromosome=pl.lit(c, dtype=pl.Int64),
            method=pl.lit(fit.fit.method),
            predicted=pl.col("predicted").fill_null(0.0),
            extrapolated=pl.col("maf") < float(fit.maf.min()),
        )
    )


def _run_loco(
    chrom: np.ndarray,
    result: AnalysisArtifacts,
    infer: _Infer,
    estimate: _Estimate,
    log: logging.Logger,
    approximate: bool,
) -> AnalysisArtifacts:
    """Collect aligned deletion curves and preserve a diagnostic row for each failure."""
    result.metadata.update(
        loco_variance_grid="full_data_retained",
        jackknife_weight="n_excluded",
        loco_method="quadratic" if approximate else "exact",
    )
    grid = result.predictions.select("maf", "var0").unique().sort("maf", "var0")
    replicas = []
    rows = []
    groups, counts = np.unique(chrom, return_counts=True)
    for c, count in zip(groups.tolist(), counts.tolist(), strict=True):
        log.info("LOCO: excluding chr%d (%d variants)", c, count)
        error = None
        try:
            frame, inference_converged = infer(c)
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            error = str(exc) or type(exc).__name__
        for ref in result.summary.iter_rows(named=True):
            method = ref["method"]
            row = {"chromosome": c, "method": method, "n_excluded": count, "n_retained": len(chrom) - count}
            reason = error
            if reason is None:
                try:
                    summary, fit = estimate(frame, method, inference_converged)
                    replicas.append(_deletion_predictions(c, frame, fit, grid))
                except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    reason = str(exc) or type(exc).__name__
            if reason is not None:
                log.warning("LOCO FAILED for chr%d (%s). %s. Estimates recorded as missing.", c, method, reason)
                row.update(status="failed", failure_reason=reason)
            else:
                vm = summary["mutational_variance"]
                baseline = ref["mutational_variance"]
                delta = vm - baseline
                converged = summary["inference_converged"] and summary["converged"]
                unstable = summary["unstable_extrapolation"]
                bound = summary["at_bound"]
                row.update(
                    mutational_variance=vm,
                    mutational_heritability=summary["mutational_heritability"],
                    delta=delta,
                    relative_delta=delta / baseline if baseline else None,
                    # One quadratic update cannot certify convergence of the deleted likelihood.
                    converged=None if approximate and converged else converged,
                    at_bound=bound,
                    unstable_extrapolation=unstable,
                    status=("approximate" if approximate else "successful") if converged else "max_steps_reached",
                )
                if not converged or unstable or bound:
                    log.warning(
                        "LOCO chr%d (%s) converged=%s, unstable=%s, at_bound=%s", c, method, converged, unstable, bound
                    )
            rows.append(row)
    table = pl.DataFrame(
        rows,
        schema={
            "chromosome": pl.Int64,
            "method": pl.String,
            "n_excluded": pl.Int64,
            "n_retained": pl.Int64,
            "mutational_variance": pl.Float64,
            "mutational_heritability": pl.Float64,
            "delta": pl.Float64,
            "relative_delta": pl.Float64,
            "converged": pl.Boolean,
            "at_bound": pl.Boolean,
            "unstable_extrapolation": pl.Boolean,
            "status": pl.String,
            "failure_reason": pl.String,
        },
    )
    _warn_loco(table, log)
    # Preserve a stable output schema even if every deletion fails.
    columns = ["chromosome", *result.predictions.columns]
    deleted = (
        pl.concat(replicas)
        if replicas
        else result.predictions.clear().with_columns(chromosome=pl.lit(None, dtype=pl.Int64))
    ).select(columns)
    return _with_uncertainty(result, table, deleted)


def _warn_loco(table: pl.DataFrame, log: logging.Logger) -> None:
    """Report all problematic chromosome and method combinations together."""
    problems = []
    for label, expr in [
        ("Failed", pl.col("status") == "failed"),
        ("Unconverged", ~pl.col("converged")),
        ("Unstable extrapolation", pl.col("unstable_extrapolation")),
        ("At bound", pl.col("at_bound")),
    ]:
        entries = table.filter(expr)
        if entries.height:
            names = ", ".join(f"chr{c}/{m}" for c, m in entries.select("chromosome", "method").iter_rows())
            problems.append(f"{label} ({entries.height}/{table.height}) — {names}")
    if problems:
        log.warning(
            "\n%s\nLOCO ANALYSIS COMPLETED WITH WARNINGS\n%s\nInspect LOCO results before interpretation.\n%s",
            "=" * 58,
            "\n".join(problems),
            "=" * 58,
        )


def _with_uncertainty(result: AnalysisArtifacts, table: pl.DataFrame, replicas: pl.DataFrame) -> AnalysisArtifacts:
    """Attach count-weighted SEs only where all chromosome estimates are available."""
    summaries = []
    predictions = []
    for summary in result.summary.partition_by("method", maintain_order=True):
        method = summary["method"].item()
        rows = table.filter(pl.col("method") == method).sort("chromosome")
        full = result.predictions.filter(pl.col("method") == method).sort("maf", "var0")
        counts = rows["n_excluded"].to_numpy()
        complete = rows["mutational_variance"].null_count() == 0
        # Approximate rows leave convergence blank. Their status records the
        # approximation separately from warnings about a failed optimizer.
        flags = (~rows["converged"].fill_null(True) | rows["unstable_extrapolation"] | rows["at_bound"]).any()
        flags = (
            flags
            or not (summary["inference_converged"].item() and summary["converged"].item())
            or summary["at_bound"].item()
            or summary["unstable_extrapolation"].item()
        )
        status = "provisional" if flags else "complete"
        vm_se = None
        h_se = None
        obs_se = np.full(full.height, np.nan)
        pred_se = np.full(full.height, np.nan)
        if complete:
            vm_se = float(
                _jackknife_se(summary["mutational_variance"].to_numpy(), rows["mutational_variance"].to_numpy(), counts)
            )
            vp = summary["phenotypic_variance"].item()
            if vp is not None:
                h_se = vm_se / vp
            curves = replicas.filter(pl.col("method") == method).sort("chromosome", "maf", "var0")
            expected = rows.select("chromosome").join(
                full.select("maf", "var0"), how="cross", maintain_order="left_right"
            )
            if not curves.select(expected.columns).equals(expected):
                raise ValueError(f"misaligned deletion predictions for {method}")
            # Replicates use the full prediction grid. A missing observed threshold
            # stays null rather than interpolating an observation for its SE.
            for name, dst in (("predicted", pred_se), ("observed", obs_se)):
                deleted = curves[name].to_numpy().reshape(len(counts), full.height)
                dst[:] = _jackknife_se(full[name].to_numpy(), deleted, counts)
        summaries.append(
            summary.with_columns(
                mutational_variance_se=pl.lit(vm_se, dtype=pl.Float64),
                mutational_heritability_se=pl.lit(h_se, dtype=pl.Float64),
                jackknife_status=pl.lit(status if complete else "incomplete"),
            )
        )
        predictions.append(
            full.with_columns(
                observed_se=pl.Series(obs_se, nan_to_null=True), predicted_se=pl.Series(pred_se, nan_to_null=True)
            ).with_columns(
                lower_95=(pl.col("predicted") - 1.96 * pl.col("predicted_se")).clip(0, 1),
                upper_95=(pl.col("predicted") + 1.96 * pl.col("predicted_se")).clip(0, 1),
            )
        )
    prediction = pl.concat(predictions)
    shares = prediction.filter(pl.col("maf") == 0).select("method", "var0", mutation_proportion_se="predicted_se")
    components = result.components.join(shares, on=["method", "var0"], how="left", maintain_order="left")
    return result._replace(
        loco=table,
        loco_predictions=replicas,
        summary=pl.concat(summaries),
        components=components,
        predictions=prediction,
    )
