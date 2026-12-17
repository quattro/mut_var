"""Sequential autosomal deletion estimates, without jackknife standard errors."""

from __future__ import annotations

import logging

from collections.abc import Callable

import numpy as np
import polars as pl

from mut_var.numerics import JointCurveMethod
from mut_var.pipelines.artifacts import InferenceArrays


def _run_loco(
    arrays: InferenceArrays,
    chrom: np.ndarray,
    reference: pl.DataFrame,
    infer: Callable[[InferenceArrays], tuple[pl.DataFrame, dict]],
    estimate: Callable[[pl.DataFrame, JointCurveMethod, bool], dict],
    log: logging.Logger,
) -> pl.DataFrame:
    """Refit each autosomal deletion and retain an explicit row for every failed estimate."""
    rows = []
    for c in np.unique(chrom):
        mask = chrom != c
        retained = int(mask.sum())
        log.info("LOCO: excluding chr%d (%d variants)", c, len(mask) - retained)
        error = None
        try:
            frame, stats = infer(InferenceArrays(*(col[mask] for col in arrays)))
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            error = str(exc) or type(exc).__name__
        for ref in reference.iter_rows(named=True):
            method = ref["method"]
            row = {"chromosome": int(c), "method": method, "n_excluded": len(mask) - retained, "n_retained": retained}
            reason = error
            if reason is None:
                try:
                    summary = estimate(frame, method, stats["converged"])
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
                    converged=converged,
                    at_bound=bound,
                    unstable_extrapolation=unstable,
                    status="successful" if converged else "max_steps_reached",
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
            problems.append(f"{label} ({entries.height}/{len(rows)}) — {names}")
    if problems:
        log.warning(
            "\n%s\nLOCO ANALYSIS COMPLETED WITH WARNINGS\n%s\nInspect LOCO results before interpretation.\n%s",
            "=" * 58,
            "\n".join(problems),
            "=" * 58,
        )
    return table
