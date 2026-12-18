"""Compose validated inference, population-genetic fits and mutational moments."""

from __future__ import annotations

import logging

from collections.abc import Sequence
from numbers import Real
from typing import get_args

import numpy as np
import polars as pl

from mut_var.io import _load_observations
from mut_var.numerics import evaluate_joint_curve_fit, JointCurveMethod
from mut_var.numerics.mixture_fit import _inference_config_error
from mut_var.pipelines.artifacts import AnalysisArtifacts, InferenceArrays, SummaryArtifacts
from mut_var.pipelines.curve import _fit_joint, _JointFit
from mut_var.pipelines.inference import _infer_arrays
from mut_var.pipelines.loco import _quadratic_inference, _run_loco
from mut_var.types import InferenceConfig


def _validate_scales(mutation_rate: float | None, phenotypic_variance: float | None) -> None:
    """Check positive finite scales and require a mutation rate when scaling by phenotype variance."""
    for name, value in (("mutation_rate", mutation_rate), ("phenotypic_variance", phenotypic_variance)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    if phenotypic_variance is not None and mutation_rate is None:
        raise ValueError("--phenotypic-variance requires --mutation-rate")


def _validate_methods(methods: Sequence[JointCurveMethod], fix_singletons: bool) -> None:
    """Require distinct joint models and an explicit boolean singleton policy."""
    if not methods or any(m not in get_args(JointCurveMethod) for m in methods):
        raise ValueError("choose at least one population-genetic curve method")
    if len(set(methods)) != len(methods):
        raise ValueError("each curve method must be supplied once")
    if not isinstance(fix_singletons, bool):
        raise ValueError("fix_singletons must be boolean")


def summarize_mutational_effects(
    parameters: pl.DataFrame, *, mutation_rate: float | None = None, phenotypic_variance: float | None = None
) -> SummaryArtifacts:
    r"""Calculate additive diploid mutational moments from selected joint curve parameters.

    **Arguments:**

    - `parameters`: Parameter rows from one or more population-genetic fits, one fit per method.
    - `mutation_rate`: Optional positive haploid rate $U$ per generation for the retained target.
    - `phenotypic_variance`: Optional positive $V_P$ on the effect scale, requiring $U$.

    **Returns:**

    Summary and component tables. $V_M=2U\sum_k p_k\sigma_k^2$ and $h_M^2=V_M/V_P$.
    Missing scales yield null estimates. Fractions are null for a zero second moment.

    **Raises:**

    - `ValueError` for invalid scales, unsupported methods or malformed parameter rows.
    """
    _validate_scales(mutation_rate, phenotypic_variance)
    fields = ["method", "var0", "param_name", "param_value"]
    if not parameters.height or not set(fields).issubset(parameters.columns):
        raise ValueError("expected nonempty method, var0, param_name and param_value columns")
    summaries = []
    components = []
    # A shared transition has no variance. Keep it outside the component
    # mapping so it cannot contribute to the weighted second moment.
    for frame in parameters.select(fields).partition_by("method", maintain_order=True):
        method = frame["method"][0]
        if method not in get_args(JointCurveMethod):
            raise ValueError(f"cannot summarize empirical or unknown model {method!r}")
        grid: dict[float, dict[str, float]] = {}
        transition = None
        for _, v, key, val in frame.iter_rows():
            if not isinstance(val, Real) or not np.isfinite(val) or val < 0:
                raise ValueError("joint parameters must be finite and nonnegative")
            if key == "transition_maf":
                if v is not None or transition is not None or method != "varying_spectrum" or val <= 0:
                    raise ValueError("invalid shared transition_maf")
                transition = float(val)
                continue
            if (
                not isinstance(v, Real)
                or not np.isfinite(v)
                or v < 0
                or key not in ("selection", "mutation_proportion")
            ):
                raise ValueError("invalid variance or joint parameter name")
            row = grid.setdefault(float(v), {})
            if key in row:
                raise ValueError(f"duplicate {key} for var0={v}")
            row[key] = float(val)
        if not grid or any(len(r) != 2 for r in grid.values()) or (method == "varying_spectrum" and transition is None):
            raise ValueError("incomplete joint parameter rows")
        prob = {v: r["mutation_proportion"] for v, r in grid.items()}
        if not np.isclose(sum(prob.values()), 1, rtol=0, atol=1e-8) or max(prob.values()) > 1:
            raise ValueError("mutation proportions must sum to one")
        moment = sum(v * p for v, p in prob.items())

        def scaled(x: float) -> tuple[float | None, float | None]:
            """Convert a second moment or component contribution to the requested diploid scales."""
            vm = None if mutation_rate is None else 2 * mutation_rate * x
            h = None if vm is None or phenotypic_variance is None else vm / phenotypic_variance
            if any(z is not None and not np.isfinite(z) for z in (x, vm, h)):
                raise ValueError("non-finite mutational moment or scaled estimate")
            return vm, h

        vm, h = scaled(moment)
        summaries.append(
            (method, mutation_rate, phenotypic_variance, len(grid), prob.get(0.0, 0.0), moment, vm, h, transition)
        )
        for v in sorted(grid):
            x = v * prob[v]
            components.append((method, v, prob[v], grid[v]["selection"], x, *scaled(x), x / moment if moment else None))
    scaling = {"mutational_variance": pl.Float64, "mutational_heritability": pl.Float64}
    summary = pl.DataFrame(
        summaries,
        orient="row",
        schema={
            "method": pl.String,
            "mutation_rate": pl.Float64,
            "phenotypic_variance": pl.Float64,
            "num_components": pl.Int64,
            "null_proportion": pl.Float64,
            "mean_squared_effect": pl.Float64,
            **scaling,
            "transition_maf": pl.Float64,
        },
    )
    component_table = pl.DataFrame(
        components,
        orient="row",
        schema={
            "method": pl.String,
            "var0": pl.Float64,
            "mutation_proportion": pl.Float64,
            "selection": pl.Float64,
            "mean_squared_effect_contribution": pl.Float64,
            **scaling,
            "contribution_fraction": pl.Float64,
        },
    )
    return SummaryArtifacts(summary, component_table)


def _predictions(joint: _JointFit) -> pl.DataFrame:
    """Combine measured thresholds, a dense positive grid and the exact zero-frequency limit."""
    t = joint.maf
    # Include all measured thresholds without rounding and the exact zero limit.
    positive = t[t > 0]
    space = np.unique(np.r_[0.0, t, np.geomspace(min(1e-8, positive.min()), positive.max(), 300)])
    pred = evaluate_joint_curve_fit(joint.fit, space)
    obs = np.full_like(pred, np.nan)
    # Leave interpolated points null so plots show only measured thresholds as observations.
    obs[np.searchsorted(space, t)] = joint.values
    k = len(joint.variances)
    return pl.DataFrame(
        {
            "method": [joint.fit.method] * pred.size,
            "maf": np.repeat(space, k),
            "var0": np.tile(joint.variances, len(space)),
            "observed": pl.Series(obs.ravel(), nan_to_null=True),
            "predicted": pred.ravel(),
            "extrapolated": np.repeat(space < t.min(), k),
        }
    )


def _summarize_fit(
    joint: _JointFit, mutation_rate: float | None, phenotypic_variance: float | None, inference_converged: bool | None
) -> SummaryArtifacts:
    """Attach solver flags and observed-grid residual diagnostics to one model summary."""
    tables = summarize_mutational_effects(
        joint.parameters, mutation_rate=mutation_rate, phenotypic_variance=phenotypic_variance
    )
    stats = joint.stats
    residual = evaluate_joint_curve_fit(joint.fit, joint.maf) - joint.values
    summary = tables.summary.with_columns(
        inference_converged=pl.lit(inference_converged, dtype=pl.Boolean),
        converged=pl.lit(stats["converged"]),
        at_bound=pl.lit(stats["at_bound"]),
        unstable_extrapolation=pl.lit(bool(stats["unstable_components"])),
        mean_cross_entropy=pl.lit(stats["cross_entropy"] / len(joint.maf)),
        rmse=pl.lit(float(np.sqrt(np.mean(residual**2)))),
    )
    return SummaryArtifacts(summary, tables.components)


def _fit_models(
    frame: pl.DataFrame,
    methods: Sequence[JointCurveMethod],
    fix_singletons: bool,
    mutation_rate: float | None,
    phenotypic_variance: float | None,
    log: logging.Logger,
    inference_stats: dict | None = None,
) -> AnalysisArtifacts:
    """Fit each requested model to the same inference table and collect its selected estimates."""
    _validate_methods(methods, fix_singletons)
    _validate_scales(mutation_rate, phenotypic_variance)
    fits = [_fit_joint(frame, m, fix_singletons, log) for m in methods]
    summaries = [
        _summarize_fit(
            f, mutation_rate, phenotypic_variance, None if inference_stats is None else inference_stats["converged"]
        )
        for f in fits
    ]
    metadata: dict[str, object] = {
        "schema_version": 1,
        "methods": list(methods),
        "mutation_rate": mutation_rate,
        "phenotypic_variance": phenotypic_variance,
        "fix_singletons": fix_singletons,
        "inference": inference_stats,
        "fits": {f.fit.method: f.stats for f in fits},
    }
    return AnalysisArtifacts(
        frame,
        pl.concat([f.parameters for f in fits]),
        pl.concat([_predictions(f) for f in fits]),
        pl.concat([s.summary for s in summaries]),
        pl.concat([s.components for s in summaries]),
        metadata,
    )


def run_analysis_pipeline(
    path: str,
    *,
    mutation_rate: float,
    phenotypic_variance: float | None = None,
    methods: Sequence[JointCurveMethod] = ("varying_spectrum",),
    fix_singletons: bool = False,
    af_col: str = "effect_allele_frequency",
    beta_col: str = "beta",
    se_col: str = "standard_error",
    chr_col: str | None = None,
    chr_from_var_id: str | None = None,
    loco: bool = False,
    loco_approx: bool = False,
    lowest: float | None = None,
    highest: float = 0.01,
    num_breaks: int = 10,
    config: InferenceConfig | None = None,
    log: logging.Logger | None = None,
) -> AnalysisArtifacts:
    r"""Fit mutation distributions and estimate mutational variance from a summary-statistics TSV.

    **Arguments:**

    - `path`, `af_col`, `beta_col`, `se_col`: Input path and column names.
    - `mutation_rate`, `phenotypic_variance`: Required haploid rate and optional phenotype variance.
    - `methods`, `fix_singletons`: Joint models and optional singleton constraint.
    - `chr_col`, `chr_from_var_id`: Direct chromosome or colon-delimited ID column. Either filters to autosomes.
    - `loco`: Refit weights and curves per chromosome deletion on the full fit’s retained variance grid.
      Requires chromosome information.
    - `loco_approx`: Use one quadratic update per deletion and threshold instead of exact LOCO.
    - `lowest`, `highest`, `num_breaks`, `config`: Inference grid and optimization settings.
    - `log`: Optional workflow logger.

    **Returns:**

    Selected fits, inference, predictions, summaries and metadata. Either LOCO mode adds
    deletion rows, per-deletion predictions and count-weighted jackknife standard errors.
    Failed deletions retain a reason and null estimates. No file or plot output.

    **Raises:**

    - `ValueError` or `FileNotFoundError` for invalid inputs or a missing file.
    - `RuntimeError` for failed full-data optimization.
    """
    logger = log or logging.getLogger(__name__)
    if mutation_rate is None:
        raise ValueError("analyze requires a mutation rate")
    _validate_scales(mutation_rate, phenotypic_variance)
    _validate_methods(methods, fix_singletons)
    if not isinstance(loco, bool) or not isinstance(loco_approx, bool) or (loco and loco_approx):
        raise ValueError("choose at most one of --loco and --loco-approx")
    use_loco = loco or loco_approx
    if use_loco and not (chr_col or chr_from_var_id):
        option = "--loco-approx" if loco_approx else "--loco"
        raise ValueError(f"{option} requires --chr-col or --chr-from-var-id")
    cfg = config if config is not None else InferenceConfig(num_clusters=30)
    error = _inference_config_error(cfg)
    if error:
        raise ValueError(error)
    arrays, chrom, total = _load_observations(path, af_col, beta_col, se_col, chr_col, chr_from_var_id, logger)
    if use_loco and (chrom is None or chrom.min() == chrom.max()):
        raise ValueError("LOCO needs at least two retained chromosomes")

    frame, stats, state = _infer_arrays(arrays, cfg, lowest, highest, num_breaks, logger)
    if not use_loco:
        # Release the full likelihood matrix before fitting curves.
        del state
    stats.update(n_input=total, n_retained=len(arrays.af), n_excluded=total - len(arrays.af), config=cfg._asdict())
    result = _fit_models(frame, methods, fix_singletons, mutation_rate, phenotypic_variance, logger, stats)
    if not use_loco or chrom is None:
        return result

    if loco_approx:
        logger.info("LOCO: computing quadratic deletion paths")
        infer, diagnostics = _quadratic_inference(state, arrays.af, chrom, frame, stats, cfg.constrain_spike)
        result.metadata["loco_diagnostics"] = diagnostics
    else:

        def infer(c: int) -> tuple[pl.DataFrame, bool]:
            """Refit baseline and threshold weights on the retained likelihood columns."""
            mask = chrom != c
            subset = InferenceArrays(*(col[mask] for col in arrays))
            fixed = state._replace(likelihood_matrix=state.likelihood_matrix[mask])
            table, diagnostics, _ = _infer_arrays(subset, cfg, lowest, highest, num_breaks, logger, fixed)
            return table, diagnostics["converged"]

    def estimate(df: pl.DataFrame, method: JointCurveMethod, converged: bool) -> tuple[dict, _JointFit]:
        """Fit the supported components and summarize one chromosome deletion."""
        # Selection is unidentified for components absent at every threshold.
        # Their zero contributions are restored on the common prediction grid.
        active = df.filter(pl.col("value").max().over("var0") > 0)
        fit = _fit_joint(active, method, fix_singletons, logger)
        summary = _summarize_fit(fit, mutation_rate, phenotypic_variance, converged)
        return summary.summary.row(0, named=True), fit

    return _run_loco(chrom, result, infer, estimate, logger, loco_approx)
