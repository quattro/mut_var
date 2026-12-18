"""Parse mutvar commands and write workflow results to files or standard output."""

from __future__ import annotations

import argparse as ap
import hashlib
import json
import logging
import sys

from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, cast, get_args, Sequence, TextIO

import polars as pl

from mut_var.numerics import CurveMethod, JointCurveMethod
from mut_var.pipelines import (
    AnalysisArtifacts,
    run_analysis_pipeline,
    run_curve_pipeline,
    run_inference_pipeline,
    run_simulation_pipeline,
)
from mut_var.pipelines.analysis import _fit_models, _validate_scales
from mut_var.pipelines.curve import _read_curve_input
from mut_var.types import InferenceConfig, SimulationConfig

FMT = ap.ArgumentDefaultsHelpFormatter


def get_logger(name: str) -> logging.Logger:
    r"""Create or reuse a stderr logger for CLI diagnostics.

    **Arguments:**

    - `name`: Logger namespace.

    **Returns:**

    - Configured logger with stderr stream handler.

    **Raises:**

    - `ValueError` if a previously configured stream cannot be flushed because it is closed.
    """
    logger = logging.getLogger(name)
    logger.propagate = False
    if not logger.handlers:
        console = logging.StreamHandler(stream=sys.stderr)
        formatter = logging.Formatter(
            fmt="[%(asctime)s - %(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console.setFormatter(formatter)
        logger.addHandler(console)
    else:
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler):
                cast("logging.StreamHandler[Any]", handler).setStream(sys.stderr)
    return logger


def _output_prefix(value: str) -> str:
    """Reject empty prefixes and directory-only paths before appending artifact suffixes."""
    if not value.strip() or not Path(value).name or Path(value).name == ".." or value.endswith("/"):
        raise ap.ArgumentTypeError("expected a file prefix, e.g. results/bmi")
    return value


def _build_infer_subcommand(subparsers: ap._SubParsersAction[ap.ArgumentParser], *, analyze: bool = False) -> None:
    """Register shared inference options and the extra analysis controls when requested."""
    infer = subparsers.add_parser(
        "analyze" if analyze else "infer",
        formatter_class=FMT,
        help="Estimate mutational variance from summary statistics." if analyze else "Run inference pipeline.",
    )
    io_group = infer.add_argument_group("Input/Output")
    io_group.add_argument("sumstats", help="Input summary statistics TSV path.")
    io_group.add_argument(
        "-o",
        "--output",
        type=_output_prefix,
        metavar="PREFIX",
        default="mutvar",
        help="Prefix for all analysis artifacts." if analyze else "Write PREFIX.inference.tsv. Use - for stdout.",
    )

    data_group = infer.add_argument_group("Input Columns")
    data_group.add_argument(
        "--af-col",
        type=str,
        default="effect_allele_frequency",
        help="Column name for effect allele frequency values.",
    )
    data_group.add_argument(
        "--beta-col",
        type=str,
        default="beta",
        help="Column name for effect size estimates.",
    )
    data_group.add_argument(
        "--se-col",
        type=str,
        default="standard_error",
        help="Column name for standard errors.",
    )

    chrom = data_group.add_mutually_exclusive_group()
    chrom.add_argument("--chr-col", help="Chromosome column. Retain human autosomes 1–22 only.")
    chrom.add_argument(
        "--chr-from-var-id", help="Variant ID column. Parse the chromosome before the first colon and keep autosomes."
    )
    model_group = infer.add_argument_group("Model Controls")
    model_group.add_argument(
        "-k",
        "--num-clusters",
        type=int,
        default=30,
        help="Number of baseline mixture components.",
    )
    model_group.add_argument(
        "-m",
        "--max-iter",
        type=int,
        default=100,
        help="Maximum optimizer iterations.",
    )
    model_group.add_argument(
        "--atol",
        type=float,
        default=1e-6,
        help="Absolute convergence tolerance for mix-SQP outer iterations.",
    )
    model_group.add_argument(
        "--rtol",
        type=float,
        default=1e-6,
        help="Relative convergence tolerance for mix-SQP outer iterations.",
    )
    model_group.add_argument(
        "-f",
        "--filter",
        type=float,
        default=1e-8,
        help="Baseline weight threshold for pre-refit component filtering.",
    )
    model_group.add_argument(
        "--constrain-spike",
        action="store_true",
        default=False,
        help="Constrain refit models so the spike component cannot fall below its previous fitted weight.",
    )
    grid_group = infer.add_argument_group("MAF Grid")
    grid_group.add_argument(
        "--lowest",
        type=float,
        default=None,
        help="Minimum MAF grid value. Defaults to the minimum observed MAF in the input data.",
    )
    grid_group.add_argument("--highest", type=float, default=1e-2, help="Maximum MAF grid value.")
    grid_group.add_argument("--num-breaks", type=int, default=10, help="Number of MAF grid breakpoints.")

    infer.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable debug-level logging.",
    )
    if analyze:
        _curve_options(infer, analyze=True)
        loco = infer.add_mutually_exclusive_group()
        loco.add_argument(
            "--loco",
            action="store_true",
            help="Omit each chromosome and refit weights and curves on the full fit's retained variance grid.",
        )
        loco.add_argument(
            "--loco-approx",
            action="store_true",
            help="Estimate chromosome deletions with one quadratic step per fit on the full-data grids.",
        )
        infer.set_defaults(func=run_analysis_cli)
    else:
        infer.set_defaults(func=run_infer_pipeline)


def _build_curve_subcommand(subparsers: ap._SubParsersAction[ap.ArgumentParser]) -> None:
    """Register fitting from a saved inference table."""
    curve = subparsers.add_parser(
        "curve",
        formatter_class=FMT,
        help="Run curve fitting pipeline and optional plotting.",
    )
    io_group = curve.add_argument_group("Input/Output")
    io_group.add_argument("data", help="Input TSV from `mutvar infer`.")
    io_group.add_argument(
        "-o",
        "--output",
        type=_output_prefix,
        metavar="PREFIX",
        default="mutvar",
        help="Write PREFIX.curves.tsv. Use - for stdout.",
    )

    _curve_options(curve, analyze=False)
    curve.set_defaults(func=run_curve_cli_pipeline)


def _curve_options(curve: ap.ArgumentParser, *, analyze: bool) -> None:
    """Share model and scaling flags while restricting analysis to joint fits."""
    curve_group = curve.add_argument_group("Curve Options")
    curve_group.add_argument(
        "--method",
        type=str,
        choices=get_args(JointCurveMethod) if analyze else get_args(CurveMethod) + get_args(JointCurveMethod),
        nargs="+",
        default=["varying_spectrum"],
        help="One or more population models, or one empirical smoother for curve.",
    )
    curve_group.add_argument(
        "--fix-singletons",
        action="store_true",
        help="For joint curves, fix each component with one positive observation to that mutation share.",
    )
    curve_group.add_argument(
        "--no-plots",
        "--fit-only",
        action="store_true",
        default=False,
        help="Skip figure generation.",
    )
    curve_group.add_argument(
        "--mutation-rate",
        type=float,
        required=analyze,
        metavar="RATE",
        help="Per-site rate per generation with --target-size. Otherwise supply the total haploid rate U.",
    )
    curve_group.add_argument(
        "--target-size",
        type=int,
        metavar="SITES",
        help="Number of target sites. Multiplies --mutation-rate to obtain the haploid rate U.",
    )
    curve_group.add_argument(
        "--phenotypic-variance", type=float, help="Phenotypic variance on the effect scale. Requires --mutation-rate."
    )


def _build_simulate_subcommand(subparsers: ap._SubParsersAction[ap.ArgumentParser]) -> None:
    """Register simulation controls and legacy output aliases."""
    simulate = subparsers.add_parser(
        "simulate",
        formatter_class=FMT,
        help="Simulate mixture summary-stat artifacts.",
    )

    output_group = simulate.add_argument_group("Output")
    output_group.add_argument(
        "-o",
        "--output",
        "--output-prefix",
        type=_output_prefix,
        metavar="PREFIX",
        default="mutvar",
        help="Write PREFIX.truth.tsv, PREFIX.observed.tsv and PREFIX.meta.tsv.",
    )
    output_group.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Directory for simulation output files.",
    )

    core_group = simulate.add_argument_group("Core")
    core_group.add_argument(
        "--n-rows",
        type=int,
        default=10000,
        help="Number of rows to simulate.",
    )
    core_group.add_argument("--seed", type=int, default=0, help="PRNG seed.")

    mixture_group = simulate.add_argument_group("Mixture")
    mixture_group.add_argument(
        "--weights",
        type=str,
        default="0.95,0.05",
        help="Comma-delimited mixture weights.",
    )
    mixture_group.add_argument(
        "--log-var-scales",
        type=str,
        default="-8.0,-5.5",
        help="Comma-delimited component log variance scales.",
    )

    link_group = simulate.add_argument_group("Variance Link")
    link_group.add_argument(
        "--variance-link",
        type=str,
        choices=("none", "maf_power", "maf_power_shifted"),
        default="maf_power",
        help="AF-dependent variance link family.",
    )
    link_group.add_argument("--theta", type=float, default=0.5, help="Variance-link exponent.")
    link_group.add_argument("--link-eps", type=float, default=1e-8, help="Positive epsilon for maf_power.")
    link_group.add_argument(
        "--link-shift",
        type=float,
        default=0.0,
        help="Positive shift for maf_power_shifted.",
    )
    link_group.add_argument(
        "--af-clip-min",
        type=float,
        default=1e-4,
        help="AF clipping lower bound before link/SE evaluation.",
    )

    af_group = simulate.add_argument_group("AF Model")
    af_group.add_argument(
        "--af-model",
        type=str,
        choices=("uniform", "beta"),
        default="beta",
        help="Allele-frequency generator family.",
    )
    af_group.add_argument("--af-uniform-low", type=float, default=0.01, help="Uniform AF lower bound.")
    af_group.add_argument("--af-uniform-high", type=float, default=0.5, help="Uniform AF upper bound.")
    af_group.add_argument("--af-beta-a", type=float, default=0.4, help="Beta AF shape parameter a.")
    af_group.add_argument("--af-beta-b", type=float, default=0.4, help="Beta AF shape parameter b.")

    se_group = simulate.add_argument_group("SE Model")
    se_group.add_argument(
        "--se-model",
        type=str,
        choices=("constant", "af_n_scaled"),
        default="af_n_scaled",
        help="Standard-error generator family.",
    )
    se_group.add_argument("--se-constant", type=float, default=0.02, help="Constant SE value.")
    se_group.add_argument("--sample-size", type=float, default=50000.0, help="Effective sample size.")
    se_group.add_argument("--se-scale", type=float, default=1.0, help="SE scaling factor.")

    simulate.add_argument_group("Diagnostics").add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable debug-level logging.",
    )
    simulate.set_defaults(func=run_simulate_cli_pipeline)


def build_parser() -> ap.ArgumentParser:
    r"""Build the command parser without reading the process arguments.

    **Returns:**

    A parser with a required subcommand and a handler for each workflow.

    **Failure Modes:**

    Argument errors are reported at parse time by `run_cli`.
    """
    parser = ap.ArgumentParser(description="", formatter_class=FMT)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _build_infer_subcommand(subparsers, analyze=True)
    _build_infer_subcommand(subparsers)
    _build_curve_subcommand(subparsers)
    _build_simulate_subcommand(subparsers)
    return parser


def _output_target(output_stream: str | Path | TextIO) -> str:
    """Describe a path or open stream in progress logs."""
    if isinstance(output_stream, (str, Path)):
        return "stdout" if str(output_stream) == "-" else str(output_stream)
    if output_stream is sys.stdout:
        return "stdout"
    name = getattr(output_stream, "name", None)
    if isinstance(name, str) and name.strip():
        return name
    return "stream"


def _validate_output_path(input_path: str | Path, output: str | Path | TextIO) -> None:
    """Reject direct, symbolic and hard-link aliases of the input."""
    if not isinstance(output, (str, Path)) or str(output) == "-":
        return
    source, target = Path(input_path), Path(output)
    if source.resolve() == target.resolve() or (source.exists() and target.exists() and source.samefile(target)):
        raise ValueError("Input and output must not refer to the same file.")


def _write_output(frame: pl.DataFrame, output: str | Path | TextIO) -> None:
    """Write a TSV atomically to a path or directly to a caller-owned stream."""
    if not isinstance(output, (str, Path)):
        frame.write_csv(output, separator="\t")
        return
    if str(output) == "-":
        frame.write_csv(sys.stdout, separator="\t")
        return
    with _atomic_path(Path(output)) as temporary:
        with temporary.open("w", encoding="utf-8") as stream:
            frame.write_csv(stream, separator="\t")


@contextmanager
def _atomic_path(target: Path) -> Iterator[Path]:
    """Yield a sibling temporary path and replace the target only on successful exit."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep the temporary file on the target filesystem for atomic replacement.
    with NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _check_targets(source: str, prefix: str, suffixes: list[str]) -> None:
    """Check every requested file for input collisions and existing directories."""
    for suffix in suffixes:
        target = Path(f"{prefix}.{suffix}")
        _validate_output_path(source, target)
        if target.is_dir():
            raise ValueError(f"expected an output file, found a directory: {target}")


def _write_metadata(args: ap.Namespace, metadata: dict) -> None:
    """Record the package version and serializable command options with fit diagnostics."""
    options = {k: v for k, v in vars(args).items() if k != "func"}
    record = dict(metadata, schema_version=1, version=version("mut-var"), options=options)
    with _atomic_path(Path(f"{args.output}.metadata.json")) as tmp:
        tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _inference_stats(path: str, log: logging.Logger) -> dict | None:
    """Recover diagnostics only when the sidecar identifies the exact inference table."""
    if not path.endswith(".inference.tsv"):
        return None
    # Prefixes can be reused. A matching filename alone cannot establish
    # which inference run produced the table.
    sidecar = Path(path.removesuffix(".inference.tsv") + ".metadata.json")
    if not sidecar.is_file():
        return None
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if (
            isinstance(record, dict)
            and record.get("schema_version") == 1
            and record.get("inference_sha256") == hashlib.sha256(Path(path).read_bytes()).hexdigest()
            and isinstance(record.get("inference"), dict)
            and isinstance(record["inference"].get("converged"), bool)
        ):
            return record["inference"]
    except (OSError, ValueError):
        pass
    log.warning("Ignoring incompatible or stale inference metadata at %s", sidecar)
    return None


def _inference_options(args: ap.Namespace) -> dict[str, Any]:
    """Translate shared CLI flags into inference pipeline arguments."""
    return dict(
        af_col=args.af_col,
        beta_col=args.beta_col,
        se_col=args.se_col,
        chr_col=args.chr_col,
        chr_from_var_id=args.chr_from_var_id,
        lowest=args.lowest,
        highest=args.highest,
        num_breaks=args.num_breaks,
        config=InferenceConfig(
            num_clusters=args.num_clusters,
            max_iter=args.max_iter,
            atol=args.atol,
            rtol=args.rtol,
            filter_threshold=args.filter,
            constrain_spike=args.constrain_spike,
        ),
    )


def _haploid_rate(args: ap.Namespace, log: logging.Logger) -> float | None:
    """Resolve CLI units once, leaving the raw inputs intact for metadata."""
    rate = args.mutation_rate
    sites = args.target_size
    if sites is not None:
        if rate is None:
            raise ValueError("--target-size requires --mutation-rate")
        if not 0 < sites <= sys.maxsize:
            raise ValueError("--target-size must be a positive integer within the supported site count range")
        rate *= sites
    _validate_scales(rate, args.phenotypic_variance)
    if sites is not None:
        log.info("Haploid mutation rate U = %g (%g per site × %d sites)", rate, args.mutation_rate, sites)
    elif rate is not None:
        log.info("Using --mutation-rate directly as haploid U = %g (no --target-size supplied)", rate)
    return rate


def _analysis_targets(args: ap.Namespace, source: str) -> None:
    """Validate all requested analysis outputs before starting a fit."""
    if args.output == "-":
        if args.command == "analyze":
            raise ValueError("analyze requires an output prefix")
        return
    names = ["curves.tsv", "predictions.tsv", "summary.tsv", "components.tsv", "metadata.json"]
    if args.command == "analyze":
        names.append("inference.tsv")
    if not args.no_plots:
        names.append("curves.pdf")
    if getattr(args, "loco", False) or getattr(args, "loco_approx", False):
        names.extend(["loco.tsv", "loco.predictions.tsv"])
        if not args.no_plots:
            names.append("loco.pdf")
    _check_targets(source, args.output, names)


def _write_analysis(args: ap.Namespace, result: AnalysisArtifacts, log: logging.Logger) -> int:
    """Write selected parameters to stdout or persist the requested tables and figures."""
    if args.output == "-":
        _write_output(result.curves, "-")
        return 0
    log.info("%s: writing output with prefix '%s'", args.command, args.output)
    prefix = args.output
    summary = result.summary
    if args.target_size is not None:
        # The existing mutation_rate column always holds the U used in the moments.
        summary = summary.with_columns(
            per_site_mutation_rate=pl.lit(args.mutation_rate, dtype=pl.Float64),
            target_size=pl.lit(args.target_size, dtype=pl.Int64),
        )
    tables = {
        "curves": result.curves,
        "predictions": result.predictions,
        "summary": summary,
        "components": result.components,
    }
    if args.command == "analyze":
        tables["inference"] = result.inference
    if result.loco is not None:
        tables["loco"] = result.loco
    if result.loco_predictions is not None:
        tables["loco.predictions"] = result.loco_predictions
    for name, table in tables.items():
        _write_output(table, f"{prefix}.{name}.tsv")
    source = Path(f"{prefix}.inference.tsv" if args.command == "analyze" else args.data)
    _write_metadata(args, dict(result.metadata, inference_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    # Keep Matplotlib and its font cache out of table-only workflows.
    if not args.no_plots:
        from matplotlib import pyplot as plt

        from mut_var.plotting import plot_curves, plot_loco

        def save(fig, name):
            """Close the figure even if rendering or replacing the PDF fails."""
            try:
                with _atomic_path(Path(f"{prefix}.{name}.pdf")) as temporary:
                    fig.savefig(temporary, bbox_inches="tight")
            finally:
                plt.close(fig)

        save(plot_curves(result.predictions), "curves")
        if result.loco is not None:
            save(plot_loco(result.loco), "loco")
    if result.loco is not None and (result.loco["status"] == "failed").all():
        log.error("All LOCO estimates failed. See %s.loco.tsv", prefix)
        return 1
    return 0


def run_analysis_cli(args: ap.Namespace, log: logging.Logger) -> int:
    r"""Run inference, curve estimation and optional chromosome deletions.

    **Arguments:**

    - `args`: Parsed analyze options including a mutation rate and optional target size in sites.
    - `log`: Diagnostic logger.

    **Returns:**

    Exit code 0 after writing the requested tables and optional figures.

    **Failure Modes:**

    Invalid input returns 2. Runtime failures and failure of every chromosome
    deletion return 1. Partial deletion failures retain diagnostic rows and return 0.
    """
    try:
        _analysis_targets(args, args.sumstats)
        rate = _haploid_rate(args, log)
        if rate is None:
            raise ValueError("analyze requires --mutation-rate")
        result = run_analysis_pipeline(
            args.sumstats,
            **_inference_options(args),
            log=log,
            methods=args.method,
            mutation_rate=rate,
            phenotypic_variance=args.phenotypic_variance,
            fix_singletons=args.fix_singletons,
            loco=args.loco,
            loco_approx=args.loco_approx,
        )
        return _write_analysis(args, result, log)
    except (ValueError, FileNotFoundError) as exc:
        log.error(str(exc))
        return 2
    except (RuntimeError, OSError, pl.exceptions.PolarsError) as exc:
        log.error(str(exc))
        return 1


def _parse_comma_floats(raw: str, field: str) -> tuple[float, ...]:
    """Parse simulation vectors without silently discarding empty fields."""
    text = raw.strip()
    if not text:
        raise ValueError(f"{field} must be a non-empty comma-delimited float list")

    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"{field} must not contain empty comma-delimited entries")

    try:
        return tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"{field} must contain only comma-delimited floats") from exc


def run_infer_pipeline(args: ap.Namespace, log: logging.Logger) -> int:
    r"""Run the CLI inference workflow.

    **Arguments:**

    - `args`: Parsed arguments. Output defaults to `mutvar.inference.tsv` in the working directory.
    - `log`: Logger used for diagnostics.

    **Returns:**

    Exit code 0 on success. Each output table is replaced atomically.

    **Failure Modes:**

    Input errors, including output aliases of the input, return 2.
    Runtime failures return 1.
    """
    try:
        output = "-" if args.output == "-" else f"{args.output}.inference.tsv"
        _validate_output_path(args.sumstats, output)
        log.info("infer: loading data from '%s'", args.sumstats)
        log.info("infer: starting inference pipeline")
        if output != "-":
            _check_targets(args.sumstats, args.output, ["metadata.json"])
        diagnostics: dict[str, Any] = {}
        result_df = run_inference_pipeline(args.sumstats, **_inference_options(args), diagnostics=diagnostics, log=log)
        log.info("infer: inference pipeline completed")
        log.info("infer: writing output to '%s'", _output_target(output))
        _write_output(result_df, output)
        if output != "-":
            diagnostics["options"] = {k: v for k, v in vars(args).items() if k != "func"}
            _write_metadata(
                args,
                {"inference": diagnostics, "inference_sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest()},
            )
        log.info("infer: finished writing output")
    except (ValueError, FileNotFoundError) as exc:
        log.error(str(exc))
        return 2
    except (RuntimeError, OSError) as exc:
        log.error(str(exc))
        return 1

    return 0


def run_curve_cli_pipeline(args: ap.Namespace, log: logging.Logger) -> int:
    r"""Run the CLI curve-fitting workflow.

    **Arguments:**

    - `args`: Parsed curve options. Joint models accept a mutation rate and optional target size in sites.
      Output defaults to `mutvar.curves.tsv` in the working directory.
    - `log`: Logger used for diagnostics.

    **Returns:**

    Exit code 0 on success. Each output table is replaced atomically.

    **Failure Modes:**

    Input errors, including output aliases of the input, return 2.
    Runtime failures return 1.
    """
    try:
        output = "-" if args.output == "-" else f"{args.output}.curves.tsv"
        _validate_output_path(args.data, output)
        rate = _haploid_rate(args, log)
        log.info("curve: starting curve pipeline")
        if all(method in get_args(JointCurveMethod) for method in args.method):
            _analysis_targets(args, args.data)
            frame = _read_curve_input(args.data, True, log)
            result = _fit_models(
                frame,
                args.method,
                args.fix_singletons,
                rate,
                args.phenotypic_variance,
                log,
                _inference_stats(args.data, log),
            )
            return _write_analysis(args, result, log)
        if len(args.method) != 1 or rate is not None:
            raise ValueError("choose one empirical method without mutation scaling or use population models")
        fit_df = run_curve_pipeline(
            args.data,
            generate_plots=not args.no_plots,
            plot_prefix="mutvar" if args.output == "-" else args.output,
            fix_singletons=args.fix_singletons,
            method=args.method[0],
            log=log,
        )
        log.info("curve: curve pipeline completed")
        log.info("curve: writing output to '%s'", _output_target(output))
        _write_output(fit_df, output)
        log.info("curve: finished writing output")
    except (ValueError, FileNotFoundError) as exc:
        log.error(str(exc))
        return 2
    except (RuntimeError, OSError) as exc:
        log.error(str(exc))
        return 1

    return 0


def run_simulate_cli_pipeline(args: ap.Namespace, log: logging.Logger) -> int:
    r"""Run the CLI simulation workflow.

    **Arguments:**

    - `args`: Parsed CLI arguments. The default output prefix is `mutvar`.
    - `log`: Logger used for diagnostics.

    **Returns:**

    Exit code 0 after writing truth, observation and metadata tables.

    **Failure Modes:**

    Invalid settings return 2. Runtime failures return 1.
    """
    try:
        log.info("simulate: validating args")
        if args.output == "-":
            raise ValueError("simulate requires a file prefix for its three output tables")
        prefix = Path(args.output_dir) / args.output

        weights = _parse_comma_floats(args.weights, "weights")
        log_var_scales = _parse_comma_floats(args.log_var_scales, "log_var_scales")

        simulation_config = SimulationConfig(
            n_rows=args.n_rows,
            seed=args.seed,
            weights=weights,
            log_var_scales=log_var_scales,
            variance_link=args.variance_link,
            theta=args.theta,
            link_eps=args.link_eps,
            link_shift=args.link_shift,
            af_clip_min=args.af_clip_min,
            af_model=args.af_model,
            af_uniform_low=args.af_uniform_low,
            af_uniform_high=args.af_uniform_high,
            af_beta_a=args.af_beta_a,
            af_beta_b=args.af_beta_b,
            se_model=args.se_model,
            se_constant=args.se_constant,
            sample_size=args.sample_size,
            se_scale=args.se_scale,
        )

        log.info("simulate: running pipeline")
        artifacts = run_simulation_pipeline(config=simulation_config, log=log)

        log.info("simulate: writing outputs")
        _write_output(artifacts.truth, f"{prefix}.truth.tsv")
        _write_output(artifacts.observed, f"{prefix}.observed.tsv")
        _write_output(artifacts.metadata, f"{prefix}.meta.tsv")
        return 0
    except (ValueError, FileNotFoundError) as exc:
        log.error(str(exc))
        return 2
    except (RuntimeError, OSError) as exc:
        log.error(str(exc))
        return 1


def run_cli(argv: Sequence[str] | None = None) -> int:
    r"""CLI entrypoint used by console scripts.

    **Arguments:**

    - `argv`: Optional argument vector; defaults to `sys.argv[1:]`.

    **Returns:**

    The selected command's exit code, or 0 when displaying help.

    **Failure Modes:**

    Usage and input errors return 2. Workflow failures return 1.
    """
    raw_args = sys.argv[1:] if argv is None else list(argv)
    log = get_logger(__name__)
    log.setLevel(logging.INFO)
    try:
        args = build_parser().parse_args(raw_args)
        if getattr(args, "verbose", False):
            log.setLevel(logging.DEBUG)
        log.debug("cli: parsed args for command '%s'", getattr(args, "command", "unknown"))
        return args.func(args, log)
    except (ValueError, FileNotFoundError) as exc:
        log.error(str(exc))
        return 2
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 1


if __name__ == "__main__":
    sys.exit(run_cli())
