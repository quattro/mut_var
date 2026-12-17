"""Time the path-based inference pipeline and optionally compare a saved reference run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from mut_var import __version__, InferenceConfig, run_inference_pipeline


class RuntimeBenchmarkConfig(NamedTuple):
    """Synthetic workload, solver settings and optional comparison threshold."""

    seed: int
    num_rows: int
    num_clusters: int
    max_iter: int
    num_breaks: int
    lowest: float
    highest: float
    filter_threshold: float
    steady_runs: int
    improvement_threshold_percent: float


def _inference_config(config: RuntimeBenchmarkConfig) -> InferenceConfig:
    """Resolve defaults so changes in solver tolerances are visible in comparisons."""
    return InferenceConfig(
        num_clusters=config.num_clusters, max_iter=config.max_iter, filter_threshold=config.filter_threshold
    )


def load_config(path: Path) -> RuntimeBenchmarkConfig:
    """Read a benchmark configuration and reject unusable sample counts or thresholds."""
    config = RuntimeBenchmarkConfig(**json.loads(path.read_text(encoding="utf-8")))
    for name in ("num_rows", "steady_runs"):
        value = getattr(config, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(config.improvement_threshold_percent):
        raise ValueError("improvement_threshold_percent must be finite")
    return config


def generate_sumstats(config: RuntimeBenchmarkConfig) -> pl.DataFrame:
    """Draw reproducible noisy effects across both rare and common allele frequencies."""
    rng = np.random.default_rng(config.seed)
    n = config.num_rows
    # Log-uniform frequencies make successive threshold masks exercise different subsets.
    af = np.exp(rng.uniform(np.log(config.lowest), np.log(0.5), n))
    se = rng.uniform(0.01, 0.06, n)
    effect_sd = rng.choice([0.0, 0.05, 0.2], size=n, p=[0.85, 0.12, 0.03])
    return pl.DataFrame(
        {
            "effect_allele_frequency": af,
            "beta": rng.normal(scale=np.hypot(se, effect_sd)),
            "standard_error": se,
        }
    )


def profile_path(path: Path, config: RuntimeBenchmarkConfig) -> dict[str, Any]:
    """Time TSV loading through result construction, keeping the first run separate."""
    solver = _inference_config(config)
    samples = []
    for _ in range(config.steady_runs + 1):
        diagnostics: dict[str, Any] = {}
        start = perf_counter()
        result = run_inference_pipeline(
            str(path),
            lowest=config.lowest,
            highest=config.highest,
            num_breaks=config.num_breaks,
            config=solver,
            diagnostics=diagnostics,
        )
        samples.append(perf_counter() - start)
        # An early exit can look like a speedup. Only time completed fits.
        if not diagnostics["converged"] or result.is_empty():
            raise RuntimeError("benchmark requires a converged, nonempty inference result")
    return {
        "first_run_seconds": samples[0],
        "steady_state": {"seconds": samples[1:], "mean_seconds": statistics.fmean(samples[1:])},
    }


def _baseline_mean(baseline: dict[str, Any], workload: dict[str, Any]) -> float:
    """Check workload identity and recompute the mean from the saved measurements."""
    if baseline.get("workload") != workload:
        raise ValueError("baseline workload differs from this input or solver configuration")
    samples = baseline["steady_state"]["seconds"]
    if (
        not isinstance(samples, list)
        or not samples
        or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in samples)
    ):
        raise ValueError("baseline requires finite positive steady-state timings")
    return statistics.fmean(samples)


def build_report(config: RuntimeBenchmarkConfig, baseline: dict[str, Any] | None = None) -> dict[str, Any]:
    """Measure one workload and apply the improvement threshold only with a reference."""
    if not 0 < config.lowest < config.highest <= 0.5:
        raise ValueError("expected 0 < lowest < highest <= 0.5")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "sumstats.tsv"
        generate_sumstats(config).write_csv(path, separator="\t")
        # Check the actual bytes as generators and TSV formatting can change across versions.
        workload = {
            "solver": _inference_config(config)._asdict(),
            "lowest": config.lowest,
            "highest": config.highest,
            "num_breaks": config.num_breaks,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        reference = _baseline_mean(baseline, workload) if baseline is not None else None
        timings = profile_path(path, config)

    report = {
        "config": config._asdict(),
        "workload": workload,
        "environment": {"mut_var": __version__, "python": platform.python_version(), "platform": platform.platform()},
        **timings,
    }
    if reference is not None:
        candidate = timings["steady_state"]["mean_seconds"]
        improvement = 100 * (reference - candidate) / reference
        passed = improvement >= config.improvement_threshold_percent
        report["comparison"] = {
            "baseline_seconds": reference,
            "candidate_seconds": candidate,
            "improvement_percent": improvement,
            "threshold_percent": config.improvement_threshold_percent,
            "passed": passed,
        }
        report["passed"] = passed
    return report


def main(argv: list[str] | None = None) -> int:
    """Write a timing report and return 1 if a requested comparison misses its target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Prior timing report for the same workload.")
    args = parser.parse_args(argv)
    try:
        for source in (args.config, args.baseline):
            if source is not None and args.output.exists() and args.output.samefile(source):
                parser.error("output must be distinct from the config and baseline")
        config = load_config(args.config)
        baseline = None
        if args.baseline is not None:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            if not isinstance(baseline, dict):
                raise ValueError("expected a baseline report object")
        report = build_report(config, baseline)
        text = json.dumps(report, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 1 if report.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
