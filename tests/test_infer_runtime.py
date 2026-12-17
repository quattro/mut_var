"""Exercise real path-based inference and deterministic timing comparisons."""

import json

from pathlib import Path

import pytest

from benchmarks import infer_runtime as benchmark
from scripts.check_release_gate import evaluate_release_gate

CONFIG = Path(__file__).resolve().parents[1] / "benchmarks/config/runtime_baseline.json"


def test_standalone_report(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(json.loads(CONFIG.read_text()), num_rows=2000)))
    output = tmp_path / "nested" / "run.json"
    assert benchmark.main(["--config", str(config), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["first_run_seconds"] > 0
    samples = report["steady_state"]["seconds"]
    assert len(samples) == report["config"]["steady_runs"]
    assert all(s > 0 for s in samples)
    assert report["steady_state"]["mean_seconds"] == pytest.approx(sum(samples) / len(samples))
    assert "passed" not in report and "comparison" not in report


@pytest.mark.parametrize(("duration", "passed"), [(8, True), (11, False)])
def test_saved_comparison_excludes_first_run(tmp_path, monkeypatch, duration, passed):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(json.loads(CONFIG.read_text()), steady_runs=2, num_rows=2000)))
    reference = tmp_path / "before.json"
    candidate = tmp_path / "after.json"
    # A deliberately long first call would change the decision if included.
    ticks = iter([0, 100, 100, 109, 109, 120, 120, 220, 220, 220 + duration, 240, 240 + duration])
    monkeypatch.setattr(benchmark, "perf_counter", lambda: next(ticks))
    args = ["--config", str(config)]
    assert benchmark.main([*args, "--output", str(reference)]) == 0
    code = benchmark.main([*args, "--baseline", str(reference), "--output", str(candidate)])
    assert code == (0 if passed else 1)
    comparison = json.loads(candidate.read_text())["comparison"]
    assert comparison["baseline_seconds"] == 10
    assert comparison["improvement_percent"] == (10 - duration) * 10
    assert evaluate_release_gate(candidate)[0] is passed


def test_comparison_rejects_changed_data_and_invalid_timings():
    config = benchmark.load_config(CONFIG)._replace(steady_runs=1, num_rows=2000)
    reference = benchmark.build_report(config)
    with pytest.raises(ValueError, match="workload"):
        benchmark.build_report(config._replace(seed=config.seed + 1), reference)
    with pytest.raises(ValueError, match="workload"):
        benchmark.build_report(config._replace(max_iter=200), reference)
    reference["steady_state"]["seconds"] = [0]
    with pytest.raises(ValueError, match="positive"):
        benchmark.build_report(config, reference)


def test_iteration_limit_cannot_count_as_improvement():
    config = benchmark.load_config(CONFIG)._replace(max_iter=1, num_rows=2000)
    with pytest.raises(RuntimeError, match="converged"):
        benchmark.build_report(config)
