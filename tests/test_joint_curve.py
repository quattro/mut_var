import subprocess
import sys

from pathlib import Path
from typing import get_args

import numpy as np
import polars as pl
import pytest

from mut_var.numerics import evaluate_joint_curve_fit, fit_joint_curve_model, JointCurveFitResult, JointCurveMethod
from mut_var.pipelines import run_curve_pipeline
from mut_var.types import RESULTS

METHODS = get_args(JointCurveMethod)


def example(method):
    return JointCurveFitResult(
        method, np.array([0.6, 0.3, 0.1]), np.array([1.0, 8.0, 100.0]), 0.006 if method == "varying_spectrum" else None
    )


@pytest.mark.parametrize("method", METHODS)
def test_joint_equations(method):
    fit = example(method)
    t = np.array([1e-6, 0.002, 0.01, 0.2])
    x = t[:, None] * fit.selection
    alpha = 0.006 / (0.006 + t[:, None])
    weights = {
        "constant_size_cutoff": np.maximum(-np.log(x), 0),
        "constant_size_smooth": np.log1p(1 / x),
        "growth_cutoff": np.maximum(1 - x, 0),
        "growth_smooth": np.exp(-x),
        "varying_spectrum": (1 - (1 - np.exp(-x)) ** alpha) / alpha,
    }[method] * fit.mutation_proportion
    actual = evaluate_joint_curve_fit(fit, np.r_[0.0, t])
    np.testing.assert_array_equal(actual[0], fit.mutation_proportion)
    np.testing.assert_allclose(actual[1:], weights / weights.sum(axis=1, keepdims=True), atol=1e-14)
    np.testing.assert_allclose(actual.sum(axis=1), 1.0)


@pytest.mark.parametrize("method", METHODS)
def test_joint_fit(method):
    t = np.geomspace(1e-6, 0.3, 50)
    observed = evaluate_joint_curve_fit(example(method), t)
    sol = fit_joint_curve_model(t, observed, method=method)
    assert sol.result == RESULTS.successful, sol.stats
    np.testing.assert_allclose(evaluate_joint_curve_fit(sol.value, t), observed, atol=2e-5)
    np.testing.assert_allclose(sol.value.mutation_proportion, example(method).mutation_proportion, atol=1e-4)
    if method == "growth_smooth":
        assert sol.value.selection.min() == 0
    if method == "varying_spectrum":
        assert sol.value.transition_maf == pytest.approx(0.006, rel=0.01)


@pytest.mark.parametrize("method", ["growth_cutoff", "constant_size_cutoff"])
def test_all_cut_off(method):
    with pytest.raises(ValueError, match="cutoff"):
        evaluate_joint_curve_fit(example(method)._replace(selection=np.array([5.0, 10.0, 20.0])), np.array([0.2]))


def test_singleton():
    t = np.geomspace(1e-6, 0.3, 10)
    y = np.column_stack((np.linspace(0.5, 0.8, 10), np.r_[0.00001, np.zeros(9)]))
    y = np.column_stack((y, 1 - y.sum(axis=1)))
    sol = fit_joint_curve_model(t, y, method="growth_smooth", fix_singletons=True)
    assert sol.ok
    assert sol.value.mutation_proportion[1] == 0.00001
    np.testing.assert_allclose(sol.value.mutation_proportion.sum(), 1.0)


@pytest.mark.parametrize("method", METHODS)
def test_joint_pipeline(tmp_path, method):
    t = np.geomspace(1e-6, 0.3, 15)
    y = evaluate_joint_curve_fit(example(method), t)
    table = pl.DataFrame({"maf": np.repeat(t, 3), "var0": np.tile([0.0, 1.0, 2.0], len(t)), "value": y.ravel()})
    path = tmp_path / "data.tsv"
    table.reverse().write_csv(path, separator="\t")
    output = tmp_path / "params.curves.tsv"
    subprocess.run(
        [
            str(Path(sys.executable).with_name("mutvar")),
            "curve",
            str(path),
            "--method",
            method,
            "--fit-only",
            "-o",
            str(tmp_path / "params"),
        ],
        check=True,
        capture_output=True,
    )
    params = pl.read_csv(output, separator="\t")
    assert params.columns == ["var0", "method", "param_name", "param_value"]
    assert params.height == 6 + (method == "varying_spectrum")
    assert not list(tmp_path.glob("*.png"))
    np.testing.assert_allclose(
        params.filter(pl.col("param_name") == "mutation_proportion")["param_value"], [0.6, 0.3, 0.1], atol=0.001
    )
    if method == "varying_spectrum":
        assert params.filter(pl.col("var0").is_null())["param_name"].item() == "transition_maf"
        assert params.equals(run_curve_pipeline(str(path), method=method, generate_plots=True))
        assert len(list(tmp_path.glob("*.png"))) == 3
    for bad in (table.slice(1), pl.concat([table, table.head(1)]), table.with_columns(pl.col("value") * 0.5)):
        bad.write_csv(path, separator="\t")
        with pytest.raises(ValueError):
            run_curve_pipeline(str(path), method=method, generate_plots=False)


@pytest.mark.parametrize("method", METHODS)
def test_fit_including_zero_threshold(method):
    t = np.r_[0.0, np.geomspace(1e-5, 0.3, 25)]
    y = evaluate_joint_curve_fit(example(method), t)
    solution = fit_joint_curve_model(t, y, method=method)
    assert solution.ok
    np.testing.assert_allclose(solution.value.mutation_proportion, y[0], atol=2e-5)


@pytest.mark.parametrize("method", ["growth_smooth", "varying_spectrum"])
def test_smooth_tail_survives_underflow(method):
    fit = example(method)._replace(selection=np.array([1e5, 1e5, 2e5]))
    pred = evaluate_joint_curve_fit(fit, np.array([0.2]))
    np.testing.assert_allclose(pred, [[2 / 3, 1 / 3, 0]])


@pytest.mark.parametrize(
    "t,y",
    [
        ([0.1, 0.1], [[0.1, 0.9], [0.3, 0.7]]),
        ([0.1, 0.2], [[1.0, 0.0], [1.0, 0.0]]),
        ([0.1, 0.2], [[0.5, 0.6], [0.5, 0.5]]),
        ([0.1, 0.2], [[1.0, 0.0], [np.nan, 0.9]]),
        ([0.1, 0.2], [[0.2, 0.8]]),
        ([0.1, 0.2], [[0.4, 0.6], [0.8, 0.2]] + [[0.0, 1.0]]),
    ],
)
def test_invalid_joint_grid(t, y):
    assert fit_joint_curve_model(np.array(t), np.array(y), method="growth_smooth").result == RESULTS.invalid_input


def test_joint_cli_fixed_singleton(tmp_path):
    path = tmp_path / "input.tsv"
    path.write_text("maf\tvar0\tvalue\n0.01\t0\t0.9\n0.01\t1\t0.1\n0.02\t0\t1\n0.02\t1\t0\n")
    output = tmp_path / "params.curves.tsv"
    subprocess.run(
        [
            str(Path(sys.executable).with_name("mutvar")),
            "curve",
            str(path),
            "--method",
            "growth_cutoff",
            "--fix-singletons",
            "--fit-only",
            "-o",
            str(tmp_path / "params"),
        ],
        check=True,
        capture_output=True,
    )
    params = pl.read_csv(output, separator="\t")
    assert (
        params.filter((pl.col("var0") == 1) & (pl.col("param_name") == "mutation_proportion"))["param_value"].item()
        == 0.1
    )
    with pytest.raises(ValueError, match="joint"):
        run_curve_pipeline(str(path), generate_plots=False, fix_singletons=True)


def test_near_optimal_ranges_use_component_order_and_exclude_poor_starts(monkeypatch, tmp_path, caplog):
    from scipy.optimize import OptimizeResult

    import mut_var.numerics.joint_curve as joint

    # Two comparable solutions differ strongly for a rare component. The
    # other start is far worse and the failed solve must also be excluded.
    candidates = [
        (1.0, [0.6, 0.39999, 0.00001], True),
        (1.1, [0.1, 0.1, 0.8], True),
        (0.9, [0.3, 0.3, 0.4], False),
        (1.000000015, [0.602, 0.39797, 0.00003], True),
    ]
    candidates_iter = iter(candidates)

    def solve(fun, start, *, args, **kwargs):
        (order,) = args
        loss, p, ok = next(candidates_iter, (0.0, [0.2, 0.4, 0.4], False))
        x = start.copy()
        x[:2] = np.log(np.array(p)[order[:-1]] / p[order[-1]])
        return OptimizeResult(x=x, fun=loss, success=ok, status=0 if ok else 2, nit=10)

    monkeypatch.setattr(joint, "minimize", solve)
    t = np.array([0.01, 0.02])
    observed = np.array([[0.6, 0.39, 0.01], [0.61, 0.38, 0.01]])
    sol = fit_joint_curve_model(t, observed, method="growth_smooth")
    assert sol.ok and sol.stats
    assert sol.stats["near_optimal_count"] == 2
    assert sol.stats["unstable_components"] == [0, 1, 2]
    np.testing.assert_allclose(sol.stats["mutation_proportion_min"], [0.6, 0.39797, 0.00001])
    np.testing.assert_allclose(sol.stats["mutation_proportion_max"], [0.602, 0.39999, 0.00003])
    path = tmp_path / "joint.tsv"
    pl.DataFrame({"maf": np.repeat(t, 3), "var0": np.tile([0.0, 0.2, 2.0], 2), "value": observed.ravel()}).write_csv(
        path, separator="\t"
    )
    candidates_iter = iter(candidates)
    run_curve_pipeline(str(path), method="growth_smooth", generate_plots=False)
    assert any("unstable" in r.message.lower() and "var0=2" in r.message for r in caplog.records)


def test_identifiable_growth_has_consistent_extrapolations():
    t = np.geomspace(1e-6, 0.3, 50)
    observed = evaluate_joint_curve_fit(example("growth_smooth"), t)
    sol = fit_joint_curve_model(t, observed, method="growth_smooth")
    assert sol.ok and sol.stats
    assert sol.stats["near_optimal_count"] >= 2
    assert not sol.stats["unstable_components"]
