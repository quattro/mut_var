from __future__ import annotations

# pattern: Imperative Shell
import logging
import shutil
import subprocess
import sys

from pathlib import Path
from typing import cast, get_args

import numpy as np
import polars as pl
import pytest

from polars.testing import assert_frame_equal

from mut_var import run_curve_pipeline
from mut_var.numerics.curve_fit import CurveFitResult, CurveMethod, evaluate_curve_fit, fit_curve_model
from mut_var.types import RESULTS, Solution

FIXTURE = Path(__file__).parent / "fixtures" / "curve_small.tsv"


def _copy_fixture(tmp_path: Path) -> Path:
    data_path = tmp_path / "curve_small.tsv"
    shutil.copy(FIXTURE, data_path)
    return data_path


def _fit_matrix(fit_df: pl.DataFrame) -> np.ndarray:
    ordered = fit_df.sort(["var0", "method", "param_name"])
    selected = ordered.select(["var0", "param_value"]).to_numpy()
    return np.asarray(selected, dtype=float)


def _fit_sigmoid(maf: np.ndarray, value: np.ndarray) -> Solution:
    return fit_curve_model(maf, value, method="sigmoid")


def _sigmoid_result(coef: np.ndarray) -> CurveFitResult:
    return CurveFitResult(method="sigmoid", payload=np.asarray(coef, dtype=float))


def test_fit_only_does_not_import_plotting(tmp_path):
    # Other tests may already have imported Matplotlib. Use a fresh interpreter
    # so this check remains independent of test order.
    data_path = _copy_fixture(tmp_path)
    program = """
import sys
from mut_var import run_curve_pipeline
run_curve_pipeline(sys.argv[1], generate_plots=False)
assert "matplotlib.pyplot" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", program, str(data_path)], check=True)
    assert not list(tmp_path.glob("*.png"))


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_plotting_preserves_deterministic_parameters(tmp_path, method):
    data_path = _copy_fixture(tmp_path)
    fit_only = run_curve_pipeline(str(data_path), generate_plots=False, method=method)
    assert fit_only.columns == ["var0", "method", "param_name", "param_value"]
    assert set(fit_only["method"]) == {method}
    assert not list(tmp_path.glob("*.png"))

    with_plots = run_curve_pipeline(str(data_path), generate_plots=True, method=method)
    assert_frame_equal(fit_only, with_plots, check_row_order=False)
    assert {path.name for path in tmp_path.glob("*.png")} == {
        f"curve_small.tsv_{method}_var_0.png",
        f"curve_small.tsv_{method}_var_1.png",
    }


def test_sigmoid_diagnostics_describe_observed_residuals():
    maf = np.geomspace(1e-5, 0.01, 20)
    value = 0.2 + 0.6 / (1 + (maf / 0.001) ** 2) + 0.002 * np.sin(np.arange(maf.size))
    solution = _fit_sigmoid(maf, value)
    assert solution.ok and solution.stats
    residual = evaluate_curve_fit(solution.value, maf) - value
    assert solution.stats["n_obs"] == len(value)
    assert solution.stats["converged"] is True
    assert solution.stats["rmse"] == pytest.approx(np.sqrt(np.mean(residual**2)))
    assert solution.stats["max_abs_error"] == pytest.approx(np.max(np.abs(residual)))


def test_sigmoid_iteration_limit_retains_finite_predictions(monkeypatch):
    from scipy.optimize import OptimizeResult

    def limited_fit(*args, **kwargs):
        return OptimizeResult(x=np.array([0.1, 0.2, 0.3, 0.0]), status=0, nfev=17)

    monkeypatch.setattr("mut_var.numerics.curve_fit.sco.least_squares", limited_fit)
    maf = np.array([0.001, 0.005, 0.01])
    solution = _fit_sigmoid(maf, np.array([0.2, 0.21, 0.22]))
    assert solution.result == RESULTS.max_steps_reached
    assert solution.stats and solution.stats["converged"] is False
    assert solution.stats["epoch_count"] == 17
    assert np.isfinite(evaluate_curve_fit(solution.value, maf)).all()


def test_fit_curve_bounded_coefficients_and_predictions_for_decreasing_step_like_series():
    maf = np.asarray(
        [
            0.0,
            1.0e-5,
            2.1544346900318854e-5,
            4.641588833612779e-5,
            1.0e-4,
            2.154434690031884e-4,
            4.641588833612784e-4,
            1.0e-3,
            2.1544346900318825e-3,
            4.641588833612781e-3,
            1.0e-2,
        ]
    )
    value = np.asarray(
        [
            0.9113987225089466,
            0.8793662020134873,
            0.8798967014997061,
            0.882359372010592,
            0.885495440889938,
            0.8893293270273518,
            0.890440871322699,
            0.8910280241148753,
            0.8899870681412326,
            0.2799740535707099,
            5.783520058402039e-7,
        ]
    )

    solution = _fit_sigmoid(maf, value)

    assert solution.stats and solution.stats["poor_fit"]
    assert solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert solution.value is not None
    left, right, _ = [float(x) for x in solution.value.payload[:3]]
    assert 0.0 <= left <= right <= 1.0
    midpoint = float(solution.value.payload[3])
    positive_maf = np.asarray(maf[maf > 0.0], dtype=float)
    assert float(positive_maf.min()) <= midpoint <= float(positive_maf.max())

    fitted = evaluate_curve_fit(solution.value, maf)
    assert bool(np.isfinite(fitted).all())
    assert bool((fitted >= 0.0).all())
    assert bool((fitted <= 1.0).all())


def test_fit_curve_bounded_coefficients_and_predictions_for_increasing_step_like_series():
    maf = np.asarray(
        [
            0.0,
            1.0e-5,
            2.1544346900318854e-5,
            4.641588833612779e-5,
            1.0e-4,
            2.154434690031884e-4,
            4.641588833612784e-4,
            1.0e-3,
            2.1544346900318825e-3,
            4.641588833612781e-3,
            1.0e-2,
        ]
    )
    value = np.asarray(
        [
            0.003559415880098624,
            0.003229568717924408,
            0.003242203573372101,
            0.003293493342508824,
            0.003368829642686811,
            0.0035139123398018938,
            0.003713713605468037,
            0.0038184530049926793,
            0.004134948486398562,
            0.622544470522179,
            0.8853649117801035,
        ]
    )

    solution = _fit_sigmoid(maf, value)

    assert solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert solution.value is not None
    left, right, _ = [float(x) for x in solution.value.payload[:3]]
    assert 0.0 <= left <= right <= 1.0
    midpoint = float(solution.value.payload[3])
    positive_maf = np.asarray(maf[maf > 0.0], dtype=float)
    assert float(positive_maf.min()) <= midpoint <= float(positive_maf.max())

    fitted = evaluate_curve_fit(solution.value, maf)
    assert bool(np.isfinite(fitted).all())
    assert bool((fitted >= 0.0).all())
    assert bool((fitted <= 1.0).all())


def test_curve_pipeline_accepts_max_steps_reached(monkeypatch, tmp_path):
    data_path = _copy_fixture(tmp_path)

    def _fake_fit_curve_model(maf, value, *, method):  # noqa: ARG001
        del maf, value
        return Solution(
            value=CurveFitResult(method="sigmoid", payload=np.asarray([0.2, 0.8, -2.0, 0.003])),
            result=RESULTS.max_steps_reached,
            stats={"n_obs": 4, "epoch_count": 1000, "converged": False},
            state=None,
        )

    monkeypatch.setattr("mut_var.pipelines.curve.fit_curve_model", _fake_fit_curve_model)

    coef_df = run_curve_pipeline(str(data_path), generate_plots=False)

    assert coef_df.columns == ["var0", "method", "param_name", "param_value"]
    assert coef_df.height == 8
    assert set(coef_df["method"].to_list()) == {"sigmoid"}


def test_curve_pipeline_logs_warning_for_poor_fit(monkeypatch, tmp_path, caplog):
    data_path = _copy_fixture(tmp_path)

    def _fake_fit_curve_model(maf, value, *, method):  # noqa: ARG001
        del maf, value
        return Solution(
            value=CurveFitResult(method="sigmoid", payload=np.asarray([0.2, 0.8, -2.0, 0.003])),
            result=RESULTS.successful,
            stats={
                "n_obs": 4,
                "epoch_count": 1000,
                "converged": True,
                "rmse": 0.2,
                "max_abs_error": 0.4,
                "data_sign_changes": 3,
                "poor_fit": True,
            },
            state=None,
        )

    monkeypatch.setattr("mut_var.pipelines.curve.fit_curve_model", _fake_fit_curve_model)

    with caplog.at_level(logging.WARNING):
        run_curve_pipeline(str(data_path), generate_plots=False)

    assert any(record.levelno >= logging.WARNING and "poor" in record.message.lower() for record in caplog.records)


@pytest.mark.parametrize("rate", [-2.0, 2.0])
def test_sigmoid_recovers_both_trend_directions(rate):
    maf = np.geomspace(1e-6, 0.01, 30)
    values = 0.1 + 0.8 / (1 + (maf / 1e-4) ** rate)
    solution = _fit_sigmoid(maf, values)
    assert solution.ok, solution.stats
    np.testing.assert_allclose(evaluate_curve_fit(solution.value, maf), values, atol=1e-6)


def test_fit_curve_sets_non_poor_fit_for_smooth_monotone_series():
    maf = np.asarray([0.001, 0.005, 0.01, 0.02])
    value = np.asarray([0.78, 0.75, 0.73, 0.70])

    solution = _fit_sigmoid(maf, value)

    assert solution.stats is not None
    assert solution.stats["poor_fit"] is False


def test_fit_curve_learns_different_midpoints_for_shifted_curves():
    maf = np.asarray([0.0, 1.0e-5, 2.0e-5, 5.0e-5, 1.0e-4, 2.0e-4, 5.0e-4, 1.0e-3, 2.0e-3, 5.0e-3, 1.0e-2])
    early_value = evaluate_curve_fit(_sigmoid_result(np.asarray([1.0e-9, 2.0e-4, 6.0, 5.0e-5])), maf)
    late_value = evaluate_curve_fit(_sigmoid_result(np.asarray([1.0e-9, 2.0e-4, 6.0, 2.0e-3])), maf)

    early_solution = _fit_sigmoid(maf, early_value)
    late_solution = _fit_sigmoid(maf, late_value)

    assert early_solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert late_solution.result in (RESULTS.successful, RESULTS.max_steps_reached)
    assert early_solution.value is not None
    assert late_solution.value is not None
    assert float(early_solution.value.payload[3]) < float(late_solution.value.payload[3])


def test_fit_curve_model_supports_isotonic():
    maf = np.asarray([0.001, 0.002, 0.005, 0.01])
    value = np.asarray([0.2, 0.19, 0.18, 0.17])

    solution = fit_curve_model(maf, value, method="isotonic")

    assert solution.result == RESULTS.successful
    assert solution.value is not None
    fitted = evaluate_curve_fit(solution.value, maf)
    assert fitted.shape == maf.shape
    assert bool(np.all(np.isfinite(fitted)))


def test_curve_pipeline_supports_isotonic_method(tmp_path):
    data_path = _copy_fixture(tmp_path)

    fit_df = run_curve_pipeline(str(data_path), generate_plots=False, method="isotonic")

    assert fit_df.columns == ["var0", "method", "param_name", "param_value"]
    assert fit_df.height > 0
    assert set(fit_df["method"].to_list()) == {"isotonic"}
    assert bool(np.isfinite(_fit_matrix(fit_df)).all())


def test_fit_curve_isotonic_diagnostics_are_sample_order_invariant():
    # Regression: diagnostics must pair predictions with their original samples
    # regardless of input ordering.
    maf_sorted = np.asarray([0.001, 0.002, 0.005, 0.01])
    value_sorted = np.asarray([0.21, 0.18, 0.19, 0.15])
    perm = np.asarray([2, 0, 3, 1], dtype=int)

    sorted_solution = fit_curve_model(maf_sorted, value_sorted, method="isotonic")
    shuffled_solution = fit_curve_model(maf_sorted[perm], value_sorted[perm], method="isotonic")

    assert sorted_solution.stats is not None
    assert shuffled_solution.stats is not None
    assert sorted_solution.stats["rmse"] == shuffled_solution.stats["rmse"]
    assert sorted_solution.stats["max_abs_error"] == shuffled_solution.stats["max_abs_error"]


def test_fit_curve_model_supports_mono_spline():
    maf = np.asarray([0.001, 0.002, 0.005, 0.01, 0.02])
    value = np.asarray([0.2, 0.19, 0.18, 0.17, 0.16])

    solution = fit_curve_model(maf, value, method="mono_spline")

    assert solution.result == RESULTS.successful
    assert solution.value is not None
    assert solution.value.method == "mono_spline"
    fitted = evaluate_curve_fit(solution.value, maf)
    assert fitted.shape == maf.shape
    assert bool(np.all(np.isfinite(fitted)))
    # Evaluating on a denser MAF space should also stay finite and monotone.
    dense = np.geomspace(5e-4, 5e-2, 50)
    dense_fit = evaluate_curve_fit(solution.value, dense)
    assert bool(np.all(np.isfinite(dense_fit)))
    diffs = np.diff(dense_fit)
    assert bool(np.all(diffs <= 1e-12))  # monotone nonincreasing for this data


def test_fit_curve_mono_spline_handles_log_collapsing_near_duplicates():
    # Regression: inference auto-derive places the baseline point and grid[0]
    # at essentially the same MAF; the two floats differ by ~1 ULP in MAF but
    # collapse to identical doubles under log(). PCHIP requires strictly
    # increasing x in log space, so the fit must aggregate in log space.
    near_dup_low = 1.2704e-6
    near_dup_high = 1.2704000000000006e-6
    maf = np.asarray([near_dup_low, near_dup_high, 1.8462e-6, 1e-4, 1e-3, 1e-2])
    value = np.asarray([0.20776, 0.20778, 0.20783, 0.20820, 0.20977, 0.21253])

    solution = fit_curve_model(maf, value, method="mono_spline")

    assert solution.result == RESULTS.successful
    assert solution.value is not None
    fitted = evaluate_curve_fit(solution.value, maf)
    assert fitted.shape == maf.shape
    assert bool(np.all(np.isfinite(fitted)))


def test_curve_pipeline_supports_mono_spline_method(tmp_path):
    data_path = _copy_fixture(tmp_path)

    fit_df = run_curve_pipeline(str(data_path), generate_plots=False, method="mono_spline")

    assert fit_df.columns == ["var0", "method", "param_name", "param_value"]
    assert fit_df.height > 0
    assert set(fit_df["method"].to_list()) == {"mono_spline"}
    assert bool(np.isfinite(_fit_matrix(fit_df)).all())


@pytest.mark.parametrize("method", get_args(CurveMethod))
@pytest.mark.parametrize(
    "maf,value",
    [
        ([0.001, np.nan], [0.1, 0.2]),
        ([-0.1, 0.01], [0.1, 0.2]),
        ([0.001, 1.0], [0.1, 0.2]),
        ([0.001, 0.01], [0.1, np.inf]),
        ([0.001, 0.01], [0.1]),
        ([[0.001, 0.01]], [[0.1, 0.2]]),
        (["bad", 0.01], [0.1, 0.2]),
    ],
)
def test_curve_invalid_arrays_return_status(method, maf, value):
    solution = fit_curve_model(np.asarray(maf), np.asarray(value), method=method)
    assert solution.result == RESULTS.invalid_input
    assert solution.value is None


@pytest.mark.parametrize("method", get_args(CurveMethod))
def test_curve_empty_arrays_return_status(method):
    solution = fit_curve_model(np.array([]), np.array([]), method=method)
    assert solution.result == RESULTS.empty_subset


def test_unknown_curve_method_is_rejected(tmp_path):
    unknown = cast(CurveMethod, "invlog_sigmod")
    solution = fit_curve_model(np.array([0.001, 0.01]), np.array([0.1, 0.2]), method=unknown)
    assert solution.result == RESULTS.invalid_input
    with pytest.raises(ValueError, match="method"):
        evaluate_curve_fit(CurveFitResult(unknown, np.array([0.1, 0.2])), np.array([0.01]))
    path = tmp_path / "empty.tsv"
    path.write_text("maf\tvalue\tvar0\n")
    with pytest.raises(ValueError, match="method"):
        run_curve_pipeline(str(path), method=unknown, generate_plots=False)


@pytest.mark.parametrize(
    "column,bad",
    [
        ("maf", float("nan")),
        ("maf", -0.1),
        ("value", None),
        ("value", -0.1),
        ("var0", None),
        ("var0", float("inf")),
        ("var0", -1.0),
    ],
)
def test_curve_pipeline_rejects_invalid_content(tmp_path, column, bad):
    path = tmp_path / "invalid.tsv"
    data = {"maf": [0.001, 0.002, 0.003], "value": [0.1, 0.2, 0.3], "var0": [0.0, 0.0, 0.0]}
    data[column][2] = bad
    pl.DataFrame(data).write_csv(path, separator="\t")
    with pytest.raises(ValueError):
        run_curve_pipeline(str(path), method="isotonic", generate_plots=False)


def test_component_plot_closes_figure_when_save_fails(tmp_path):
    from matplotlib import pyplot as plt

    from mut_var.plotting import render_curve_plot

    # A regular file in place of the output directory forces a real write failure.
    blocked = tmp_path / "file"
    blocked.touch()
    before = plt.get_fignums()
    with pytest.raises(FileExistsError):
        render_curve_plot([0.01], [0.2], [0.01], [0.2], "component", blocked / "plot.png")
    assert plt.get_fignums() == before
