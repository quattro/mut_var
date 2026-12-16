import importlib.util
import logging

import numpy as np
import polars as pl
import pytest

import mut_var
import mut_var.cli as cli
import mut_var.numerics as numerics

from mut_var.io import to_inference_arrays
from mut_var.pipelines import (
    run_inference_pipeline as run_inference_dataframe_pipeline,
    run_simulation_pipeline,
)
from mut_var.types import InferenceConfig, RESULTS, SimulationConfig, Solution


def test_run_inference_pipeline_returns_dataframe(sumstats_valid_df):
    path = "tests/fixtures/sumstats_valid.tsv"
    result_df = run_inference_dataframe_pipeline(
        path,
        lowest=1e-3,
        highest=5e-3,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    assert isinstance(result_df, pl.DataFrame)
    assert result_df.height > 0
    assert result_df.columns == ["mu0", "var0", "maf", "name", "value"]


def test_run_inference_pipeline_logs_numerics_stages(sumstats_valid_df, caplog):
    caplog.set_level(logging.INFO, logger="mut_var.pipelines.inference")

    run_inference_dataframe_pipeline(
        "tests/fixtures/sumstats_valid.tsv",
        lowest=1e-3,
        highest=5e-3,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    messages = [record.getMessage() for record in caplog.records if record.name == "mut_var.pipelines.inference"]
    assert any("fitting baseline model" in message for message in messages)
    assert any("fitting refit grid" in message for message in messages)
    assert any("building numerics payload" in message for message in messages)


def test_run_inference_pipeline_logs_solver_steps_at_debug(sumstats_valid_df, caplog):
    caplog.set_level(logging.DEBUG, logger="mut_var.pipelines.inference")

    run_inference_dataframe_pipeline(
        "tests/fixtures/sumstats_valid.tsv",
        lowest=1e-3,
        highest=5e-3,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    messages = [record.getMessage() for record in caplog.records if record.name == "mut_var.pipelines.inference"]
    assert any("baseline | Step:" in message for message in messages)
    assert any("refit | Step:" in message for message in messages)


def test_run_inference_pipeline_raises_on_critical_numerics_result(sumstats_valid_df, monkeypatch):
    import mut_var.numerics.mixture_fit as mixture_fit_module

    monkeypatch.setattr(
        mixture_fit_module,
        "fit_baseline",
        lambda **_kwargs: Solution(
            value=None,
            result=RESULTS.nonfinite_objective,
            stats={"reason": "objective became non-finite"},
            state=None,
        ),
    )

    with pytest.raises(RuntimeError) as err:
        run_inference_dataframe_pipeline(
            "tests/fixtures/sumstats_valid.tsv",
            lowest=1e-3,
            highest=5e-3,
            num_breaks=2,
            config=InferenceConfig(num_clusters=3, max_iter=2),
        )

    assert "non-finite" in str(err.value)


def test_run_inference_pipeline_raises_on_empty_subset_result(sumstats_valid_df, monkeypatch):
    import mut_var.numerics.mixture_fit as mixture_fit_module

    baseline_params = mixture_fit_module.Params(
        pi=np.asarray([1.0], dtype=float),
        mu_k=np.asarray([], dtype=float),
        var_k=np.asarray([], dtype=float),
    )
    fit_state = mixture_fit_module.FitState(
        likelihood_matrix=np.ones((4, 1), dtype=float),
        initial_params=baseline_params,
    )

    monkeypatch.setattr(
        mixture_fit_module,
        "prepare_fit_state",
        lambda **_kwargs: Solution(
            value=fit_state,
            result=RESULTS.successful,
            stats={},
            state=None,
        ),
    )
    monkeypatch.setattr(
        mixture_fit_module,
        "fit_baseline",
        lambda **_kwargs: Solution(
            value=baseline_params,
            result=RESULTS.successful,
            stats={},
            state=None,
        ),
    )
    monkeypatch.setattr(
        mixture_fit_module,
        "fit_refit_step",
        lambda **_kwargs: Solution(
            value=None,
            result=RESULTS.empty_subset,
            stats={"reason": "empty subset"},
            state=None,
        ),
    )

    with pytest.raises(ValueError) as err:
        run_inference_dataframe_pipeline(
            "tests/fixtures/sumstats_valid.tsv",
            lowest=1e-3,
            highest=5e-3,
            num_breaks=2,
            config=InferenceConfig(num_clusters=2, max_iter=2),
        )

    assert "empty subset" in str(err.value)


def test_orchestration_is_separate_from_cli_internals():
    assert not hasattr(numerics, "run_inference_pipeline")
    assert not hasattr(cli, "penalized_objective")
    assert not hasattr(cli, "fit_mixture")


def test_adapters_convert_to_arrays(sumstats_valid_df):
    arrays = to_inference_arrays(sumstats_valid_df, "effect_allele_frequency", "beta", "standard_error")
    assert not hasattr(arrays.beta_hat, "columns")


def test_run_inference_pipeline_accepts_path_input():
    result_df = run_inference_dataframe_pipeline(
        "tests/fixtures/sumstats_valid.tsv",
        lowest=1e-3,
        highest=5e-3,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    assert isinstance(result_df, pl.DataFrame)
    assert result_df.height > 0
    assert result_df.columns == ["mu0", "var0", "maf", "name", "value"]


def test_run_inference_pipeline_filters_baseline_components_before_refit(monkeypatch):
    import mut_var.numerics.mixture_fit as mixture_fit_module

    baseline_params = mixture_fit_module.Params(
        pi=np.asarray([0.7, 0.3, 0.0], dtype=float),
        mu_k=np.asarray([0.0, 0.0], dtype=float),
        var_k=np.asarray([1e-4, 1e-3], dtype=float),
    )
    fit_state = mixture_fit_module.FitState(
        likelihood_matrix=np.ones((4, 3), dtype=float),
        initial_params=baseline_params,
    )
    captured_baseline_priors: list[np.ndarray | None] = []
    captured_refit_priors: list[np.ndarray | None] = []
    captured_refit_shapes: list[tuple[int, ...]] = []
    captured_prev_pi: list[np.ndarray] = []

    monkeypatch.setattr(
        mixture_fit_module,
        "prepare_fit_state",
        lambda **_kwargs: Solution(
            value=fit_state,
            result=RESULTS.successful,
            stats={},
            state=None,
        ),
    )

    def _fit_baseline(**kwargs):
        captured_baseline_priors.append(kwargs.get("prior"))
        return Solution(
            value=baseline_params,
            result=RESULTS.successful,
            stats={"objective": 0.0},
            state=None,
        )

    monkeypatch.setattr(mixture_fit_module, "fit_baseline", _fit_baseline)

    def _fit_refit_step(**kwargs):
        captured_refit_priors.append(kwargs.get("prior"))
        captured_refit_shapes.append(kwargs["L_sub"].shape)
        captured_prev_pi.append(kwargs["prev_params"].pi.copy())
        return Solution(
            value=mixture_fit_module.Params(
                pi=np.asarray([0.75, 0.25], dtype=float),
                mu_k=np.asarray([0.0], dtype=float),
                var_k=np.asarray([1e-4], dtype=float),
            ),
            result=RESULTS.successful,
            stats={"epoch_count": 1},
            state=None,
        )

    monkeypatch.setattr(mixture_fit_module, "fit_refit_step", _fit_refit_step)

    result_df = run_inference_dataframe_pipeline(
        "tests/fixtures/sumstats_valid.tsv",
        config=InferenceConfig(num_clusters=3, max_iter=5, filter_threshold=0.1),
        lowest=1e-3,
        highest=5e-3,
        num_breaks=2,
    )

    assert captured_baseline_priors
    for prior in captured_baseline_priors:
        assert prior is not None
        np.testing.assert_allclose(prior, np.array([10.0, 1.0, 1.0]))
    assert captured_refit_priors
    for prior in captured_refit_priors:
        assert prior is not None
        np.testing.assert_allclose(prior, np.array([10.0, 1.0]))
    assert captured_refit_shapes
    assert all(shape[1] == 2 for shape in captured_refit_shapes)
    assert captured_prev_pi
    np.testing.assert_allclose(captured_prev_pi[0], np.array([0.7 / 1.0, 0.3 / 1.0]))
    assert 1e-3 not in result_df["var0"].to_list()


def test_run_inference_pipeline_auto_derives_lowest_from_data():
    # Fixture has MAFs {0.1, 0.2, 0.3, 0.4}; auto-derive should land at 0.1.
    result_df = run_inference_dataframe_pipeline(
        "tests/fixtures/sumstats_valid.tsv",
        highest=0.15,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    maf_values = sorted(set(result_df["maf"].to_list()))
    # Baseline row sits at min observed MAF (0.1); first grid breakpoint coincides with it.
    assert maf_values[0] == pytest.approx(0.1)


def test_run_inference_pipeline_respects_explicit_lowest():
    # Auto-derive would pick 0.1; explicit lowest=0.15 must override.
    result_df = run_inference_dataframe_pipeline(
        "tests/fixtures/sumstats_valid.tsv",
        lowest=0.15,
        highest=0.25,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    maf_values = sorted(set(result_df["maf"].to_list()))
    # Baseline row still sits at min observed MAF (0.1); first grid breakpoint sits at 0.15.
    assert any(v == pytest.approx(0.15) for v in maf_values)


def test_package_root_exports_canonical_pipeline_entrypoints():
    assert callable(mut_var.run_inference_pipeline)
    assert callable(mut_var.run_curve_pipeline)


def test_numerics_public_surface_does_not_export_profiling_helpers():
    assert not hasattr(numerics, "run_inference_pipeline")
    assert not hasattr(numerics, "run_profiled_inference_pipeline")
    assert not hasattr(numerics, "evaluate_performance_gate")
    assert not hasattr(numerics, "profile_solution_runs")
    assert not hasattr(numerics, "PerformanceGateResult")


def test_numerics_module_owns_numerics_entrypoint():
    import mut_var.types as config_module

    assert importlib.util.find_spec("mut_var.numerics.pipeline") is None
    assert config_module.InferenceConfig is InferenceConfig
    assert not hasattr(numerics, "InferenceArrays")
    assert not hasattr(numerics, "InferenceConfig")
    assert not hasattr(numerics, "run_inference_pipeline")


def test_simulated_observed_output_is_accepted_by_run_inference_pipeline(monkeypatch, tmp_path):
    import mut_var.numerics.mixture_fit as mixture_fit_module

    baseline_params = mixture_fit_module.Params(
        pi=np.asarray([0.9, 0.1], dtype=float),
        mu_k=np.asarray([0.0], dtype=float),
        var_k=np.asarray([1e-4], dtype=float),
    )
    fit_state = mixture_fit_module.FitState(
        likelihood_matrix=np.ones((128, 2), dtype=float),
        initial_params=baseline_params,
    )

    monkeypatch.setattr(
        mixture_fit_module,
        "prepare_fit_state",
        lambda **_kwargs: Solution(
            value=fit_state,
            result=RESULTS.successful,
            stats={},
            state=None,
        ),
    )
    monkeypatch.setattr(
        mixture_fit_module,
        "fit_baseline",
        lambda **_kwargs: Solution(
            value=baseline_params,
            result=RESULTS.successful,
            stats={"objective": 0.0},
            state=None,
        ),
    )
    monkeypatch.setattr(
        mixture_fit_module,
        "fit_refit_step",
        lambda **_kwargs: Solution(
            value=baseline_params,
            result=RESULTS.successful,
            stats={"epoch_count": 1},
            state=None,
        ),
    )

    artifacts = run_simulation_pipeline(
        config=SimulationConfig(
            n_rows=128,
            seed=0,
            weights=(0.9, 0.1),
            log_var_scales=(-8.0, -5.5),
        )
    )
    observed_path = tmp_path / "simulated_observed.tsv"
    artifacts.observed.write_csv(observed_path, separator="\t")

    result_df = run_inference_dataframe_pipeline(
        str(observed_path),
        lowest=1e-3,
        highest=5e-3,
        num_breaks=2,
        config=InferenceConfig(num_clusters=2, max_iter=5),
    )

    assert isinstance(result_df, pl.DataFrame)
    assert result_df.height > 0
    assert result_df.columns == ["mu0", "var0", "maf", "name", "value"]


def test_filtering_extreme_signal_keeps_finite_refit_objectives(tmp_path, monkeypatch):
    import mut_var.numerics.mixture_fit as mixture

    path = tmp_path / "signals.tsv"
    pl.DataFrame(
        {
            "effect_allele_frequency": np.r_[0.1, 0.001, np.full(99, 0.1)],
            "beta": np.r_[50.0, np.zeros(100)],
            "standard_error": np.ones(101),
        }
    ).write_csv(path, separator="\t")
    original = mixture.fit_refit_step
    objectives = []

    def capture_refit(**kwargs):
        sol = original(**kwargs)
        assert sol.ok
        assert sol.stats is not None
        objectives.append(sol.stats["objective"])
        return sol

    monkeypatch.setattr(mixture, "fit_refit_step", capture_refit)
    result = run_inference_dataframe_pipeline(str(path), num_breaks=2, config=InferenceConfig(3, filter_threshold=0.02))
    assert result["value"].to_list() == [1.0, 1.0]
    assert len(objectives) == 2 and np.isfinite(objectives).all()


def test_iteration_warnings_identify_baseline_and_each_refit(tmp_path, caplog):
    path = tmp_path / "input.tsv"
    pl.DataFrame(
        {
            "effect_allele_frequency": [0.01, 0.02, 0.03, 0.04] * 20,
            "beta": [2.0, 0.5, 0.01, 0.0] * 20,
            "standard_error": [0.1] * 80,
        }
    ).write_csv(path, separator="\t")
    with caplog.at_level(logging.WARNING, logger="mut_var.pipelines.inference"):
        result = run_inference_dataframe_pipeline(
            str(path), highest=0.04, num_breaks=3, config=InferenceConfig(5, max_iter=1, filter_threshold=0)
        )
    assert result.height == 15
    messages = [r.getMessage() for r in caplog.records if r.name == "mut_var.pipelines.inference"]
    assert any("baseline" in msg for msg in messages)
    assert any("refit" in msg and "MAF=0.01" in msg for msg in messages)
    for msg in messages:
        assert "max_steps_reached" in msg and "iterations=1" in msg
        assert "optimality_gap=" in msg and "None" not in msg
