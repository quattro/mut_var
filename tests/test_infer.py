import logging

import numpy as np
import polars as pl
import pytest

from mut_var import InferenceConfig, run_inference_pipeline
from mut_var.types import RESULTS, Solution


def test_inference_emits_one_distribution_per_threshold(sumstats_valid_path, caplog):
    with caplog.at_level(logging.DEBUG, logger="mut_var"):
        result = run_inference_pipeline(
            str(sumstats_valid_path),
            lowest=0.1,
            highest=0.3,
            num_breaks=3,
            config=InferenceConfig(num_clusters=3, filter_threshold=0),
        )

    assert result.columns == ["mu0", "var0", "maf", "name", "value"]
    assert result.select("maf", "var0").is_duplicated().sum() == 0
    assert result["maf"].n_unique() == 3
    assert (result["value"] >= 0).all()
    np.testing.assert_allclose(result.group_by("maf").agg(pl.col("value").sum())["value"], 1)
    for level in (logging.INFO, logging.DEBUG):
        messages = " ".join(r.message.lower() for r in caplog.records if r.levelno == level)
        assert "baseline" in messages and "refit" in messages


def test_run_inference_pipeline_raises_on_critical_numerics_result(sumstats_valid_path, monkeypatch):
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
        run_inference_pipeline(
            str(sumstats_valid_path),
            lowest=1e-3,
            highest=5e-3,
            num_breaks=2,
            config=InferenceConfig(num_clusters=3, max_iter=2),
        )

    assert "non-finite" in str(err.value)


def test_empty_refit_is_an_input_error(sumstats_valid_path):
    # The fixture has variants at the first threshold, but none above 0.4.
    with pytest.raises(ValueError, match="empty"):
        run_inference_pipeline(
            str(sumstats_valid_path), lowest=0.1, highest=0.45, num_breaks=2, config=InferenceConfig(num_clusters=3)
        )


def test_run_inference_pipeline_filters_baseline_components_before_refit(sumstats_valid_path, monkeypatch):
    import mut_var.numerics.mixture_fit as mixture_fit_module

    # The middle component has no observations. The other two each have
    # two, with nine additional prior counts on the spike at every threshold.
    params = mixture_fit_module.Params(pi=np.full(3, 1 / 3), mu_k=np.zeros(2), var_k=np.array([1e-4, 1e-3]))
    state = mixture_fit_module.FitState(np.eye(3)[[0, 0, 2, 2]], params)
    monkeypatch.setattr(mixture_fit_module, "prepare_fit_state", lambda **kwargs: Solution(state, RESULTS.successful))

    result = run_inference_pipeline(
        str(sumstats_valid_path),
        lowest=0.15,
        highest=0.25,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, filter_threshold=0.1),
    )
    assert set(result["var0"]) == {0.0, 1e-3}
    signal = result.filter(pl.col("var0") == 1e-3).sort("maf")
    np.testing.assert_allclose(signal["maf"], [0.1, 0.15, 0.25])
    np.testing.assert_allclose(signal["value"], [2 / 13, 2 / 12, 2 / 11], atol=1e-6)


def test_run_inference_pipeline_auto_derives_lowest_from_data(sumstats_valid_path):
    # Fixture has MAFs {0.1, 0.2, 0.3, 0.4}; auto-derive should land at 0.1.
    result_df = run_inference_pipeline(
        str(sumstats_valid_path),
        highest=0.15,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    maf_values = sorted(set(result_df["maf"].to_list()))
    # Baseline row sits at min observed MAF (0.1); first grid breakpoint coincides with it.
    assert maf_values == pytest.approx([0.1, 0.15])


def test_run_inference_pipeline_respects_explicit_lowest(sumstats_valid_path):
    # Auto-derive would pick 0.1; explicit lowest=0.15 must override.
    result_df = run_inference_pipeline(
        str(sumstats_valid_path),
        lowest=0.15,
        highest=0.25,
        num_breaks=2,
        config=InferenceConfig(num_clusters=3, max_iter=5),
    )

    maf_values = sorted(set(result_df["maf"].to_list()))
    # Baseline row still sits at min observed MAF (0.1); first grid breakpoint sits at 0.15.
    assert maf_values == pytest.approx([0.1, 0.15, 0.25])


def test_filtering_extreme_signal_keeps_finite_refit_objectives(tmp_path):
    path = tmp_path / "signals.tsv"
    pl.DataFrame(
        {
            "effect_allele_frequency": np.r_[0.1, 0.001, np.full(99, 0.1)],
            "beta": np.r_[50.0, np.zeros(100)],
            "standard_error": np.ones(101),
        }
    ).write_csv(path, separator="\t")
    diagnostics = {}
    result = run_inference_pipeline(
        str(path), num_breaks=2, config=InferenceConfig(3, filter_threshold=0.02), diagnostics=diagnostics
    )
    assert result["value"].to_list() == [1.0, 1.0]
    assert diagnostics["converged"]
    objectives = [step["objective"] for step in diagnostics["refit"]["threshold_diagnostics"]]
    assert len(objectives) == 2 and np.isfinite(objectives).all()


def test_iteration_warnings_identify_baseline_and_refit_threshold(tmp_path, caplog):
    path = tmp_path / "input.tsv"
    pl.DataFrame(
        {
            "effect_allele_frequency": [0.01, 0.02, 0.03, 0.04] * 20,
            "beta": [2.0, 0.5, 0.01, 0.0] * 20,
            "standard_error": [0.1] * 80,
        }
    ).write_csv(path, separator="\t")
    with caplog.at_level(logging.WARNING, logger="mut_var.pipelines.inference"):
        result = run_inference_pipeline(
            str(path), highest=0.04, num_breaks=3, config=InferenceConfig(5, max_iter=1, filter_threshold=0)
        )
    assert result.height == 15
    warnings = [r.message.lower() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("baseline" in msg and "optimality_gap" in msg for msg in warnings)
    assert any("refit" in msg and "maf" in msg and "optimality_gap" in msg for msg in warnings)
