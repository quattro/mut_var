import json

from typing import Any

import numpy as np
import polars as pl
import pytest

import mut_var.cli as cli
import mut_var.pipelines.analysis as analysis

from mut_var import InferenceConfig, run_analysis_pipeline, summarize_mutational_effects
from tests.helpers import patch_streams


@pytest.fixture
def observations(tmp_path):
    rng = np.random.default_rng(53)
    n = 1800
    path = tmp_path / "data.tsv"
    df = pl.DataFrame(
        {
            "chrom": ["1"] * 600 + ["chr2"] * 600 + ["CHR22"] * 600,
            "effect_allele_frequency": np.tile([0.001, 0.002, 0.004, 0.008, 0.02, 0.04], 300),
            "beta": rng.normal(size=n) * np.where(rng.random(n) < 0.2, 0.6, 0.1),
            "standard_error": [0.1] * n,
        }
    ).with_columns(id=pl.col("chrom") + ":43:A:T")
    df.vstack(
        pl.DataFrame(
            {
                "chrom": ["chrX", "MT", "23", "bad"],
                "effect_allele_frequency": [0.00001] * 4,
                "beta": [1.0] * 4,
                "standard_error": [-1.0] * 4,
                "id": ["chrX:4", "MT:3", "23:1", "1"],
            }
        )
    ).write_csv(path, separator="\t")
    return str(path)


def test_moments_from_selected_fit():
    params = pl.DataFrame(
        {
            "method": ["growth_smooth"] * 4,
            "var0": [0.0, 0.0, 4.0, 4.0],
            "param_name": ["selection", "mutation_proportion"] * 2,
            "param_value": [0.0, 0.75, 1.0, 0.25],
        }
    )
    summary, components = summarize_mutational_effects(params)
    assert summary["mean_squared_effect"][0] == 1
    assert summary["mutational_variance"][0] is None
    assert components["contribution_fraction"].to_list() == [0.0, 1.0]
    scaled = summarize_mutational_effects(params, mutation_rate=0.2, phenotypic_variance=2.0)
    assert scaled.summary["mutational_variance"][0] == 0.4
    assert scaled.components["mutational_heritability"].sum() == 0.2
    with pytest.raises(ValueError, match="sum to one"):
        summarize_mutational_effects(params.with_columns(param_value=pl.lit(0.1)))
    with pytest.raises(ValueError, match="duplicate"):
        summarize_mutational_effects(params.vstack(params))
    with pytest.raises(ValueError, match="requires"):
        summarize_mutational_effects(params, phenotypic_variance=2)


@pytest.mark.parametrize(
    "options",
    [
        dict(loco=True),
        dict(loco_approx=True),
        dict(loco=True, loco_approx=True, chr_col="chrom"),
        dict(chr_col="chrom", chr_from_var_id="id"),
        dict(methods=["sigmoid"]),
        dict(mutation_rate=np.inf),
        dict(phenotypic_variance=0),
    ],
)
def test_reject_before_load(options):
    with pytest.raises(ValueError):
        kwargs: dict[str, Any] = {"mutation_rate": 0.2, **options}
        run_analysis_pipeline("missing.tsv", **kwargs)


def test_autosomes_and_deletion_estimates(observations, caplog):
    options: dict[str, Any] = dict(
        mutation_rate=0.1, chr_col="chrom", config=InferenceConfig(num_clusters=5), num_breaks=5
    )
    result = run_analysis_pipeline(observations, loco=True, **options)
    assert "Dropped 4" in caplog.text
    assert result.inference["maf"].min() == pytest.approx(0.001)
    assert result.loco is not None
    assert set(result.loco["chromosome"]) == {1, 2, 22}
    assert result.loco["n_retained"].to_list() == [1200] * 3
    assert result.loco["failure_reason"].null_count() == 3
    full = run_analysis_pipeline(observations, **options)
    assert result.inference.equals(full.inference)
    assert result.summary.select(full.summary.columns).equals(full.summary)
    vm = result.loco["mutational_variance"].to_numpy()
    assert np.ptp(vm) > 0
    np.testing.assert_allclose(result.loco["delta"], vm - full.summary["mutational_variance"].item())


def test_loco_retains_full_grid_when_a_signal_disappears(observations, monkeypatch):
    from mut_var.numerics import mixture_fit
    from mut_var.types import RESULTS, Solution

    # Only chr1 supports the largest signal. The middle signal never survives
    # full-data filtering. Each MAF stratum has identical component frequencies.
    labels = np.repeat(np.tile([0, 1, 0, 1], 75), 6)
    labels[:300] = 3
    params = mixture_fit.Params(np.full(4, 0.25), np.zeros(3), np.array([0.01, 0.1, 1.0]))
    state = mixture_fit.FitState(np.eye(4)[labels], params)
    monkeypatch.setattr(mixture_fit, "prepare_fit_state", lambda **kw: Solution(state, RESULTS.successful))
    original = analysis._infer_arrays
    frames = []

    def record(*args):
        output = original(*args)
        frames.append(output[0])
        return output

    monkeypatch.setattr(analysis, "_infer_arrays", record)
    result = run_analysis_pipeline(
        observations,
        loco=True,
        mutation_rate=0.1,
        chr_col="chrom",
        config=InferenceConfig(num_clusters=4, filter_threshold=0.05),
        num_breaks=5,
    )
    assert result.loco is not None
    assert result.loco["failure_reason"].null_count() == 3
    for frame in frames:
        assert set(frame["var0"]) == {0.0, 0.01, 1.0}
    without_chr1 = frames[1]
    assert without_chr1.filter(pl.col("var0") == 1.0)["value"].max() == pytest.approx(0, abs=1e-10)
    # Only the 0.01 signal contributes after deleting chr1.
    assert 0 < result.loco.filter(pl.col("chromosome") == 1)["mutational_variance"].item() <= 0.002


def test_cli_analysis_and_reuse(observations, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _, err = patch_streams(monkeypatch)
    assert (
        cli.run_cli(
            [
                "analyze",
                observations,
                "--mutation-rate",
                ".1",
                "--chr-from-var-id",
                "id",
                "-k",
                "5",
                "--num-breaks",
                "5",
                "--loco",
            ]
        )
        == 0
    ), err.getvalue()
    for name in ["curves", "loco"]:
        assert (tmp_path / f"mutvar.{name}.pdf").read_bytes().startswith(b"%PDF")
    meta = json.loads((tmp_path / "mutvar.metadata.json").read_text())
    assert meta["inference"]["n_excluded"] == 4
    assert meta["methods"] == ["varying_spectrum"]
    source = "mutvar.inference.tsv"
    assert (
        cli.run_cli(["curve", source, "--no-plots", "--method", "varying_spectrum", "growth_smooth", "-o", "sub/fit"])
        == 0
    ), err.getvalue()
    assert not (tmp_path / "sub/fit.curves.pdf").exists()
    for name in ["curves", "predictions", "components", "summary"]:
        table = pl.read_csv(f"sub/fit.{name}.tsv", separator="\t")
        assert table["method"].unique(maintain_order=True).to_list() == ["varying_spectrum", "growth_smooth"]
        if name in ("curves", "predictions"):
            assert table.filter(pl.col("method") == "varying_spectrum").equals(
                pl.read_csv(f"mutvar.{name}.tsv", separator="\t").select(table.columns)
            )
        if name == "summary":
            assert table["mutational_variance"].null_count() == 2
            assert table["inference_converged"].null_count() == 0
    # Reusing a prefix can leave stale diagnostics alongside a valid table.
    meta["inference_sha256"] = "stale"
    (tmp_path / "mutvar.metadata.json").write_text(json.dumps(meta))
    assert cli.run_cli(["curve", source, "--no-plots", "-o", "stale"]) == 0, err.getvalue()
    summary = pl.read_csv("stale.summary.tsv", separator="\t")
    assert summary["inference_converged"].item() is None
    assert "metadata" in err.getvalue().lower()


@pytest.mark.parametrize("all_failed", [False, True])
def test_loco_failures_preserve_full_fit(observations, tmp_path, monkeypatch, all_failed):
    monkeypatch.chdir(tmp_path)
    _, err = patch_streams(monkeypatch)
    original = analysis._infer_arrays
    # The first input row is a unique marker for chromosome 1.
    marker = pl.read_csv(observations, separator="\t", columns=["beta"])["beta"][0]

    def fail_deletion(arrays, *args):
        if marker not in arrays.beta_hat or (all_failed and len(arrays.af) == 1200):
            raise RuntimeError("empty subset")
        return original(arrays, *args)

    monkeypatch.setattr(analysis, "_infer_arrays", fail_deletion)
    code = cli.run_cli(
        [
            "analyze",
            observations,
            "--chr-col",
            "chrom",
            "--loco",
            "--mutation-rate",
            ".1",
            "-k",
            "5",
            "--num-breaks",
            "5",
            "--no-plots",
        ]
    )
    assert code == int(all_failed), err.getvalue()
    assert "LOCO" in err.getvalue() and "empty subset" in err.getvalue()
    summary = pl.read_csv("mutvar.summary.tsv", separator="\t")
    assert summary["jackknife_status"].item() == "incomplete"
    assert summary["mutational_variance_se"].item() is None
    table = pl.read_csv("mutvar.loco.tsv", separator="\t")
    failed = table.filter(pl.col("status") == "failed")
    assert set(failed["chromosome"]) == ({1, 2, 22} if all_failed else {1})
    assert set(failed["failure_reason"]) == {"empty subset"}
    assert failed["delta"].null_count() == failed.height
    assert table["delta"].null_count() == failed.height


def test_no_autosomes_and_one_autosome(tmp_path):
    path = tmp_path / "input.tsv"
    for chrom, reason in [("chrMT", "no autosomal"), ("chr1", "at least two")]:
        path.write_text(f"chr\teffect_allele_frequency\tbeta\tstandard_error\n{chrom}\t0.1\t0.2\t0.1\n")
        with pytest.raises(ValueError, match=reason):
            run_analysis_pipeline(str(path), mutation_rate=0.1, chr_col="chr", loco=True)


def test_analysis_rejects_aliased_summary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    patch_streams(monkeypatch)
    source = tmp_path / "mutvar.summary.tsv"
    source.write_text("original")
    assert cli.run_cli(["analyze", str(source), "--mutation-rate", ".1"]) == 2
    assert source.read_text() == "original"


def test_quadratic_loco_propagates_curves_and_moments(observations):
    result = run_analysis_pipeline(
        observations,
        loco_approx=True,
        mutation_rate=0.1,
        phenotypic_variance=2.0,
        chr_col="chrom",
        config=InferenceConfig(num_clusters=5, constrain_spike=True),
        num_breaks=5,
        methods=["varying_spectrum", "growth_smooth"],
    )
    assert result.loco is not None and result.loco_predictions is not None
    assert result.metadata["loco_method"] == "quadratic"
    assert result.loco_predictions.height == 3 * result.predictions.height
    for summary in result.summary.iter_rows(named=True):
        method = pl.col("method") == summary["method"]
        rows = result.loco.filter(method).sort("chromosome")
        vm = rows["mutational_variance"].to_numpy()
        se = np.sqrt(2) * vm.std()
        assert se > 0
        assert summary["mutational_variance_se"] == pytest.approx(se)
        assert summary["mutational_heritability_se"] == pytest.approx(se / 2)
        curves = result.loco_predictions.filter(method)
        zero = (
            curves.filter(pl.col("maf") == 0)
            .group_by("chromosome")
            .agg(vm=(0.2 * pl.col("var0") * pl.col("predicted")).sum())
            .sort("chromosome")
        )
        np.testing.assert_allclose(zero["vm"], vm)
        grid = result.predictions.filter(method)
        assert grid.filter(pl.col("maf") == 1e-8)["extrapolated"].all()
        assert grid.drop_nulls("observed")["observed_se"].null_count() == 0
        assert grid["predicted_se"].null_count() == 0
        assert (grid["lower_95"] <= grid["predicted"]).all()
        assert (grid["upper_95"] >= grid["predicted"]).all()
        components = result.components.filter(method)
        np.testing.assert_allclose(
            components["mutation_proportion_se"], grid.filter(pl.col("maf") == 0)["predicted_se"]
        )


def test_exact_loco_keeps_missing_observations_separate_from_predictions(observations):
    # Only chromosome 1 supplies the lowest threshold. Its deletion shifts
    # the exact grid, but the curve can still be evaluated at the old MAF.
    af = "effect_allele_frequency"
    data = pl.read_csv(observations, separator="\t", schema_overrides={"chrom": pl.String})
    data.with_columns(
        pl.when((pl.col("chrom") == "1") & (pl.col(af) == 0.001)).then(0.0005).otherwise(pl.col(af)).alias(af)
    ).write_csv(observations, separator="\t")
    result = run_analysis_pipeline(
        observations,
        loco=True,
        mutation_rate=0.1,
        chr_col="chrom",
        config=InferenceConfig(num_clusters=5),
        num_breaks=5,
    )
    assert result.loco_predictions is not None
    first = result.predictions.filter(pl.col("maf") == 0.0005)
    assert first.height and first["observed"].null_count() == 0
    assert first["observed_se"].null_count() == first.height
    assert first["predicted_se"].null_count() == 0
    deletion = result.loco_predictions.filter((pl.col("chromosome") == 1) & (pl.col("maf") == 0.0005))
    assert deletion.height == first.height
    assert deletion["observed"].null_count() == first.height
    assert deletion["extrapolated"].all()
    assert deletion["predicted"].sum() == pytest.approx(1.0)


def test_partial_model_failure_preserves_other_model_bands(observations, monkeypatch):
    from matplotlib import pyplot as plt
    from matplotlib.container import ErrorbarContainer

    from mut_var.plotting import plot_curves

    original = analysis._fit_joint

    def fail_first_method(df, method, *args):
        """Only the deletion fits for the first method should fail."""
        if method == "varying_spectrum" and not df.equals(full):
            raise RuntimeError("curve failed")
        return original(df, method, *args)

    options: dict[str, Any] = dict(
        mutation_rate=0.1, chr_col="chrom", config=InferenceConfig(num_clusters=5), num_breaks=5
    )
    full = run_analysis_pipeline(observations, **options).inference
    monkeypatch.setattr(analysis, "_fit_joint", fail_first_method)
    result = run_analysis_pipeline(
        observations, loco_approx=True, methods=["varying_spectrum", "growth_smooth"], **options
    )
    assert result.summary["mutational_variance_se"].is_null().to_list() == [True, False]
    fig = plot_curves(result.predictions)
    try:
        assert any(isinstance(c, ErrorbarContainer) for c in fig.axes[0].containers)
    finally:
        plt.close(fig)


def test_cli_target_size_scales_moments_and_loco(observations, tmp_path, monkeypatch):
    """The per-site and direct haploid forms must give the same deletion estimates."""
    monkeypatch.chdir(tmp_path)
    _, err = patch_streams(monkeypatch)
    common = [
        "analyze",
        observations,
        "--chr-col",
        "chrom",
        "-k",
        "5",
        "--num-breaks",
        "5",
        "--phenotypic-variance",
        "2",
        "--loco-approx",
        "--no-plots",
    ]
    site = ["--mutation-rate", "1.2e-8", "--target-size", "30000000"]
    assert cli.run_cli([*common, *site, "-o", "site"]) == 0, err.getvalue()
    assert cli.run_cli([*common, "--mutation-rate", ".36", "-o", "direct"]) == 0, err.getvalue()
    summary = pl.read_csv("site.summary.tsv", separator="\t")
    row = summary.row(0, named=True)
    assert row["target_size"] == 30_000_000
    assert row["per_site_mutation_rate"] == pytest.approx(1.2e-8)
    assert row["mutation_rate"] == pytest.approx(0.36)
    assert row["mutational_variance"] == pytest.approx(0.72 * row["mean_squared_effect"])
    assert row["mutational_variance_se"] > 0
    direct = pl.read_csv("direct.summary.tsv", separator="\t")
    for field in (
        "mutational_variance",
        "mutational_heritability",
        "mutational_variance_se",
        "mutational_heritability_se",
    ):
        assert row[field] == pytest.approx(direct[field].item())
    metadata = json.loads((tmp_path / "site.metadata.json").read_text())
    assert metadata["mutation_rate"] == pytest.approx(0.36)
    assert metadata["options"]["mutation_rate"] == pytest.approx(1.2e-8)
    assert metadata["options"]["target_size"] == 30_000_000
    assert cli.run_cli(["curve", "site.inference.tsv", *site, "--no-plots", "-o", "reuse"]) == 0, err.getvalue()
    reuse = pl.read_csv("reuse.summary.tsv", separator="\t")
    assert reuse["mutational_variance"].item() == pytest.approx(row["mutational_variance"])
    assert reuse["target_size"].item() == 30_000_000


@pytest.mark.parametrize(
    "flags",
    [
        ["--target-size", "30"],
        ["--mutation-rate", ".1", "--target-size", "0"],
        ["--mutation-rate", ".1", "--target-size", "-1"],
        ["--mutation-rate", ".1", "--target-size", "1.5"],
        ["--mutation-rate", "1e308", "--target-size", "30"],
        ["--method", "sigmoid", "--mutation-rate", ".1", "--target-size", "30"],
    ],
)
def test_curve_rejects_invalid_rate_scaling_before_reading(flags, monkeypatch):
    _, err = patch_streams(monkeypatch)
    assert cli.run_cli(["curve", "missing.tsv", *flags]) == 2
    assert "missing.tsv" not in err.getvalue()
