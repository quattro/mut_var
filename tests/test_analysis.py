import json
import logging

from typing import Any

import numpy as np
import polars as pl
import pytest

import mut_var.cli as cli
import mut_var.pipelines.analysis as analysis

from mut_var import InferenceConfig, run_analysis_pipeline, summarize_mutational_effects
from tests.test_cli_contracts import _patch_streams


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


def test_autosomes_and_deletion_estimates(observations, caplog, tmp_path):
    options: dict[str, Any] = dict(
        mutation_rate=0.1, chr_col="chrom", config=InferenceConfig(num_clusters=5), num_breaks=5
    )
    result = run_analysis_pipeline(observations, loco=True, **options)
    assert "Dropped 4" in caplog.text
    assert result.inference["maf"].min() == pytest.approx(0.001)
    assert result.loco is not None
    assert result.loco["chromosome"].to_list() == [1, 2, 22]
    assert result.loco["n_retained"].to_list() == [1200] * 3
    assert result.loco["failure_reason"].null_count() == 3
    subset = tmp_path / "subset.tsv"
    pl.read_csv(observations, separator="\t", schema_overrides={"chrom": pl.String}).filter(
        pl.col("chrom") != "chr2"
    ).write_csv(subset, separator="\t")
    independent = run_analysis_pipeline(str(subset), **options)
    vm = independent.summary["mutational_variance"][0]
    assert result.loco["mutational_variance"][1] == pytest.approx(vm)
    assert result.loco["delta"][1] == pytest.approx(vm - result.summary["mutational_variance"][0])


def test_cli_analysis_and_reuse(observations, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _, err = _patch_streams(monkeypatch)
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
                pl.read_csv(f"mutvar.{name}.tsv", separator="\t")
            )
        if name == "summary":
            assert table["mutational_variance"].null_count() == 2
            assert table["inference_converged"].null_count() == 0
    (tmp_path / source).write_text("changed")
    assert cli._inference_stats(source, logging.getLogger(__name__)) is None


@pytest.mark.parametrize("all_failed", [False, True])
def test_loco_failures_preserve_full_fit(observations, tmp_path, monkeypatch, all_failed):
    monkeypatch.chdir(tmp_path)
    _, err = _patch_streams(monkeypatch)
    original = analysis._infer_arrays
    calls = 0

    def fail_deletion(*args):
        nonlocal calls
        calls += 1
        if calls == 2 or (all_failed and calls > 1):
            raise RuntimeError("empty subset")
        return original(*args)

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
    assert "LOCO ANALYSIS COMPLETED WITH WARNINGS" in err.getvalue()
    assert (tmp_path / "mutvar.summary.tsv").exists()
    table = pl.read_csv("mutvar.loco.tsv", separator="\t")
    assert table["failure_reason"][0] == "empty subset"
    assert table["delta"].null_count() == (3 if all_failed else 1)


def test_no_autosomes_and_one_autosome(tmp_path):
    path = tmp_path / "input.tsv"
    for chrom, reason in [("chrMT", "no autosomal"), ("chr1", "at least two")]:
        path.write_text(f"chr\teffect_allele_frequency\tbeta\tstandard_error\n{chrom}\t0.1\t0.2\t0.1\n")
        with pytest.raises(ValueError, match=reason):
            run_analysis_pipeline(str(path), mutation_rate=0.1, chr_col="chr", loco=True)


def test_analysis_rejects_aliased_summary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_streams(monkeypatch)
    source = tmp_path / "mutvar.summary.tsv"
    source.write_text("original")
    assert cli.run_cli(["analyze", str(source), "--mutation-rate", ".1"]) == 2
    assert source.read_text() == "original"
