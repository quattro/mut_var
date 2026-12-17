import sys

from io import StringIO

import polars as pl
import pytest

import mut_var.cli as cli
import mut_var.numerics.mixture_fit as mixture_fit_module

from tests.helpers import assert_no_traceback, fixture_path


@pytest.mark.parametrize("command", ["infer", "curve"])
@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_cli_rejects_output_aliasing_input(monkeypatch, tmp_path, command, alias):
    _, stderr = _patch_streams(monkeypatch)
    suffix = "inference.tsv" if command == "infer" else "curves.tsv"
    prefix = tmp_path / "output"
    source = tmp_path / f"output.{suffix}" if alias == "same" else tmp_path / "input.tsv"
    source.write_text("original input\n")
    output = tmp_path / f"output.{suffix}"
    if alias == "symlink":
        output.symlink_to(source)
    elif alias == "hardlink":
        output.hardlink_to(source)

    def unexpected(*args, **kwargs):
        pytest.fail("Pipeline must not run when output aliases input")

    monkeypatch.setattr(cli, "run_inference_pipeline", unexpected)
    monkeypatch.setattr(cli, "run_curve_pipeline", unexpected)
    assert cli.run_cli([command, str(source), "-o", str(prefix)]) == 2
    assert source.read_text() == "original input\n"
    assert "same file" in stderr.getvalue()


@pytest.mark.parametrize("command", ["infer", "curve"])
def test_cli_preserves_existing_output_on_pipeline_failure(monkeypatch, tmp_path, command):
    _patch_streams(monkeypatch)
    prefix = tmp_path / "output"
    output = tmp_path / ("output.inference.tsv" if command == "infer" else "output.curves.tsv")
    output.write_text("previous results\n")
    assert cli.run_cli([command, str(tmp_path / "missing.tsv"), "-o", str(prefix)]) == 2
    assert output.read_text() == "previous results\n"


@pytest.mark.parametrize("command", ["infer", "curve"])
def test_cli_preserves_existing_output_on_parse_failure(monkeypatch, tmp_path, command):
    _patch_streams(monkeypatch)
    prefix = tmp_path / "output"
    output = tmp_path / ("output.inference.tsv" if command == "infer" else "output.curves.tsv")
    output.write_text("previous results\n")
    assert cli.run_cli([command, "input.tsv", "-o", str(prefix), "--unknown-option"]) == 2
    assert output.read_text() == "previous results\n"


@pytest.mark.parametrize("command", ["infer", "curve"])
def test_cli_preserves_output_on_write_failure(monkeypatch, tmp_path, command):
    _, stderr = _patch_streams(monkeypatch)
    prefix = tmp_path / "output"
    output = tmp_path / ("output.inference.tsv" if command == "infer" else "output.curves.tsv")
    output.write_text("previous results\n")

    class BrokenResult:
        def write_csv(self, destination, **kwargs):
            destination.write("partial data")
            raise OSError("disk full")

    monkeypatch.setattr(cli, "run_inference_pipeline", lambda *a, **k: BrokenResult())
    monkeypatch.setattr(cli, "run_curve_pipeline", lambda *a, **k: BrokenResult())
    assert (
        cli.run_cli([command, "input.tsv", "-o", str(prefix), *(["--method", "sigmoid"] if command == "curve" else [])])
        == 1
    )
    assert output.read_text() == "previous results\n"
    assert "disk full" in stderr.getvalue()
    assert sorted(p.name for p in tmp_path.iterdir()) == [output.name]


@pytest.mark.parametrize("command", ["infer", "curve"])
@pytest.mark.parametrize("destination", ["file", "stdout"])
def test_cli_writes_successful_result(monkeypatch, tmp_path, command, destination):
    stdout, _ = _patch_streams(monkeypatch)
    prefix = tmp_path / "output"
    output = tmp_path / ("output.inference.tsv" if command == "infer" else "output.curves.tsv")
    result = pl.DataFrame({"value": [0.25]})
    monkeypatch.setattr(cli, "run_inference_pipeline", lambda *a, **k: result)
    monkeypatch.setattr(cli, "run_curve_pipeline", lambda *a, **k: result)
    target = str(prefix) if destination == "file" else "-"
    assert (
        cli.run_cli([command, "input.tsv", "-o", target, *(["--method", "sigmoid"] if command == "curve" else [])]) == 0
    )
    content = output.read_text() if destination == "file" else stdout.getvalue()
    assert content == "value\n0.25\n"


def _guard_numerics(monkeypatch):
    def _unexpected_call(*_args, **_kwargs):
        raise AssertionError("Numerics should not execute for boundary validation failures.")

    monkeypatch.setattr(mixture_fit_module, "fit_baseline", _unexpected_call)


def _write_sumstats(path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _patch_streams(monkeypatch):
    stdout = StringIO()
    stderr = StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    return stdout, stderr


def test_run_cli_is_canonical_entrypoint(monkeypatch):
    stdout, _ = _patch_streams(monkeypatch)
    code = cli.run_cli(["--help"])

    assert code == 0
    help_text = stdout.getvalue()
    assert "usage:" in help_text
    assert "infer" in help_text
    assert "curve" in help_text
    assert "simulate" in help_text


def test_missing_required_columns_returns_nonzero(monkeypatch, tmp_path):
    _, stderr = _patch_streams(monkeypatch)
    _guard_numerics(monkeypatch)
    path = tmp_path / "sumstats.tsv"
    _write_sumstats(
        path,
        "effect_allele_frequency\tbeta\n0.2\t0.1\n",
    )

    code = cli.run_cli(["infer", str(path)])

    assert code == 2
    err = stderr.getvalue()
    assert "Missing required column" in err
    assert_no_traceback(err)


def test_out_of_range_af_returns_nonzero(monkeypatch, tmp_path):
    _, stderr = _patch_streams(monkeypatch)
    _guard_numerics(monkeypatch)
    path = tmp_path / "sumstats.tsv"
    _write_sumstats(
        path,
        "effect_allele_frequency\tbeta\tstandard_error\n1.2\t0.1\t0.01\n",
    )

    code = cli.run_cli(["infer", str(path)])

    assert code == 2
    err = stderr.getvalue()
    assert "within [0, 1]" in err
    assert_no_traceback(err)


def test_non_positive_se_returns_nonzero(monkeypatch, tmp_path):
    _, stderr = _patch_streams(monkeypatch)
    _guard_numerics(monkeypatch)
    path = tmp_path / "sumstats.tsv"
    _write_sumstats(
        path,
        "effect_allele_frequency\tbeta\tstandard_error\n0.2\t0.1\t0.0\n",
    )

    code = cli.run_cli(["infer", str(path)])

    assert code == 2
    err = stderr.getvalue()
    assert "strictly positive" in err
    assert_no_traceback(err)


def test_invalid_maf_grid_returns_nonzero(monkeypatch, tmp_path):
    _, stderr = _patch_streams(monkeypatch)
    _guard_numerics(monkeypatch)
    path = tmp_path / "sumstats.tsv"
    _write_sumstats(
        path,
        "effect_allele_frequency\tbeta\tstandard_error\n0.2\t0.1\t0.01\n",
    )

    code = cli.run_cli(
        [
            "infer",
            str(path),
            "--lowest",
            "0.1",
            "--highest",
            "0.05",
            "--num-breaks",
            "10",
        ]
    )

    assert code == 2
    err = stderr.getvalue()
    assert "lowest must be strictly less than highest" in err
    assert_no_traceback(err)


def test_cli_infer_success_writes_dataframe(monkeypatch, tmp_path):
    stdout, stderr = _patch_streams(monkeypatch)
    valid_path = tmp_path / "sumstats.tsv"
    valid_path.write_text(fixture_path("sumstats_valid.tsv").read_text(encoding="utf-8"), encoding="utf-8")
    captured = {}
    monkeypatch.setattr(
        cli,
        "run_inference_pipeline",
        lambda path, **kwargs: (
            captured.setdefault(
                "call",
                (path, kwargs["af_col"], kwargs["beta_col"], kwargs["se_col"]),
            )
            and pl.DataFrame(
                {
                    "mu0": [0.0],
                    "var0": [0.1],
                    "maf": [0.001],
                    "name": ["pi0"],
                    "value": [1.0],
                }
            )
        ),
    )

    monkeypatch.chdir(tmp_path)
    code = cli.run_cli(["infer", str(valid_path)])

    assert code == 0
    assert captured["call"] == (str(valid_path), "effect_allele_frequency", "beta", "standard_error")
    assert not stdout.getvalue()
    assert "mu0" in (tmp_path / "mutvar.inference.tsv").read_text()
    err = stderr.getvalue()
    assert "infer: loading data" in err
    assert "infer: writing output" in err
    assert_no_traceback(err)


@pytest.mark.parametrize(
    "options,expected_atol,expected_rtol",
    [([], 1e-6, 1e-6), (["--atol", "1e-7", "--rtol", "2e-7"], 1e-7, 2e-7)],
)
def test_cli_infer_passes_atol_rtol_to_pipeline_config(monkeypatch, tmp_path, options, expected_atol, expected_rtol):
    _, stderr = _patch_streams(monkeypatch)
    valid_path = tmp_path / "sumstats.tsv"
    valid_path.write_text(fixture_path("sumstats_valid.tsv").read_text(encoding="utf-8"), encoding="utf-8")
    captured = {}

    def _fake_pipeline(*_args, **kwargs):
        captured["config"] = kwargs["config"]
        return pl.DataFrame(
            {
                "mu0": [0.0],
                "var0": [0.1],
                "maf": [0.001],
                "name": ["pi0"],
                "value": [1.0],
            }
        )

    monkeypatch.setattr(cli, "run_inference_pipeline", _fake_pipeline)

    monkeypatch.chdir(tmp_path)
    code = cli.run_cli(["infer", str(valid_path), *options])

    assert code == 0
    assert captured["config"].atol == expected_atol
    assert captured["config"].rtol == expected_rtol
    assert_no_traceback(stderr.getvalue())


def test_cli_infer_leaves_spike_constraint_disabled_by_default(monkeypatch, tmp_path):
    _, stderr = _patch_streams(monkeypatch)
    valid_path = tmp_path / "sumstats.tsv"
    valid_path.write_text(fixture_path("sumstats_valid.tsv").read_text(encoding="utf-8"), encoding="utf-8")
    captured = {}

    def _fake_pipeline(*_args, **kwargs):
        captured["config"] = kwargs["config"]
        return pl.DataFrame(
            {
                "mu0": [0.0],
                "var0": [0.1],
                "maf": [0.001],
                "name": ["pi0"],
                "value": [1.0],
            }
        )

    monkeypatch.setattr(cli, "run_inference_pipeline", _fake_pipeline)

    monkeypatch.chdir(tmp_path)
    code = cli.run_cli(["infer", str(valid_path)])

    assert code == 0
    assert captured["config"].constrain_spike is False
    assert_no_traceback(stderr.getvalue())


def test_cli_infer_constrain_spike_flag_enables_refit_spike_constraint(monkeypatch, tmp_path):
    _, stderr = _patch_streams(monkeypatch)
    valid_path = tmp_path / "sumstats.tsv"
    valid_path.write_text(fixture_path("sumstats_valid.tsv").read_text(encoding="utf-8"), encoding="utf-8")
    captured = {}

    def _fake_pipeline(*_args, **kwargs):
        captured["config"] = kwargs["config"]
        return pl.DataFrame(
            {
                "mu0": [0.0],
                "var0": [0.1],
                "maf": [0.001],
                "name": ["pi0"],
                "value": [1.0],
            }
        )

    monkeypatch.setattr(cli, "run_inference_pipeline", _fake_pipeline)

    monkeypatch.chdir(tmp_path)
    code = cli.run_cli(["infer", str(valid_path), "--constrain-spike"])

    assert code == 0
    assert captured["config"].constrain_spike is True
    assert_no_traceback(stderr.getvalue())


def test_cli_maps_inference_pipeline_error_status_to_exit(monkeypatch, tmp_path):
    _, stderr = _patch_streams(monkeypatch)
    valid_path = tmp_path / "sumstats.tsv"
    valid_path.write_text(fixture_path("sumstats_valid.tsv").read_text(encoding="utf-8"), encoding="utf-8")

    def _raise_error(*_args, **_kwargs):
        raise RuntimeError("objective became non-finite")

    monkeypatch.setattr(cli, "run_inference_pipeline", _raise_error)

    monkeypatch.chdir(tmp_path)
    code = cli.run_cli(["infer", str(valid_path)])

    assert code == 1
    err = stderr.getvalue()
    assert "non-finite" in err
    assert_no_traceback(err)


def test_cli_requires_explicit_subcommand(monkeypatch, tmp_path):
    _, stderr = _patch_streams(monkeypatch)
    valid_path = tmp_path / "sumstats.tsv"
    valid_path.write_text(fixture_path("sumstats_valid.tsv").read_text(encoding="utf-8"), encoding="utf-8")

    code = cli.run_cli([str(valid_path)])

    assert code == 2
    err = stderr.getvalue()
    assert "invalid choice" in err
    assert_no_traceback(err)


def test_curve_subcommand_runs_fit_only_and_writes_fitted_samples(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    stdout, stderr = _patch_streams(monkeypatch)

    code = cli.run_cli(["curve", str(fixture_path("curve_small.tsv")), "--method", "sigmoid", "--fit-only"])

    assert code == 0
    assert not stdout.getvalue()
    out = (tmp_path / "mutvar.curves.tsv").read_text()
    assert "var0" in out
    assert "param_name" in out
    assert "param_value" in out
    err = stderr.getvalue()
    assert "curve: starting curve pipeline" in err
    assert "curve: writing output" in err
    assert_no_traceback(err)


def test_curve_subcommand_passes_method_to_pipeline(monkeypatch):
    stdout, stderr = _patch_streams(monkeypatch)
    captured = {}

    def _fake_pipeline(path, **kwargs):
        captured["call"] = (path, kwargs["generate_plots"], kwargs["method"])
        return pl.DataFrame(
            {
                "var0": [0.1],
                "method": ["isotonic"],
                "param_name": ["y_0"],
                "param_value": [0.21],
            }
        )

    monkeypatch.setattr(cli, "run_curve_pipeline", _fake_pipeline)

    code = cli.run_cli(["curve", "input.tsv", "--method", "isotonic", "--fit-only", "-o", "-"])

    assert code == 0
    assert captured["call"] == ("input.tsv", False, "isotonic")
    assert "param_value" in stdout.getvalue()
    assert_no_traceback(stderr.getvalue())


def test_default_prefix_chains_commands(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    stdout, stderr = _patch_streams(monkeypatch)
    assert cli.run_cli(["simulate", "--n-rows", "1000"]) == 0
    for name in ["truth", "observed", "meta"]:
        assert (tmp_path / f"mutvar.{name}.tsv").exists()
    assert cli.run_cli(["infer", "mutvar.observed.tsv", "-k", "4", "--num-breaks", "5"]) == 0, stderr.getvalue()
    assert cli.run_cli(["curve", "mutvar.inference.tsv", "--method", "isotonic", "--fit-only"]) == 0, stderr.getvalue()
    assert (tmp_path / "mutvar.curves.tsv").exists()
    assert not stdout.getvalue()


def test_cli_curve_plot_prefix(monkeypatch, tmp_path):
    _patch_streams(monkeypatch)
    prefix = tmp_path / "nested" / "trait.v1"
    assert (
        cli.run_cli(["curve", str(fixture_path("curve_small.tsv")), "--method", "sigmoid", "--output", str(prefix)])
        == 0
    )
    assert sorted(p.name for p in prefix.parent.iterdir()) == [
        "trait.v1.curves.tsv",
        "trait.v1.sigmoid.var_0.png",
        "trait.v1.sigmoid.var_1.png",
    ]
