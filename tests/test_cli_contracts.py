from io import StringIO

import polars as pl
import pytest

import mut_var.cli as cli
import mut_var.numerics.mixture_fit as mixture_fit_module

from tests.helpers import assert_no_traceback, fixture_path, patch_streams


@pytest.mark.parametrize("command", ["infer", "curve"])
@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_cli_rejects_output_aliasing_input(monkeypatch, tmp_path, command, alias):
    _, stderr = patch_streams(monkeypatch)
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
    patch_streams(monkeypatch)
    prefix = tmp_path / "output"
    output = tmp_path / ("output.inference.tsv" if command == "infer" else "output.curves.tsv")
    output.write_text("previous results\n")
    assert cli.run_cli([command, str(tmp_path / "missing.tsv"), "-o", str(prefix)]) == 2
    assert output.read_text() == "previous results\n"


@pytest.mark.parametrize("command", ["infer", "curve"])
def test_cli_preserves_existing_output_on_parse_failure(monkeypatch, tmp_path, command):
    patch_streams(monkeypatch)
    prefix = tmp_path / "output"
    output = tmp_path / ("output.inference.tsv" if command == "infer" else "output.curves.tsv")
    output.write_text("previous results\n")
    assert cli.run_cli([command, "input.tsv", "-o", str(prefix), "--unknown-option"]) == 2
    assert output.read_text() == "previous results\n"


@pytest.mark.parametrize("command", ["infer", "curve"])
def test_cli_preserves_output_on_write_failure(monkeypatch, tmp_path, command):
    _, stderr = patch_streams(monkeypatch)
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
    stdout, _ = patch_streams(monkeypatch)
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


def test_help_lists_public_commands(monkeypatch):
    stdout, _ = patch_streams(monkeypatch)
    code = cli.run_cli(["--help"])

    assert code == 0
    help_text = stdout.getvalue()
    assert "analyze" in help_text
    assert "infer" in help_text
    assert "curve" in help_text
    assert "simulate" in help_text


def test_missing_required_columns_returns_nonzero(monkeypatch, tmp_path):
    _, stderr = patch_streams(monkeypatch)
    _guard_numerics(monkeypatch)
    path = tmp_path / "sumstats.tsv"
    _write_sumstats(
        path,
        "effect_allele_frequency\tbeta\n0.2\t0.1\n",
    )

    code = cli.run_cli(["infer", str(path)])

    assert code == 2
    err = stderr.getvalue()
    assert "standard_error" in err
    assert_no_traceback(err)


def test_out_of_range_af_returns_nonzero(monkeypatch, tmp_path):
    _, stderr = patch_streams(monkeypatch)
    _guard_numerics(monkeypatch)
    path = tmp_path / "sumstats.tsv"
    _write_sumstats(
        path,
        "effect_allele_frequency\tbeta\tstandard_error\n1.2\t0.1\t0.01\n",
    )

    code = cli.run_cli(["infer", str(path)])

    assert code == 2
    err = stderr.getvalue()
    assert "effect_allele_frequency" in err
    assert_no_traceback(err)


def test_non_positive_se_returns_nonzero(monkeypatch, tmp_path):
    _, stderr = patch_streams(monkeypatch)
    _guard_numerics(monkeypatch)
    path = tmp_path / "sumstats.tsv"
    _write_sumstats(
        path,
        "effect_allele_frequency\tbeta\tstandard_error\n0.2\t0.1\t0.0\n",
    )

    code = cli.run_cli(["infer", str(path)])

    assert code == 2
    err = stderr.getvalue()
    assert "standard_error" in err
    assert_no_traceback(err)


def test_invalid_maf_grid_returns_nonzero(monkeypatch, tmp_path):
    _, stderr = patch_streams(monkeypatch)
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
    assert "lowest" in err and "highest" in err
    assert_no_traceback(err)


@pytest.mark.parametrize(
    "options, atol, rtol, constrain_spike",
    [([], 1e-6, 1e-6, False), (["--atol", "1e-7", "--rtol", "2e-7", "--constrain-spike"], 1e-7, 2e-7, True)],
)
def test_cli_infer_solver_settings(monkeypatch, sumstats_valid_path, options, atol, rtol, constrain_spike):
    _, stderr = patch_streams(monkeypatch)
    received = []
    infer = cli.run_inference_pipeline

    def record_settings(*args, **kwargs):
        received.append(kwargs["config"])
        return infer(*args, **kwargs)

    monkeypatch.setattr(cli, "run_inference_pipeline", record_settings)
    code = cli.run_cli(["infer", str(sumstats_valid_path), "--highest", "0.3", "-k", "3", "-o", "-", *options])
    assert code == 0, stderr.getvalue()
    assert received
    for config in received:
        assert (config.atol, config.rtol, config.constrain_spike) == (atol, rtol, constrain_spike)


def test_cli_maps_inference_pipeline_error_status_to_exit(monkeypatch, tmp_path):
    _, stderr = patch_streams(monkeypatch)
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
    _, stderr = patch_streams(monkeypatch)
    valid_path = tmp_path / "sumstats.tsv"
    valid_path.write_text(fixture_path("sumstats_valid.tsv").read_text(encoding="utf-8"), encoding="utf-8")

    code = cli.run_cli([str(valid_path)])

    assert code == 2
    err = stderr.getvalue()
    assert err.strip()
    assert_no_traceback(err)


@pytest.mark.parametrize("method, target", [("sigmoid", "mutvar"), ("isotonic", "-")])
def test_curve_fit_only_emits_parameters_without_plots(monkeypatch, tmp_path, method, target):
    monkeypatch.chdir(tmp_path)
    stdout, stderr = patch_streams(monkeypatch)
    args = ["curve", str(fixture_path("curve_small.tsv")), "--method", method, "--fit-only"]
    if target == "-":
        args.extend(["-o", "-"])
    assert cli.run_cli(args) == 0, stderr.getvalue()
    if target == "-":
        table = pl.read_csv(StringIO(stdout.getvalue()), separator="\t")
        assert not list(tmp_path.glob("*.tsv"))
    else:
        assert not stdout.getvalue()
        table = pl.read_csv("mutvar.curves.tsv", separator="\t")
    assert set(table["method"]) == {method}
    assert set(table["var0"]) == {0.1, 0.2}
    assert table["param_value"].is_finite().all()
    assert not list(tmp_path.glob("*.png"))


def test_default_prefix_chains_commands(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    stdout, stderr = patch_streams(monkeypatch)
    assert cli.run_cli(["simulate", "--n-rows", "1000"]) == 0
    for name in ["truth", "observed", "meta"]:
        assert (tmp_path / f"mutvar.{name}.tsv").exists()
    assert cli.run_cli(["infer", "mutvar.observed.tsv", "-k", "4", "--num-breaks", "5"]) == 0, stderr.getvalue()
    assert cli.run_cli(["curve", "mutvar.inference.tsv", "--method", "isotonic", "--fit-only"]) == 0, stderr.getvalue()
    curves = pl.read_csv("mutvar.curves.tsv", separator="\t")
    assert set(curves["method"]) == {"isotonic"}
    assert not stdout.getvalue()


def test_cli_curve_plot_prefix(monkeypatch, tmp_path):
    patch_streams(monkeypatch)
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
