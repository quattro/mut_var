import polars as pl

import mut_var.cli as cli

from tests.helpers import assert_no_traceback, patch_streams


def test_simulate_invalid_weight_vector_returns_exit_2(monkeypatch, tmp_path):
    _, stderr = patch_streams(monkeypatch)

    code = cli.run_cli(
        [
            "simulate",
            "--output-prefix",
            "sim",
            "--output-dir",
            str(tmp_path),
            "--weights",
            "1.0",
            "--log-var-scales",
            "-8.0",
        ]
    )

    assert code == 2
    err = stderr.getvalue()
    assert "weights" in err
    assert_no_traceback(err)


def test_simulate_mismatched_weights_and_scales_returns_exit_2(monkeypatch, tmp_path):
    _, stderr = patch_streams(monkeypatch)

    code = cli.run_cli(
        [
            "simulate",
            "--output-prefix",
            "sim",
            "--output-dir",
            str(tmp_path),
            "--weights",
            "0.9,0.1",
            "--log-var-scales",
            "-8.0",
        ]
    )

    assert code == 2
    err = stderr.getvalue()
    assert "same length" in err
    assert_no_traceback(err)


def test_simulate_runtime_failure_maps_to_exit_1(monkeypatch, tmp_path):
    _, stderr = patch_streams(monkeypatch)

    def _raise_runtime(*_args, **_kwargs):
        raise RuntimeError("simulation became non-finite")

    monkeypatch.setattr(cli, "run_simulation_pipeline", _raise_runtime, raising=False)

    code = cli.run_cli(
        [
            "simulate",
            "--output-prefix",
            "sim",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert code == 1
    err = stderr.getvalue()
    assert "non-finite" in err
    assert_no_traceback(err)


def test_simulate_writes_aligned_tables_with_custom_prefix(monkeypatch, tmp_path):
    stdout, stderr = patch_streams(monkeypatch)
    code = cli.run_cli(
        ["simulate", "--output-prefix", "sim", "--output-dir", str(tmp_path), "--n-rows", "32", "--seed", "42"]
    )
    assert code == 0, stderr.getvalue()
    assert stdout.getvalue() == ""
    truth, observed, metadata = (
        pl.read_csv(tmp_path / f"sim.{name}.tsv", separator="\t") for name in ("truth", "observed", "meta")
    )
    assert truth.height == observed.height == 32
    assert truth["row_id"].equals(observed["row_id"])
    assert (observed["standard_error"] > 0).all()
    assert set(metadata["seed"]) == {42}
    assert set(metadata["n_rows"]) == {32}
