"""Check saved benchmark reports independently of the timing run."""

import json
import subprocess
import sys

import pytest

from benchmarks import infer_runtime as gate


def test_release_gate_accepts_valid_report():
    passed, errors = gate.evaluate_release_gate_payload(
        {
            "comparison": {"improvement_percent": 25.0, "threshold_percent": 20.0, "passed": True},
        }
    )
    assert passed
    assert errors == []


@pytest.mark.parametrize(
    "comparison",
    [
        {"improvement_percent": 10.0, "threshold_percent": 20.0, "passed": True},
        {"improvement_percent": 25.0, "threshold_percent": 20.0, "passed": False},
        {"improvement_percent": "invalid", "passed": True},
        None,
    ],
)
def test_release_gate_rejects_invalid_report(comparison):
    passed, errors = gate.evaluate_release_gate_payload({"comparison": comparison})
    assert not passed
    assert errors


@pytest.mark.parametrize("field", ["improvement_percent", "threshold_percent"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_release_gate_rejects_nonfinite_metrics(field, value):
    comparison = {"improvement_percent": 25.0, "threshold_percent": 20.0, "passed": True}
    comparison[field] = value
    passed, errors = gate.evaluate_release_gate_payload({"comparison": comparison})
    assert not passed
    assert errors


@pytest.mark.parametrize("improvement, expected_code", [(25.0, 0), (10.0, 1)])
def test_release_gate_reads_report_file(tmp_path, improvement, expected_code):
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "comparison": {"improvement_percent": improvement, "threshold_percent": 20.0, "passed": True},
            }
        )
    )
    result = subprocess.run(
        [sys.executable, "-m", "benchmarks.infer_runtime", "--report", str(report)], capture_output=True, text=True
    )
    assert result.returncode == expected_code, result.stderr
    assert ("PASS" if expected_code == 0 else "FAIL") in result.stdout
