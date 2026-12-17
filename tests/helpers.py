from __future__ import annotations

import sys

from io import StringIO
from pathlib import Path

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def fixture_path(name: str) -> Path:
    return FIXTURES_DIR / name


def assert_no_traceback(stderr_text: str) -> None:
    assert "Traceback" not in stderr_text


def patch_streams(monkeypatch):
    """Capture CLI output while pytest capture is disabled."""
    stdout = StringIO()
    stderr = StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    return stdout, stderr
