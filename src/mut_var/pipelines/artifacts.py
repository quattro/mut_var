from __future__ import annotations

# pattern: Functional Core
from typing import NamedTuple

import numpy as np
import polars as pl


class InferenceArrays(NamedTuple):
    af: np.ndarray
    beta_hat: np.ndarray
    s2: np.ndarray


class SimulationArtifacts(NamedTuple):
    truth: pl.DataFrame
    observed: pl.DataFrame
    metadata: pl.DataFrame


class SummaryArtifacts(NamedTuple):
    summary: pl.DataFrame
    components: pl.DataFrame


class AnalysisArtifacts(NamedTuple):
    inference: pl.DataFrame
    curves: pl.DataFrame
    predictions: pl.DataFrame
    summary: pl.DataFrame
    components: pl.DataFrame
    metadata: dict[str, object]
    loco: pl.DataFrame | None = None


__all__ = ["InferenceArrays", "SimulationArtifacts", "AnalysisArtifacts", "SummaryArtifacts"]
