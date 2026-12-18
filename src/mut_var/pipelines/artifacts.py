"""Array inputs and tabular results shared by the workflow and CLI layers."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import polars as pl


class InferenceArrays(NamedTuple):
    """Aligned allele frequencies, effect estimates and squared standard errors."""

    af: np.ndarray
    beta_hat: np.ndarray
    s2: np.ndarray


class SimulationArtifacts(NamedTuple):
    """Latent truth, observable summary statistics and diagnostics by frequency decile."""

    truth: pl.DataFrame
    observed: pl.DataFrame
    metadata: pl.DataFrame


class SummaryArtifacts(NamedTuple):
    """Per-model moments and the contribution from each variance component."""

    summary: pl.DataFrame
    components: pl.DataFrame


class AnalysisArtifacts(NamedTuple):
    """Inference and selected fits with provenance and optional chromosome deletion results."""

    inference: pl.DataFrame
    curves: pl.DataFrame
    predictions: pl.DataFrame
    summary: pl.DataFrame
    components: pl.DataFrame
    metadata: dict[str, object]
    loco: pl.DataFrame | None = None
    loco_predictions: pl.DataFrame | None = None


__all__ = ["InferenceArrays", "SimulationArtifacts", "AnalysisArtifacts", "SummaryArtifacts"]
