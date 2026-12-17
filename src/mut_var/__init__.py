# SPDX-FileCopyrightText: 2025-present Nicholas Mancuso <nmancuso@usc.edu>
#
# SPDX-License-Identifier: MIT

"""Public mutation-variance workflows, configuration and result types."""

from importlib.metadata import PackageNotFoundError, version  # pragma: no cover

from .pipelines import (
    AnalysisArtifacts,
    run_analysis_pipeline,
    run_curve_pipeline,
    run_inference_pipeline,
    run_simulation_pipeline,
    SimulationArtifacts,
    summarize_mutational_effects,
    SummaryArtifacts,
)
from .types import InferenceConfig, SimulationConfig

try:
    # Change here if project is renamed and does not equal the package name
    dist_name = __name__
    __version__ = version(dist_name)
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError

__all__ = [
    "AnalysisArtifacts",
    "SummaryArtifacts",
    "run_analysis_pipeline",
    "summarize_mutational_effects",
    "__version__",
    "run_curve_pipeline",
    "run_inference_pipeline",
    "run_simulation_pipeline",
    "InferenceConfig",
    "SimulationConfig",
    "SimulationArtifacts",
]
