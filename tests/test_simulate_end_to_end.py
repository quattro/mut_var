import numpy as np
import polars as pl

from mut_var import (
    run_inference_pipeline,
    run_simulation_pipeline,
)
from mut_var.types import InferenceConfig, SimulationConfig


def test_run_simulation_pipeline_outputs_feed_inference_pipeline_smoke(tmp_path):
    artifacts = run_simulation_pipeline(
        config=SimulationConfig(
            n_rows=256,
            seed=0,
            weights=(0.9, 0.1),
            log_var_scales=(-8.0, -5.5),
        )
    )

    observed_path = tmp_path / "observed.tsv"
    artifacts.observed.write_csv(observed_path, separator="\t")

    result_df = run_inference_pipeline(
        str(observed_path),
        lowest=1e-3,
        highest=5e-3,
        num_breaks=2,
        config=InferenceConfig(num_clusters=2, max_iter=5),
    )

    assert result_df["maf"].n_unique() >= 2
    assert result_df["value"].is_finite().all()
    sums = result_df.group_by("maf").agg(pl.col("value").sum())
    np.testing.assert_allclose(sums["value"], 1, atol=1e-8, rtol=0)
