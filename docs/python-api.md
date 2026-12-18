# Python API

## Workflow APIs

```python
from mut_var import run_analysis_pipeline

result = run_analysis_pipeline("sumstats.tsv", mutation_rate=0.1, chr_col="CHR", loco=True)
print(result.summary)
```

Use `loco_approx=True` in place of `loco=True` for experimental quadratic deletions.
Both return deletion estimates in `result.loco`, curves in `result.loco_predictions`
and jackknife SEs in the summary, component and prediction tables.

The Python API takes the target-wide haploid rate $U$ directly. For a per-site
rate, pass `mutation_rate=1.2e-8 * 30_000_000` with appropriate values for your target.
The example rate is illustrative. This pipeline returns tables in memory.
The single-method `run_curve_pipeline` retains its Python default of `sigmoid`.
Pass `method="varying_spectrum"` to match the CLI.

::: mut_var.run_analysis_pipeline

::: mut_var.summarize_mutational_effects

::: mut_var.run_inference_pipeline

-----

::: mut_var.run_curve_pipeline
    options:
        show_bases: true

-----

::: mut_var.run_simulation_pipeline

-----

## Public Configs

::: mut_var.InferenceConfig

-----

::: mut_var.SimulationConfig

-----

## Numerics APIs

Numerics implementations are available under `mut_var.numerics`. These are lower-level,
array-oriented entrypoints intended for direct experimentation and testing rather than the
primary CLI-facing workflow.

Shared fit-state preparation:

::: mut_var.numerics.prepare_fit_state

-----

::: mut_var.numerics.fit_baseline

-----

::: mut_var.numerics.fit_refit_step

-----

::: mut_var.numerics.fit_curve_model

-----

::: mut_var.numerics.evaluate_curve_fit

-----

Joint curves use a matrix of component proportions with one row per MAF threshold.

::: mut_var.numerics.fit_joint_curve_model

-----

::: mut_var.numerics.evaluate_joint_curve_fit

-----

Simulation numerics:

::: mut_var.numerics.simulate_mixture_data

-----

Numerics-level status is reported through `mut_var.types`:

- `mut_var.types.Solution`
- `mut_var.types.RESULTS`

Use `Solution.result` as the canonical success/failure signal.

## Pipeline Types

::: mut_var.pipelines.InferenceArrays

-----

::: mut_var.SimulationArtifacts

## Example

```python
from mut_var import InferenceConfig, run_inference_pipeline

result_df = run_inference_pipeline(
    "data/bmi_exwas.tsv.gz",
    config=InferenceConfig(num_clusters=30),
)
print(result_df.head())
```

Curve fitting returns a method-neutral parameter dataframe:

```python
from mut_var import run_curve_pipeline

fit_df = run_curve_pipeline(
    "data/curve-output.tsv",
    generate_plots=False,
    method="sigmoid",
)
print(fit_df.head())
```
