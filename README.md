# mut_var

[![PyPI - Version](https://img.shields.io/pypi/v/mut-var.svg)](https://pypi.org/project/mut-var)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/mut-var.svg)](https://pypi.org/project/mut-var)
[![CI](https://github.com/quattro/mut_var/actions/workflows/ci.yml/badge.svg)](https://github.com/quattro/mut_var/actions/workflows/ci.yml)

-----

## Table of Contents

- [Installation](#installation)
- [License](#license)

## Installation

```console
pip install mut-var
```

## Development and documentation

```bash
uv sync --locked --extra dev --extra docs
uv run --frozen pytest -p no:capture
uv run --frozen zensical build --strict
uv build
```

See [Contributing](docs/site/contributing.md) for lint/type checks, local docs
preview, native wheel builds, and release configuration.

## Estimate mutational variance

```console
mutvar analyze data/bmi_exwas.tsv.gz --af-col AF --beta-col BETA --se-col SE \
  --chr-from-var-id locus --mutation-rate 0.1 --phenotypic-variance 1 -o results/bmi
```

The rates and scales here are illustrative. Supply the haploid mutation rate
for the retained target and, for mutational heritability, the phenotypic
variance on the same scale as the effects. Start with `results/bmi.summary.tsv`
and `results/bmi.curves.pdf`. The default model is `varying_spectrum`.

Reuse the saved inference to compare models without rerunning the mixture fits.

```console
mutvar curve results/bmi.inference.tsv --method varying_spectrum growth_smooth \
  --mutation-rate 0.1 --no-plots -o results/comparison
```

## CLI output

All commands default to the prefix `mutvar` in the working directory. Use
`-o results/bmi` or `--output results/bmi` to choose a different prefix.
Missing parent directories are created. Reusing a prefix replaces matching outputs.

```console
mutvar infer sumstats.tsv
mutvar curve mutvar.inference.tsv --fit-only
```

These commands save inference, fitted parameters, predictions, per-model summaries,
component contributions and metadata. Use `-o -` for the primary TSV on stdout.
Add `--loco` to `analyze` with `--chr-col CHR` or `--chr-from-var-id locus`
to refit after omitting each retained autosome. See the [CLI reference](docs/site/cli.md)
for filtering, file names, warnings and interpretation.

## Validation Contract

`mutvar` validates inputs before running any fitting routine.

- Required columns:
  - `effect_allele_frequency` (or `--af-col`)
  - `beta` (or `--beta-col`)
  - `standard_error` (or `--se-col`)
- Domain rules:
  - `effect_allele_frequency` must be within `[0, 1]`
  - `standard_error` must be strictly greater than `0`
- MAF grid rules:
  - `0 < lowest < highest <= 0.5`
  - `num_breaks >= 2`
  - `--lowest` defaults to the minimum observed MAF in the input data when not explicitly set.
- Failure contract:
  - Invalid CLI arguments or invalid input data return a deterministic non-zero exit code.
  - Errors are emitted as actionable stderr messages.

## Inference Pipeline

Canonical infer pipeline:

- CLI: `mutvar infer <sumstats.tsv> [options]`
- API (pipeline): `mut_var.run_inference_pipeline(path, ...)` -> long-format `polars.DataFrame`

Canonical simulation pipeline:

- CLI: `mutvar simulate -o out/demo [options]`
- API (pipeline): `mut_var.run_simulation_pipeline(config=...)` -> `SimulationArtifacts`
- Output artifacts:
  - `out/demo.truth.tsv`
  - `out/demo.observed.tsv`
  - `out/demo.meta.tsv`
- Inference handoff:
  - `mutvar infer out/demo.observed.tsv -o out/demo`

Canonical curve pipeline:

- CLI: `mutvar curve <mutvar-output.tsv> [--method METHOD] [--fix-singletons] [--fit-only]`
- API: `mut_var.run_curve_pipeline(input_path, generate_plots=..., method=...)` -> method-neutral parameter `polars.DataFrame`

Python inference example:

```python
from mut_var import InferenceConfig, run_inference_pipeline

result_df = run_inference_pipeline(
    "data/bmi_exwas.tsv.gz",
    config=InferenceConfig(num_clusters=30),
)
```

## Simulation Workflow

`mutvar simulate` generates three aligned artifacts for downstream testing and reproducible demos:

- `*.truth.tsv`: latent component assignments and true effects
- `*.observed.tsv`: summary-stat style inputs accepted by `mutvar infer`
- `*.meta.tsv`: run metadata plus AF-decile diagnostics

Example CLI run:

```console
mutvar simulate \
  -o out/demo \
  --n-rows 10000 \
  --seed 0 \
  --weights 0.95,0.05 \
  --log-var-scales -8.0,-5.5
```

Produced files:

- `out/demo.truth.tsv`
- `out/demo.observed.tsv`
- `out/demo.meta.tsv`

Artifact column contracts:

- `truth`: `row_id`, `component`, `beta_true`, `sigma2`, `effect_allele_frequency`
- `observed`: `row_id`, `effect_allele_frequency`, `beta`, `standard_error`
- `meta`: `seed`, `n_rows`, `num_components`, `variance_link`, `theta`, `af_decile`, `empirical_var_beta_true`, `empirical_mean_sigma2`

Inference handoff:

```console
mutvar infer out/demo.observed.tsv -o out/demo
```

### Simulation Comparison Plots (Inferred vs Simulated Proportions)

You can compare inferred mixture proportions against simulated component proportions by combining:

- `out/demo.truth.tsv` (from `mutvar simulate`)
- `out/demo.inference.tsv` (from `mutvar infer out/demo.observed.tsv ...`)

Recommended outputs for this analysis workflow:

- `component_proportions.tsv` — per-threshold comparison table (`maf`, `component`, simulated/inferred proportions)
- `component_proportions_vs_maf.png` — semilog MAF plot with simulated vs inferred proportion overlays for each component
- `component_proportions_scatter.png` — inferred vs simulated proportion scatter plot per component (use `[0, 1]` axes for calibration-style reading)

Comparison notes:

- Inferred component labels are not guaranteed to match simulated component IDs.
- For component-wise comparisons, match inferred components to simulated components using a stable rule (for example nearest `log(var0)` / variance scale) before summing weights.
- Renormalize inferred weights over the matched non-null component mass when the null component (`pi0` at `var0 == 0`) is excluded from the comparison.

This is an analysis/plotting workflow over existing `simulate` and `infer` outputs; it does not change numerics contracts.

Reusable script:

```console
mkdir -p /tmp/mplcfg && MPLCONFIGDIR=/tmp/mplcfg python scripts/plot_component_proportions.py \
  --truth out/demo.truth.tsv \
  --infer out/demo.inference.tsv \
  --output-dir out/sim_compare_plots \
  --output-prefix component_proportions \
  --axis-min 0 \
  --axis-max 1 \
  --maf-min 1e-3
```

Script outputs:

- `out/sim_compare_plots/component_proportions.tsv`
- `out/sim_compare_plots/component_proportions_summary.tsv`
- `out/sim_compare_plots/component_proportions_vs_maf.png`
- `out/sim_compare_plots/component_proportions_scatter.png`

To plot all inferred non-null components directly (without collapsing to simulated component IDs), use:

```console
mkdir -p /tmp/mplcfg && MPLCONFIGDIR=/tmp/mplcfg python scripts/plot_component_proportions.py \
  --component-mode inferred \
  --infer out/demo.inference.tsv \
  --output-dir out/sim_compare_plots \
  --output-prefix inferred_components \
  --axis-min 0 \
  --axis-max 1 \
  --maf-min 1e-3
```

This produces:

- `out/sim_compare_plots/inferred_components.tsv`
- `out/sim_compare_plots/inferred_components_summary.tsv`
- `out/sim_compare_plots/inferred_components_vs_maf.png`

Python API example:

```python
from mut_var import run_simulation_pipeline, SimulationConfig

artifacts = run_simulation_pipeline(
    config=SimulationConfig(
        n_rows=1000,
        seed=0,
        weights=(0.95, 0.05),
        log_var_scales=(-8.0, -5.5),
    )
)

observed_df = artifacts.observed
```

## Architecture Contract

Canonical numerics entrypoints live under `mut_var.numerics`:

- `mut_var.numerics.prepare_fit_state`
- `mut_var.numerics.fit_baseline`
- `mut_var.numerics.fit_refit_step`
- `mut_var.numerics.fit_curve_model`
- `mut_var.numerics.evaluate_curve_fit`
- `mut_var.numerics.fit_joint_curve_model`
- `mut_var.numerics.evaluate_joint_curve_fit`
- `mut_var.numerics.simulate_mixture_data`

Pipeline APIs return dataframe outputs (or artifact containers for analysis and simulation) for downstream consumption and file IO.
Core numerics APIs return `mut_var.types.Solution` with explicit `result` status and diagnostics in `stats`/`state`.

`mut_var.cli` is the imperative shell (argument parsing, boundary validation, IO orchestration); it
is not the numerics implementation module.

## Numerics Failure Status Catalog

`mut_var.types.RESULTS` explicitly encodes pipeline outcomes:

- `successful`
- `invalid_input`
- `empty_subset`
- `nonfinite_objective`
- `max_steps_reached`

`mut_var.types.Solution` carries:

- `value`: result payload (if available)
- `result`: status code from `RESULTS`
- `stats`: diagnostics
- `state`: optional solver state

Baseline and refit numerics validate likelihoods, component arrays, and priors
before calling the native solver. Incompatible arrays return `invalid_input`.
The component count for a refit is the number retained after filtering.

A finite fit at the iteration limit remains usable. The inference pipeline logs
a warning for each affected baseline or refit with its iteration count, final
optimality gap, and MAF for refits. Direct numerical callers can read
`epoch_count` and `optimality_gap` from `Solution.stats`. Check `Solution.result`
before interpreting a fit.

### Failure Handling Examples

```python
from mut_var import run_inference_pipeline

result_df = run_inference_pipeline("data/bmi_exwas.tsv.gz")
print(result_df.head())
```

## Curve Pipeline Contract

Curve fitting is split into:

- Pure numerics: `mut_var.numerics.fit_curve_model` + `mut_var.numerics.evaluate_curve_fit`
- Optional plotting adapter: `mut_var.plotting.curve_plots`
- Orchestration pipeline: `mut_var.run_curve_pipeline`
- Independent methods: `sigmoid` (single-method Python default), `isotonic`, `mono_spline`, `invlog_linear`, `invlog_logit`, or `invlog_sigmoid`

Behavior guarantees:

- Fit-only mode (`generate_plots=False` / `mutvar curve --fit-only`) does not import plotting
  adapters and produces no PNG side effects.
- The single-method Python pipeline adds optional PNGs. Fitted outputs
  remain unchanged.
- Curve output is method-neutral and records `var0`, `method`, `param_name`, and `param_value`.

The inverse-log methods fit each component independently using the same supplied MAF points
and equal weight per observation (including repeated thresholds):

- `invlog_linear`: $f(t)=a+b/\log(1/t)$, fitted by linear least squares without clipping predictions.
- `invlog_logit`: $f(t)=\operatorname{expit}(a+b/\log(1/t))$, fitted by nonlinear least squares
  on the probability scale. Exact zero/one observations are used directly. Only the initial
  mean is clipped to $[10^{-9},1-10^{-9}]$ to initialize a finite logit.

Both report `a` and `b` parameter rows and accept finite MAF values in $[0,1)$, with at least
two distinct MAF points required for fitting. Evaluation at zero returns exactly `a` or
`expit(a)`, respectively; no epsilon substitutes for zero. Component limits are not
renormalized and need not sum to one. The initial mixture fits are unchanged.

```bash
mutvar curve results.tsv --method invlog_logit --fit-only
```

Python callers select either method with `fit_curve_model(..., method="invlog_linear")`
or `run_curve_pipeline(..., method="invlog_logit", generate_plots=False)`.

`invlog_sigmoid` adds a four-parameter alternative:
$f(t)=L+(U-L)\operatorname{expit}(a+b/\log(1/t))$ with $0\le L\le U\le1$.
It combines a logistic transition with an inverse-log approach to zero frequency,
and reports `lower`, `upper`, `a`, and `b`. Its exact zero-frequency value is
$L+(U-L)\operatorname{expit}(a)$, **not** $L$. At least four distinct MAF points
are required. Fitting uses probability-scale least squares with four deterministic
starts and a common residual scaling factor to handle very small component weights.
Exact zero/one observations are accepted; constant observations return a flat fit
with `lower == upper` and `a == b == 0`. Flat or incompletely observed transitions
may not identify all four parameters, even when predictions fit well.

```bash
mutvar curve results.tsv --method invlog_sigmoid --fit-only
```

### Joint drift-barrier curves

Fit all variance components together with one multinomial cross-entropy term per MAF
threshold. For threshold $t$, mutation share $p_k$ and scaled selection $S_k$, each
prediction is $p_k w(S_k t) / \sum_j p_j w(S_j t)$. At zero the prediction is $p_k$.

| Method | Population model | Weight for $x=S_k t$ |
| --- | --- | --- |
| `constant_size_cutoff` | Constant size | $\max(-\log x,0)$ |
| `constant_size_smooth` | Constant size | $\log(1+1/x)$ |
| `growth_cutoff` | Exponential growth | $\max(1-x,0)$ |
| `growth_smooth` | Exponential growth | $\exp(-x)$ |
| `varying_spectrum` | Growth at rare frequencies, approaching constant size at common frequencies | $[1-(1-e^{-x})^{\alpha}]/\alpha$, with $\alpha=t_c/(t_c+t)$ |

```bash
mutvar curve results.tsv --method varying_spectrum --fix-singletons --fit-only
```

Supply one row per MAF and variance pair. Each threshold needs proportions summing to
one within $10^{-8}$, with at least two thresholds, two components and at least one
positive observation per component. Hard cutoffs give exact zeros. Evaluation fails
if every component with positive mutation share is beyond its cutoff.

Output includes `mutation_proportion` and `selection` for each variance. For
`growth_smooth`, the minimum selection is set to zero because only differences
are identifiable. For `varying_spectrum`, one additional row with empty `var0`
reports the shared `transition_maf` ($t_c$).

The optimizer uses three deterministic starts. With multiple free shares, it
repeats the best start using a different reference component for the logits.
The lowest cross-entropy candidate determines the reported estimates.
It searches selection from $10^{-10}$
to $10^4 / t_{\min}$ for the smallest positive threshold, restricting hard barriers
to preserve every positive observation. The transition range is $[10^{-12},1]$.

The fitter compares mutation shares across candidate fits within $10^{-8}$ of
the best mean cross-entropy per threshold. It warns if a share spans at least
0.001 in absolute probability, or changes at least twofold with an absolute
spread of at least $10^{-6}$. These are diagnostic thresholds. Agreement across
starts cannot establish identifiability. In `Solution.stats`, inspect
`near_optimal_count`, `mutation_proportion_min`, `mutation_proportion_max` and
`unstable_components` (zero-based component indices). A single candidate gives
no information about between-fit variability.

Check warnings about fitted bounds or sparse observations before interpreting
extrapolations. Similar fits can give very different mutation shares.
`--fix-singletons` (Python `fix_singletons=True`) fixes each share with only one
positive observation to that value and still fits its selection. This is an
explicit modeling assumption. Compare with the default free fit.

```python
from mut_var.numerics import fit_joint_curve_model, evaluate_joint_curve_fit

# Each row of proportions corresponds to one threshold, each column to one component.
solution = fit_joint_curve_model(maf, proportions, method="growth_smooth")
if solution.ok:
    predictions = evaluate_joint_curve_fit(solution.value, [0.0, 0.001])
```

## Optional inference benchmark

Run from an editable checkout. Save the first report on the reference revision.
Repeat on the candidate revision using the same machine, thread settings and
environment.

```console
uv run --frozen python -m benchmarks.infer_runtime --config benchmarks/config/runtime_baseline.json --output benchmarks/results/reference.json
uv run --frozen python -m benchmarks.infer_runtime --config benchmarks/config/runtime_baseline.json --baseline benchmarks/results/reference.json --output benchmarks/results/candidate.json
```

The default workload contains 50,000 seeded synthetic variants. The timer includes
TSV reading, validation, baseline fitting, eight MAF refits and result table
construction. Data generation and report writing are excluded. The report
separates the first run from five steady-state measurements and their mean.

A standalone run records timings only. With `--baseline`, the input checksum,
MAF grid and solver settings must match. The comparison uses the percentage
reduction in mean elapsed time. A result below the configured target (20% by
default) writes a report and exits with code 1. Only comparison reports can be
evaluated with `scripts/check_release_gate.py --report`. The benchmark remains
optional for CI and releases.

## CI Gates

Required checks (local and CI must match):

- `uv run --frozen ruff check src tests scripts setup.py`
- `uv run --frozen ruff format --check src tests scripts setup.py`
- `uv run --frozen ty check src tests scripts`
- `uv run --frozen pytest -p no:capture`

Release-readiness quick check:

- `uv run --frozen ruff check src tests scripts setup.py`
- `uv run --frozen ruff format --check src tests scripts setup.py`
- `uv run --frozen ty check src tests scripts`
- `uv run --frozen pytest -p no:capture`

## License

`mut-var` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
