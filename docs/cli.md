# CLI

## Commands

- `mutvar analyze <sumstats.tsv> --mutation-rate RATE [--target-size SITES] [options]`
- `mutvar infer <sumstats.tsv> [options]`
- `mutvar curve <mutvar-output.tsv> [options]`
- `mutvar simulate [options]`

## Output naming

All commands use `-o PREFIX` or `--output PREFIX`, defaulting to `mutvar` in
the working directory. Supply a prefix such as `results/bmi`. The CLI creates
missing parent directories and appends the suffix even if the prefix already
ends in `.tsv`. Reusing a prefix replaces existing files with matching names.

| Command | Default files |
| --- | --- |
| `infer` | `mutvar.inference.tsv`, `mutvar.metadata.json` |
| `curve` | `mutvar.curves.tsv`, `mutvar.summary.tsv`, `mutvar.components.tsv`, `mutvar.predictions.tsv`, `mutvar.metadata.json`, `mutvar.curves.pdf` |
| `analyze` | All inference and joint curve files, plus `mutvar.loco.tsv`, `mutvar.loco.predictions.tsv` and `mutvar.loco.pdf` with either LOCO option |
| `simulate` | `mutvar.truth.tsv`, `mutvar.observed.tsv`, `mutvar.meta.tsv` |

For `infer` and joint `curve`, `-o -` streams just the primary TSV.
An explicit empirical smoother writes only parameters and optional
`<prefix>.<method>.var_<index>.png` files. Use `--no-plots` to suppress figures.

## Analyze and interpret results

`analyze` combines the inference options below with one or more population models.
Put the input first, then list methods after one flag, for example
`--method varying_spectrum growth_smooth`. Both `analyze` and `curve` default
to `varying_spectrum`. Each requested model contributes one selected fit.

- `.curves.tsv` stores selected parameters. `.predictions.tsv` includes observed
  proportions at measured thresholds, fitted values on a dense grid and the
  exact zero-frequency limit. The log-frequency plot extends down to
  $10^{-8}$ or the lowest positive observation if smaller. Dashed extensions
  below the dotted boundary show extrapolation. The moment uses the limit at zero.
- `.summary.tsv` reports the per-mutation mean squared effect
  $E=\sum_k p_k\sigma_k^2$ using the zero-frequency proportions, and
  $V_M=2UE$. Supply `--mutation-rate` as described below (required by `analyze`). Add
  `--phenotypic-variance` for $h_M^2=V_M/V_P$. Missing scales leave the
  corresponding estimates blank. `.components.tsv` breaks down contributions.
- Inspect `inference_converged`, curve `converged`, `at_bound` and
  `unstable_extrapolation` before interpreting estimates. `.metadata.json`
  records settings and fit diagnostics. Standalone `curve` imports inference
  diagnostics from a matching, checksum-verified metadata file when available.
  Otherwise inference convergence is unknown.

### Mutation-rate units

Both `analyze` and joint `curve` accept either of these equivalent inputs.

| CLI options | Haploid mutation rate per generation |
| --- | --- |
| `--mutation-rate 1.2e-8 --target-size 30000000` | $U = \mu L = 0.36$ |
| `--mutation-rate 0.36` | $U = 0.36$ directly |

Use a finite positive rate. With `--target-size`, supply a positive integer
count of sites covered by the analysis, including invariant sites. Choose a
target consistent with the variant classes being modeled. The CLI does
not infer its size from the number of observed variants. Without a target
size, passing a per-site rate gives a per-site estimate.

The summary and top-level metadata field `mutation_rate` always report $U$.
When a target size is supplied, the summary also reports `per_site_mutation_rate`
and `target_size`. The metadata `options` object preserves the CLI inputs.
The same $U$ applies to every LOCO deletion. Scaling changes $V_M$, $h_M^2$
and their SEs proportionally, leaving fitted curves and relative changes
unchanged.

### Chromosomes and influence

For `infer` or `analyze`, specify either `--chr-col CHR` or
`--chr-from-var-id locus` (the chromosome precedes the first colon).
Either flag restricts input to 1–22 or chr1–chr22, case insensitive, before
validation of effect values and selection of the MAF grid. Dropped rows
generate a warning. Without either flag there is no chromosome filter.

`analyze --loco` requires one chromosome option and at least two retained
autosomes. The full-data baseline selects the variance components once.
Each deletion reuses their likelihood columns for the remaining variants,
refits the baseline and threshold-specific mixture weights, and fits each
requested curve again. A component with zero weight at all thresholds
contributes zero to the deletion estimate. The automatic MAF minimum
still follows the retained sample. The supplied rate and phenotypic
variance stay fixed.

The influence estimates are conditional on the full-data variance grid
and component selection. In `.loco.tsv`,
`delta` is deletion $V_M$ minus full-data $V_M$. `relative_delta` divides
this difference by full-data $V_M$ when nonzero. These measure influence.
### Quadratic LOCO and uncertainty

Use `--loco-approx` instead of `--loco` for an experimental approximation.
The chromosome requirements are the same. The full-data MAF grid stays
fixed even if a deletion removes the lowest frequency. At the baseline
and each threshold, the solver sums retained chromosome information
matrices, keeps the spike prior and takes one constrained quadratic step
from the full fit. Each deletion uses its own previous weights for the
next threshold's enrichment constraints. Each curve is then fitted anew.

Successful approximate rows have `status=approximate` and blank
`converged` because the original deletion likelihood was never optimized to
convergence. The metadata reports maximum constraint violations and
quadratic stationarity residuals across thresholds. Small residuals only
measure the quality of the quadratic solve. Use exact LOCO to check
influential deletions, especially when a rare component dominates the moment.

Both options save deletion predictions on the full grid in
`.loco.predictions.tsv`. The file includes chromosome, method, variance,
threshold, observed proportion when available, prediction and extrapolation
flag. The full fit remains the point estimate. SEs use the
[unequal-group jackknife](https://reich.hms.harvard.edu/sites/reich.hms.harvard.edu/files/inline-files/wjack.pdf)
with global weights proportional to the number of excluded variants.
For $C$ chromosomes let $h_c=N/n_c$ and
$p_c=h_c\hat\theta-(h_c-1)\hat\theta_{-c}$. The variance estimate is

$$
\frac1C\sum_c\frac{(p_c-\sum_j p_j/h_j)^2}{h_c-1}.
$$

- `.summary.tsv` adds `mutational_variance_se` and, when $V_P$ is supplied,
  `mutational_heritability_se` equal to the first SE divided by $V_P$.
- `.components.tsv` adds `mutation_proportion_se` at frequency zero.
- `.predictions.tsv` adds `observed_se`, `predicted_se`, `lower_95` and
  `upper_95`. Bars show one SE. Shading shows pointwise normal intervals
  (±1.96 SE clipped to [0, 1]) conditional on the model and selected grid.
  Observed SEs are blank where thresholds differ across deletions.

A missing deletion estimate withholds all SEs for that method
(`jackknife_status=incomplete`). Finite flagged fits remain in the calculation
with `jackknife_status=provisional`. A complete set of unflagged estimates
is marked `complete`. This status does not assess approximation error or
model misspecification.

!!! warning
    Failed deletions retain a row with a reason and blank estimates.
    Iteration-limited fits keep finite estimates with a warning. Review the
    status and diagnostic columns even when the command exits successfully.
    If every deletion fails, the CLI writes the results and exits with code 1.

## `infer` Options

Input and output:

- `sumstats` input path

File output is written atomically after successful processing. The output must
not refer to the input file, including through a symlink or hardlink. These
rules also apply to `curve` output.

Column overrides:

- `--af-col` (default: `effect_allele_frequency`)
- `--beta-col` (default: `beta`)
- `--se-col` (default: `standard_error`)

Model and optimizer controls:

- `-k, --num-clusters`
- `-m, --max-iter`
- `-f, --filter`
- `--atol` and `--rtol` (each defaults to `1e-6`; finite, nonnegative solver tolerances)
- `--constrain-spike` (opt into spike constraints during refitting)

Cluster counts must be integers at least 2, iteration limits positive integers,
and the filtering threshold finite and within `[0, 1]`.

MAF grid controls:

- `--lowest` (defaults to the minimum positive observed MAF)
- `--highest`
- `--num-breaks`

Logging:

- `-v, --verbose` enables debug logging.

If the baseline or a refit reaches its iteration limit, inference keeps the
finite estimates and logs a warning with the iteration count, optimality gap,
and MAF for refits. Check stderr before using the TSV downstream.

## `curve` Options

- `data` input TSV from `mutvar infer`
- Independent `--method` choices include `sigmoid`, `isotonic`, `mono_spline`, `invlog_linear`,
  `invlog_logit`, or `invlog_sigmoid`
- Joint `--method` choices are `constant_size_cutoff`, `constant_size_smooth`,
  `growth_cutoff`, `growth_smooth`, and `varying_spectrum`.
- `--no-plots` (alias `--fit-only`) skips figure generation
- `--fix-singletons` fixes a component's mutation share to its sole positive
  observation in joint fits. By default all shares are estimated.

Joint curves require a complete grid of MAF thresholds and variances with
proportions summing to one at every threshold. Cutoff models drop components
at the drift barrier. Smooth models allow a tail above the barrier.

```bash
mutvar curve results.tsv --method growth_smooth --fit-only
```

Joint output includes `mutation_proportion` at zero MAF and scaled `selection`
for each variance. For `growth_smooth`, selection is relative to the minimum.
The `varying_spectrum` fit reports a shared `transition_maf` with blank `var0`.

!!! warning
    Sparse observations or fitted parameters at search bounds can make the
    extrapolation unreliable even when observed proportions fit well.
    Joint fits also warn when nearly equal mean cross-entropies (within
    `1e-8`) give substantially different mutation shares. The reported range
    shows sensitivity to the optimizer starts and choice of reference component.
    It is not a confidence interval.

## `simulate` Options

Output:

- `--output-prefix` remains an alias for `--output`
- `--output-dir` output directory

Core:

- `--n-rows`
- `--seed` (nonnegative integer)

Mixture:

- `--weights`
- `--log-var-scales`

Link and sampling:

- `--variance-link`
- `--theta`
- `--link-eps`
- `--link-shift`
- `--af-model`
- `--af-clip-min`
- `--af-uniform-low`
- `--af-uniform-high`
- `--af-beta-a`
- `--af-beta-b`
- `--se-model`
- `--se-constant`
- `--sample-size`
- `--se-scale`

## Exit Codes

- `0`: success
- `2`: usage/input errors (`ValueError`, `FileNotFoundError`)
- `1`: runtime failures (`RuntimeError`)
