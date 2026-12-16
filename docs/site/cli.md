# CLI

## Commands

- `mutvar infer <sumstats.tsv> [options]`
- `mutvar curve <mutvar-output.tsv> [options]`
- `mutvar simulate --output-prefix <prefix> [options]`

## `infer` Options

Input and output:

- `sumstats` input path
- `-o, --output` output TSV path (defaults to stdout)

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
- `-o, --output` output TSV path (defaults to stdout)
- Independent `--method` choices include `sigmoid` (default), `isotonic`, `mono_spline`, `invlog_linear`,
  `invlog_logit`, or `invlog_sigmoid`
- Joint `--method` choices are `constant_size_cutoff`, `constant_size_smooth`,
  `growth_cutoff`, `growth_smooth`, and `varying_spectrum`.
- `--fit-only` skips PNG generation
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

- `--output-prefix` required filename prefix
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
