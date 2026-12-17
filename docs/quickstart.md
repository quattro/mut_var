# Quickstart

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

## Run Inference

```console
mutvar infer data/bmi_exwas.tsv.gz --af-col AF --beta-col BETA --se-col SE
```

The inference input path must point to a tab-separated file containing:

- `effect_allele_frequency` (or `--af-col`)
- `beta` (or `--beta-col`)
- `standard_error` (or `--se-col`)

Override column names when needed:

```console
mutvar infer data/custom.tsv \
  --af-col eaf \
  --beta-col effect \
  --se-col se
```

## Run Curve Fitting

Use the default prefix to read `mutvar.inference.tsv` and write `mutvar.curves.tsv` without plots.

```console
mutvar curve mutvar.inference.tsv --fit-only
```

Fit and write a vector figure to `mutvar.curves.pdf`.

```console
mutvar curve mutvar.inference.tsv
```

## Run Simulation

```console
mutvar simulate -o out/demo
```

This writes:

- `out/demo.truth.tsv`
- `out/demo.observed.tsv`
- `out/demo.meta.tsv`
