# Changelog

## vX.Y.0 - Breaking Hardening Release

### Added

- `mutvar analyze` combines inference, joint model fitting and mutation-scaled
  summaries with optional leave-one-autosome-out influence analysis.
- `--chr-col` and `--chr-from-var-id` enable autosomal filtering at input.

### Breaking Changes

- CLI `curve` now defaults to `varying_spectrum` and saves summaries,
  predictions and a PDF. Pass `--method sigmoid` for the former smoother.
  The single-model Python API keeps its existing default.

- CLI `-o` and `--output` now take a prefix, defaulting to `mutvar` in the
  working directory. Replace `infer -o run.tsv` with `infer -o run` and
  read `run.inference.tsv`. For `curve`, read `run.curves.tsv`. Use `-o -` to
  retain stdout pipelines. CLI plot names now follow the prefix.

- CLI now enforces boundary validation before numerics execution.
- Public pipeline API is canonicalized around package-root exports and numerics pipeline modules.
- Curve pipeline now supports explicit fit-only mode and isolates plotting side effects.

### Removed / Deprecated Behaviors

- Removed the standalone simulation comparison plotting script. CLI figures are unchanged.

- Implicit validation and numerics side effects in CLI internals.
- Legacy internal call patterns that bypass canonical pipeline entrypoints.
- Unscoped objective/model changes without explicit design and sign-off.

### Migration Guide

1. Use package-root exports documented in `docs/api.md`.
2. Run dataframe pipelines via package-root `run_inference_pipeline` and `run_curve_pipeline`; use `mut_var.numerics.run_inference_pipeline` for numerics-level `Solution` contracts.
3. Expect explicit `RESULTS` statuses for failures (`invalid_input`, `empty_subset`, `nonfinite_objective`, etc.).
4. Use the checks in the README for local verification and CI.

### Optional performance comparison

Use `python -m benchmarks.infer_runtime --report benchmarks/results/candidate.json`
to check a saved comparison without rerunning inference. Generate that report
with `--baseline` as described in the README. A standalone timing report
contains no comparison.

### Cross-Reference

See `README.md` migration and contract sections for user-facing guidance.
Human migration review artifact: `docs/reviews/migration-guide-signoff.md`.
Canonical import and API surface: `docs/api.md`.
Migration-guide sign-off decision: approved on 2026-02-19.
