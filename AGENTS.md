# Working on mut_var

Keep changes to statistical models separate from routine refactors. For a
numerical change, explain which estimates may move and how you checked them.

## Development and verification

- Set up the editable package with `uv sync --locked --extra dev --extra docs`.
  Rebuild the extension after editing `src/mut_var/numerics/_core.pyx` so tests
  exercise the new kernels. Use `uv build` to verify distribution builds.
- Run `uv lock` when changing project dependencies.
- Always pass `-p no:capture` to pytest, including for individual tests.
- Add regression tests for changed behavior. Use small deterministic inputs
  that work without local research data. Keep `data/` and `results/` out of commits.

Run the applicable checks from the repository root. CI lives in `.github/workflows/ci.yml`.

```sh
uv run --frozen ruff check src tests benchmarks setup.py
uv run --frozen ruff format --check src tests benchmarks setup.py
uv run --frozen ty check src tests benchmarks
uv run --frozen pytest -p no:capture
uv run --frozen zensical build --strict --clean
```

## Boundaries

- Keep public Python workflows importable from `mut_var`. Put orchestration
  in `src/mut_var/pipelines/` and input validation in `src/mut_var/io.py`.
  Validate before fitting. Return Polars tables or named artifact containers.
- Keep `numerics/` array-based. Leave file access, workflow logging, plotting
  and dataframe conversion to callers. Check `Solution.result` before using
  a fit. Translate failures to built-in exceptions at the pipeline boundary.
- Keep CLI parsing and artifact writes in `cli.py`. Log progress to stderr.
  Reject output paths that alias the input, including hard links and symlinks.
  Replace each output table atomically after successful serialization.
- Plot from fitted results. Disabling plots must skip Matplotlib imports and
  leave all fitted values unchanged.
- Use `NamedTuple` for data-only contracts and frozen dataclasses for types
  with behavior.

## Scientific invariants

- When chromosome information is supplied, retain human autosomes 1–22 at
  ingress and warn about dropped rows. Derive the default MAF floor from
  the smallest positive MAF in the retained sample.
- Build relative likelihoods in log space and reuse the matrix across the
  baseline and full-batch mix-SQP refits. Keep the spike at index zero.
  Apply the same component mask to likelihood columns, weights and prior.
  Signal means and variances omit the spike.
- Each MAF refit uses the previous fit for its enrichment constraints.
  Preserve zero signal weights. Spike constraints are opt-in.
- Check feasibility even at the iteration limit. A finite, feasible
  `max_steps_reached` fit can be retained with a warning. Claim convergence
  only when the optimality gap also meets tolerance.
- Joint population-genetic curves must sum to one at each threshold and
  return mutation proportions exactly at zero. Evaluate independent empirical
  curves without cross-component normalization.
- Use the haploid mutation rate in $V_M = 2U \sum_k p_k \sigma_k^2$, with
  zero-frequency shares. Report $V_M/V_P$ only when both scales are supplied.
- LOCO measures influence. Keep the full fit's retained variance grid fixed
  and refit baseline weights, MAF-specific weights and curves per deletion.
  Preserve failed rows with missing estimates and an explicit reason.
- Keep simulations reproducible for a fixed configuration and seed.

## Documentation

- Update tests, docstrings and user-facing docs alongside changes to defaults,
  output schemas, failure handling or side effects. Edit `docs/` for the
  documentation website. The root `site/` directory is generated.
- Use raw docstrings on public CLI, pipeline and numerics entrypoints. Use
  `**Arguments:**`, `**Returns:**` and `**Raises:**` or `**Failure Modes:**`,
  with a blank line after each heading and between sections.
- Explain nonobvious numerical choices and constraints in inline comments.
