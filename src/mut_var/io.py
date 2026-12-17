"""Load and validate summary statistics and convert between tables and numerical arrays."""

from __future__ import annotations

import logging

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mut_var.pipelines.artifacts import InferenceArrays


def read_sumstats(path: str, *, columns: list[str] | None = None) -> pl.DataFrame:
    r"""Read tab-delimited summary statistics from disk.

    **Arguments:**

    - `path`: Input TSV path.
    - `columns`: Optionally project raw text fields for filtering before numeric conversion.

    **Returns:**

    - Loaded dataframe.

    **Raises:**

    - `FileNotFoundError`: Path does not exist.
    - `ValueError`: File cannot be parsed as expected TSV input.
    """
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"input file does not exist: {path}")

    try:
        return pl.read_csv(path, separator="\t", columns=columns, infer_schema=columns is None)
    except pl.exceptions.ColumnNotFoundError as exc:
        raise ValueError(f"Missing required column(s): {exc}") from exc
    except Exception as exc:
        raise ValueError(f"could not read summary statistics file '{path}': expected a tab-delimited file.") from exc


def load_inference_arrays(
    path: str,
    af_col: str,
    beta_col: str,
    se_col: str,
) -> InferenceArrays:
    r"""Load, validate, and convert summary statistics into inference arrays.

    **Arguments:**

    - `path`: Input TSV path.
    - `af_col`: AF column name.
    - `beta_col`: Effect-size column name.
    - `se_col`: Standard-error column name.

    **Returns:**

    - `InferenceArrays` ready for numerics/pipeline use.

    **Raises:**

    - `FileNotFoundError`: Path does not exist.
    - `ValueError`: File contents or schema/domain validation fails.
    """
    return _load_observations(path, af_col, beta_col, se_col, None, None, logging.getLogger(__name__))[0]


def _load_observations(
    path: str,
    af_col: str,
    beta_col: str,
    se_col: str,
    chr_col: str | None,
    chr_from_var_id: str | None,
    log: logging.Logger,
) -> tuple[InferenceArrays, np.ndarray | None, int]:
    """Return aligned inference arrays, optional autosome labels and the unfiltered row count."""
    if chr_col is not None and chr_from_var_id is not None:
        raise ValueError("choose either --chr-col or --chr-from-var-id")
    if "" in (chr_col, chr_from_var_id):
        raise ValueError("chromosome column name cannot be empty")
    # Delay numeric parsing until after filtering. Non-autosomal rows can
    # contain missing-value codes that are invalid in the retained sample.
    column = chr_col or chr_from_var_id
    df = read_sumstats(path, columns=[af_col, beta_col, se_col, column]) if column else read_sumstats(path)
    total = df.height
    chromosomes = None
    if column:
        raw = df[column].cast(pl.String).str.strip_chars()
        if chr_from_var_id:
            raw = raw.str.extract(r"^([^:]+):.+$", 1)
        labels = raw.str.replace(r"(?i)^chr", "")
        keep = labels.is_in([str(i) for i in range(1, 23)]).fill_null(False)
        dropped = total - int(keep.sum())
        if dropped:
            counts = raw.filter(~keep).fill_null("<missing or malformed>").value_counts(sort=True).head(8)
            details = ", ".join(f"{key}={count}" for key, count in counts.iter_rows())
            log.warning(
                "Dropped %d non-autosomal or malformed rows (%s). Retained %d autosomal rows.",
                dropped,
                details,
                total - dropped,
            )
        if dropped == total:
            raise ValueError("no autosomal observations remain (expected 1-22 or chr1-chr22)")
        chromosomes = labels.filter(keep).cast(pl.Int8).to_numpy()
        df = df.filter(keep)
    validate_required_columns(df, af_col, beta_col, se_col)
    # Each cast and finiteness check scans a full column. Reuse the converted
    # series for both domain validation and the final array conversion.
    selected = pl.DataFrame([_as_numeric_column(df, name) for name in (af_col, beta_col, se_col)])
    _check_domain(selected[af_col], selected[se_col])
    return to_inference_arrays(selected, af_col, beta_col, se_col), chromosomes, total


def validate_required_columns(
    df: pl.DataFrame,
    af_col: str,
    beta_col: str,
    se_col: str,
) -> None:
    r"""Validate presence of required AF, beta, and standard-error columns."""
    required = [af_col, beta_col, se_col]
    missing = [name for name in required if name not in df.columns]
    if missing:
        cols = ", ".join(missing)
        raise ValueError(
            f"Missing required column(s): {cols}. "
            f"Expected columns include AF='{af_col}', beta='{beta_col}', SE='{se_col}'."
        )


def _as_numeric_column(df: pl.DataFrame, col_name: str) -> pl.Series:
    """Reject empty, missing and nonfinite values before passing a float column to NumPy."""
    series = df.get_column(col_name)
    if series.len() == 0:
        raise ValueError(f"column '{col_name}' is empty.")

    if series.null_count() > 0:
        raise ValueError(f"column '{col_name}' contains null values.")

    try:
        numeric = series.cast(pl.Float64, strict=True)
    except (pl.exceptions.PolarsError, TypeError, ValueError) as exc:
        raise ValueError(f"column '{col_name}' must contain numeric values only.") from exc

    if not bool(numeric.is_finite().all()):
        raise ValueError(f"column '{col_name}' contains non-finite numeric values.")
    return numeric


def validate_numeric_columns(
    df: pl.DataFrame,
    af_col: str,
    beta_col: str,
    se_col: str,
) -> None:
    r"""Validate that AF/beta/SE columns are numeric, non-null, and finite."""
    for name in (af_col, beta_col, se_col):
        _as_numeric_column(df, name)


def validate_sumstats_domain(df: pl.DataFrame, af_col: str, se_col: str) -> None:
    r"""Validate domain constraints (`AF in [0, 1]`, `SE > 0`)."""
    _check_domain(_as_numeric_column(df, af_col), _as_numeric_column(df, se_col))


def _check_domain(af: pl.Series, se: pl.Series) -> None:
    """Check the ranges of already validated, finite frequency and error columns."""
    af_oor = int(((af < 0.0) | (af > 1.0)).sum())
    if af_oor > 0:
        raise ValueError(f"Column '{af.name}' must be within [0, 1]. Found {af_oor} out-of-range row(s).")

    se_nonpositive = int((se <= 0.0).sum())
    if se_nonpositive > 0:
        raise ValueError(f"Column '{se.name}' must be strictly positive. Found {se_nonpositive} non-positive row(s).")


def validate_maf_grid(lowest: Any, highest: Any, num_breaks: Any) -> None:
    r"""Validate MAF grid configuration at ingress boundaries."""
    try:
        lowest_val = float(lowest)
        highest_val = float(highest)
    except (TypeError, ValueError) as exc:
        raise ValueError("maf grid bounds must be numeric: expected 0 < lowest < highest <= 0.5.") from exc

    if not isinstance(num_breaks, int):
        raise ValueError("num_breaks must be an integer with value >= 2.")

    if not np.isfinite(lowest_val) or not np.isfinite(highest_val):
        raise ValueError("maf grid bounds must be finite.")

    if lowest_val <= 0.0 or highest_val <= 0.0:
        raise ValueError("lowest and highest must both be > 0.")
    if highest_val > 0.5:
        raise ValueError("highest must be <= 0.5.")
    if lowest_val >= highest_val:
        raise ValueError("lowest must be strictly less than highest.")
    if num_breaks < 2:
        raise ValueError("num_breaks must be >= 2.")


def to_inference_arrays(
    df: pl.DataFrame,
    af_col: str,
    beta_col: str,
    se_col: str,
) -> InferenceArrays:
    r"""Convert validated summary statistics into array payloads for inference."""
    af = np.asarray(df[af_col].to_numpy(), dtype=float)
    beta_hat = np.asarray(df[beta_col].to_numpy(), dtype=float)
    std_err = np.asarray(df[se_col].to_numpy(), dtype=float)
    return InferenceArrays(af=af, beta_hat=beta_hat, s2=std_err**2)


def build_maf_masks(af: np.ndarray, maf_grid: np.ndarray) -> np.ndarray:
    r"""Build per-threshold boolean masks over observations."""
    af_arr = np.asarray(af)
    maf_arr = np.asarray(maf_grid)
    return np.logical_and(
        af_arr[np.newaxis, :] >= maf_arr[:, np.newaxis],
        af_arr[np.newaxis, :] <= (1.0 - maf_arr[:, np.newaxis]),
    )


def payload_to_long_dataframe(payload: Mapping[str, object]) -> pl.DataFrame:
    r"""Normalize numerics payload mappings into the long-format output dataframe."""
    columns = {}
    for name, values in payload.items():
        if isinstance(values, (list, tuple)):
            columns[name] = values
        else:
            columns[name] = np.asarray(values).tolist()
    df = pl.DataFrame(columns)
    return df.select(["mu0", "var0", "maf", "name", "value"])


__all__ = [
    "build_maf_masks",
    "load_inference_arrays",
    "payload_to_long_dataframe",
    "read_sumstats",
    "to_inference_arrays",
    "validate_maf_grid",
    "validate_numeric_columns",
    "validate_required_columns",
    "validate_sumstats_domain",
]
