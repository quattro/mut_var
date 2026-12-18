"""Render figures from fitted values without rerunning inference or curve optimization."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import polars as pl

from matplotlib.figure import Figure


def render_curve_plot(
    maf,
    value,
    maf_space,
    fitted_values,
    title: str,
    output_path: str | Path,
) -> Path:
    r"""Save one component curve and close its figure even when writing fails.

    **Arguments:**

    - `maf`, `value`: Observed thresholds and component proportions.
    - `maf_space`, `fitted_values`: Evaluation grid and fitted proportions.
    - `title`, `output_path`: Panel title and destination file.

    **Returns:**

    The path of the saved figure.

    **Raises:**

    - `ValueError` for incompatible plotting arrays or an unsupported file format.
    - `OSError` if the directory or output file cannot be created.
    """
    path = Path(output_path)

    fig, ax = plt.subplots(figsize=(6, 4))
    try:
        ax.semilogx(maf, value, "o", label="data")
        ax.semilogx(maf_space, fitted_values, "-", label="fit")
        ax.set_xlabel("MAF")
        ax.set_ylabel("Value")
        ax.set_title(title)
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3e"))
        fig.tight_layout()

        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300)
    finally:
        plt.close(fig)

    return path


_STYLES = {
    "constant_size_cutoff": ("Constant size, cutoff", "#007C68", "--"),
    "constant_size_smooth": ("Constant size, smooth", "#007C68", "-"),
    "growth_cutoff": ("Growth, cutoff", "#C25300", "--"),
    "growth_smooth": ("Growth, smooth", "#C25300", "-"),
    "varying_spectrum": ("Varying spectrum", "#4053A0", "-"),
}


def _axes_style(ax):
    """Apply common axis formatting to the joint curve and chromosome figures."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#D8DDE3", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useOffset=False)


def _plot_observations(ax, panel: pl.DataFrame) -> None:
    """Draw the shared threshold estimates once, using any complete model's SEs."""
    # An incomplete first model can lack SEs even when another model succeeded.
    obs = panel.drop_nulls("observed")
    if "observed_se" in obs.columns:
        obs = obs.sort("maf", "observed_se", nulls_last=True)
    obs = obs.unique("maf", keep="first", maintain_order=True)
    with_se = obs.drop_nulls("observed_se") if "observed_se" in obs.columns else None
    label = "Observed"
    if with_se is not None and with_se.height:
        label = "Observed ± SE"
        ax.errorbar(
            with_se["maf"],
            with_se["observed"],
            yerr=with_se["observed_se"],
            fmt="none",
            ecolor="#596775",
            elinewidth=0.7,
            capsize=0,
        )
    if panel["extrapolated"].any() and obs.height:
        ax.axvline(obs["maf"].min(), color="#8392a2", lw=0.8, ls=":")
    ax.scatter(
        obs["maf"],
        obs["observed"],
        s=11,
        zorder=5,
        color="#152738",
        edgecolors="white",
        linewidths=0.3,
        label=label,
    )


def plot_curves(predictions: pl.DataFrame, *, figsize: tuple[float, float] | None = None) -> Figure:
    r"""Plot joint predictions and measured proportions in one panel per variance.

    **Arguments:**

    - `predictions`: Long predictions table. Zero MAF is omitted from logarithmic axes.
      Optional LOCO columns provide one-SE bars and pointwise 95% bands.
    - `figsize`: Optional figure size in inches.

    **Returns:**

    A Matplotlib figure for the caller to customize, save or close.

    **Raises:**

    - `ValueError`: No positive thresholds.
    """
    positive = predictions.filter(pl.col("maf") > 0)
    panels = positive.sort("var0", "maf", maintain_order=True).partition_by("var0", maintain_order=True)
    if not panels:
        raise ValueError("plotting requires positive thresholds")
    cols = min(3, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=figsize or (3.05 * cols, 2.35 * rows + 0.45), squeeze=False, layout="constrained"
    )
    for i, panel in enumerate(panels):
        ax = axes.flat[i]
        _axes_style(ax)
        ax.set_xscale("log")
        ax.set_title(r"$\sigma^2$ = " + f"{panel['var0'][0]:.4g}", fontsize=10, pad=8)
        _plot_observations(ax, panel)
        band_label = "95% pointwise CI"
        for j, group in enumerate(panel.partition_by("method", maintain_order=True)):
            label, color, style = _STYLES[group["method"][0]]
            if "lower_95" in group.columns and group["lower_95"].is_not_null().any():
                ax.fill_between(
                    group["maf"].to_numpy(),
                    group["lower_95"].to_numpy(),
                    group["upper_95"].to_numpy(),
                    color=color,
                    alpha=0.18,
                    lw=0,
                    label=band_label,
                )
                band_label = None
            measured = group.filter(~pl.col("extrapolated"))
            ax.plot(measured["maf"], measured["predicted"], ls=style, color=color, lw=1.35, label=label)
            if group["extrapolated"].any():
                extension = group.filter(pl.col("maf") <= measured["maf"].min())
                ax.plot(
                    extension["maf"],
                    extension["predicted"],
                    ls="--",
                    color=color,
                    lw=1.35,
                    label="Extrapolated" if not j else None,
                )
        ax.xaxis.set_major_locator(mticker.LogLocator(numticks=5))
    for ax in axes.flat[len(panels) :]:
        ax.remove()
    fig.supxlabel("Minimum minor allele frequency", fontsize=10)
    fig.supylabel("Component proportion", fontsize=10)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(3, len(labels)), frameon=False, fontsize=8)
    return fig


def plot_loco(loco: pl.DataFrame, *, figsize: tuple[float, float] | None = None) -> Figure:
    r"""Plot signed changes in mutational variance after chromosome deletion.

    **Arguments:**

    - `loco`: Chromosome-by-method influence estimates.
    - `figsize`: Optional figure size in inches.

    **Returns:**

    A Matplotlib figure with one panel per method. Crosses mark failed deletions.

    **Raises:**

    - `ValueError`: No chromosome deletions.
    """
    groups = loco.partition_by("method", maintain_order=True)
    if not groups:
        raise ValueError("plotting requires chromosome deletions")
    fig, axes = plt.subplots(
        len(groups), 1, squeeze=False, figsize=figsize or (7.4, 2.05 * len(groups) + 0.5), layout="constrained"
    )
    for ax, group in zip(axes.flat, groups):
        _axes_style(ax)
        label, color, _ = _STYLES[group["method"][0]]
        ax.set_title(label, fontsize=10)
        ax.axhline(0, color="#555555", lw=0.7)
        ax.set_xticks(range(group.height), group["chromosome"].to_list())
        ax.set_xlim(-0.6, group.height - 0.4)
        for i, row in enumerate(group.iter_rows(named=True)):
            if row["status"] == "failed":
                ax.text(i, 0.04, "×", color="#AB341C", transform=ax.get_xaxis_transform(), ha="center")
                continue
            delta = row["delta"]
            ax.vlines(i, 0, delta, color=color, lw=1.0)
            flagged = row["converged"] is False or row["unstable_extrapolation"] or row["at_bound"]
            ax.scatter(i, delta, s=24, edgecolors=color, facecolors="white" if flagged else color, zorder=3)
    fig.supxlabel("Excluded chromosome", fontsize=10)
    fig.supylabel(r"$\Delta V_M$", fontsize=10)
    return fig
