#!/usr/bin/env python3
"""Plot saved-export pathway concordance and the four prespecified Hallmark sets."""
from pathlib import Path
import argparse

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


MODELS = [("scGPT", "No MMD"), ("scGPT", "MMD 0.1"), ("scGenePT", "No MMD"), ("scGenePT", "MMD 0.1")]
ARM_LABELS = [f"{family}  |  {model}" for family, model in MODELS]
DAYS = [("IR-24h", "24 h", "#7D5A27", "o"), ("IR-1week", "1 week", "#267C84", "D")]
FOCUS = ["Interferon alpha", "Interferon gamma", "E2F targets", "G2/M checkpoint"]
NES_LIMIT = 3.2
POPULATION = "population_training_control"
MATCHES = [("matched_saved_sources", "All saved sources"), ("fixed_saved_sources", "49 common sources")]
MPL_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "legend.frameon": False,
}


def label_panel(ax, panel, title):
    ax.set_title(f"{panel}   {title}", loc="left", fontweight="bold", pad=10)


def dot_panel(ax, metrics, row_definitions, lower=0):
    for i, (contrast, family, model, label) in enumerate(row_definitions):
        row = metrics.loc[
            metrics.contrast.eq(contrast) & metrics.family.eq(family) & metrics.model.eq(model)
        ].set_index("condition")
        assert len(row) == 2
        for j, (condition, _, colour, marker) in enumerate(DAYS):
            ax.scatter(row.loc[condition, "pearson_nes"], i + [-0.12, 0.12][j], s=27, color=colour,
                       marker=marker, edgecolor="white", linewidth=0.45, zorder=3)
    ax.set_xlim(lower, 1)
    ticks = [0, 0.25, 0.50, 0.75, 1.0] if lower == 0 else [-.25, 0, .25, .50, .75, 1.0]
    ax.set_xticks(ticks)
    ax.set_ylim(len(row_definitions) - 0.5, -0.5)
    ax.set_yticks(np.arange(len(row_definitions)), [row[-1] for row in row_definitions], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#dedede", linewidth=0.5)
    if lower < 0:
        ax.axvline(0, color="#999999", linewidth=0.75, zorder=0)
    ax.axhline(1.5, color="#d9d9d9", linewidth=0.65, zorder=0)
    ax.set_xlabel("Pearson correlation of pathway NES")


def focus_panel(ax, focus):
    rows = [("Shared", "Observed"), *MODELS]
    xlabels = ["IFN α", "IFN γ", "E2F", "G2/M"] * 2
    values = np.empty((len(rows), len(xlabels)))
    qvalues = values.copy()
    for i, (family, model) in enumerate(rows):
        for j, (condition, _, _, _) in enumerate(DAYS):
            arm = focus.loc[
                focus.condition.eq(condition) & focus.family.eq(family) & focus.model.eq(model)
            ].set_index("pathway_display")
            values[i, j * 4:(j + 1) * 4] = arm.loc[FOCUS, "nes"]
            qvalues[i, j * 4:(j + 1) * 4] = arm.loc[FOCUS, "gsea_fdr"]
    assert np.max(np.abs(values)) <= NES_LIMIT
    image = ax.imshow(values, cmap="RdBu_r", vmin=-NES_LIMIT, vmax=NES_LIMIT, aspect="auto")
    for (i, j), val in np.ndenumerate(values):
        significant = qvalues[i, j] < .05
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, edgecolor="white", facecolor="none", lw=0.7))
        rgb = np.asarray(image.cmap(image.norm(val))[:3])
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        luminance = linear @ np.array([.2126, .7152, .0722])
        ax.text(j, i, f"{val:.2f}{'*' if significant else ''}", ha="center", va="center",
                color="white" if luminance < .179 else "#000000",
                fontweight="bold" if significant else "normal", fontsize=7.5)
    ax.set_yticks(np.arange(len(rows)), ["Observed", *ARM_LABELS])
    ax.set_xticks(np.arange(len(xlabels)), xlabels)
    ax.tick_params(length=0, pad=4)
    ax.axvline(3.5, lw=1.6, color="white")
    ax.axhline(.5, lw=1.6, color="white")
    for x, (_, title, _, _) in zip([1.5, 5.5], DAYS):
        ax.text(x, 1.018, title, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def add_key(fig, panel, image):
    cbar = fig.colorbar(image, ax=panel, orientation="horizontal", shrink=.34, aspect=32,
                       pad=.20, anchor=(1.0, 0.0), ticks=[-NES_LIMIT, 0, NES_LIMIT])
    cbar.ax.tick_params(labelsize=6.5, length=2.2)
    cbar.ax.set_xlabel("NES", fontsize=7, labelpad=1)
    panel.text(.005, -.21, "* GSEA FDR < 0.05", transform=panel.transAxes, va="top", fontsize=7)


def add_day_legend(fig):
    fig.legend(
        handles=[Line2D([], [], color=colour, marker=marker, markersize=4.6, linestyle="None", label=title)
                 for _, title, colour, marker in DAYS],
        ncol=2, loc="upper right", bbox_to_anchor=(.961, .992), borderaxespad=0,
    )


def export(fig, stem, out):
    fig.savefig(out / f"{stem}.png", dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True,
                        help="Saved prediction pathway tables from analyse_pathways.py")
    parser.add_argument("--supplement", type=Path,
                        help="Optional 32-input probe aggregate GSEA tables")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(MPL_STYLE)
    metrics = pd.read_csv(args.population / "pathway_recovery_metrics.csv").query(
        "library == 'Hallmark+Reactome' and database == 'all'"
    )
    focus = pd.read_csv(args.population / "focus_pathways.csv").query(
        "library == 'Hallmark+Reactome' and contrast == @POPULATION and database == 'Hallmark'"
    )
    assert metrics.n_pathways.eq(366).all()
    fig = plt.figure(figsize=(7.20, 4.95), layout=None)
    grid = fig.add_gridspec(
        2, 2, left=.235, right=.945, bottom=.095, top=.86,
        width_ratios=[1, 1], height_ratios=[1, 1.15], hspace=.70, wspace=.95,
    )
    a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    dot_panel(a, metrics, [(POPULATION, *pair, label) for pair, label in zip(MODELS, ARM_LABELS)])
    dot_panel(b, metrics, [
        (contrast, "scGPT", model, f"{label}\n{model}" if i == 0 else model)
        for contrast, label in MATCHES for i, model in enumerate(("No MMD", "MMD 0.1"))
    ])
    label_panel(a, "a", "Population response")
    label_panel(b, "b", "Matched scGPT response")
    image = focus_panel(c, focus)
    c.text(-.005, 1.16, "c   Prespecified Hallmark pathways in the population response",
           transform=c.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=8.5)
    add_day_legend(fig)
    add_key(fig, c, image)
    export(fig, "comparative_pathways", args.out)

    if args.supplement is not None:
        plot_common_probe(args.supplement, args.out)


def plot_common_probe(supplement, out):
    contrast = "common_32_input_label_effect"
    metrics = pd.read_csv(supplement / "pathway_recovery_metrics.csv").query(
        "library == 'Hallmark+Reactome' and database == 'all' and contrast == @contrast"
    )
    focus = pd.read_csv(supplement / "focus_pathways.csv").query(
        "library == 'Hallmark+Reactome' and database == 'Hallmark' and contrast == @contrast"
    )
    assert metrics.n_pathways.eq(366).all()
    fig = plt.figure(figsize=(7.20, 5.25), layout=None)
    grid = fig.add_gridspec(2, 1, left=.235, right=.945, bottom=.125, top=.88,
                           height_ratios=[1, 1.2], hspace=.75)
    a, b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
    dot_panel(a, metrics, [(contrast, *pair, label) for pair, label in zip(MODELS, ARM_LABELS)], lower=-.4)
    label_panel(a, "a", "Same-input label response across 32 held-out control nuclei")
    image = focus_panel(b, focus)
    b.text(-.005, 1.16, "b   Prespecified Hallmark pathways",
           transform=b.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=8.5)
    add_day_legend(fig)
    add_key(fig, b, image)
    fig.text(.235, .029, "scGenePT contrasts use an all-zero flag reference outside the treated training graph.",
             fontsize=7, color="#444444")
    export(fig, "common_input_pathways", out)


if __name__ == "__main__":
    main()
