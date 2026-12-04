#!/usr/bin/env python3
"""Reproduce the audited feature-selection figure from supplied source files.

No HVG recalculation, model fitting, or new gene rankings are performed.
Run with the two aggregate source CSVs from the original audit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-counts", type=Path, required=True)
    parser.add_argument("--gene-availability", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stages = pd.read_csv(args.feature_counts)
    genes = pd.read_csv(args.gene_availability)
    assert len(stages) == 5 and len(genes) == 11

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(7.2047244094, 4.25196850394))  # 183 × 108 mm
    grid = fig.add_gridspec(1, 2, width_ratios=[1.52, 1], left=.285, right=.985,
                           bottom=.235, top=.70, wspace=.52)
    ax = fig.add_subplot(grid[0])
    navy, teal, pale, ink = "#315F76", "#71A2AA", "#E7ECEF", "#243746"
    y = np.arange(len(stages))
    colors = ["#B5C9D2", "#8EAFBF", teal, navy, navy]
    bars = ax.barh(y, stages.feature_positions, color=colors, height=.54)
    ax.set_yticks(y, stages.stage)
    ax.invert_yaxis()
    ax.set_xlim(0, 36000)
    ax.set_xticks([0, 10000, 20000, 30000], ["0", "10,000", "20,000", "30,000"])
    ax.set_xlabel("Feature positions retained", labelpad=5)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#AAB5BD")
    ax.xaxis.grid(True, color="#EEF1F3", linewidth=.5)
    ax.set_axisbelow(True)
    for bar, count in zip(bars, stages.feature_positions):
        ax.text(count + 550, bar.get_y() + bar.get_height() / 2, f"{count:,}",
                ha="left", va="center", fontsize=7, color=ink)

    bx = fig.add_subplot(grid[1])
    columns = ["mapped", "expression_filter_pass", "in_scgpt_vocabulary", "inherited_hvg", "retained_common_axis"]
    values = genes[columns].to_numpy(dtype=int)
    bx.imshow(values, cmap=ListedColormap([pale, navy]), vmin=0, vmax=1, aspect="auto", interpolation="none")
    bx.set_yticks(np.arange(len(genes)), genes.human_gene, fontstyle="italic", fontsize=6.8)
    bx.set_xticks(np.arange(5), ["Mapped", "≥3 nuclei", "Vocabulary", "Inherited\nHVG", "Retained"])
    bx.xaxis.tick_top()
    bx.tick_params(axis="x", labelrotation=55, length=0, pad=3, labelsize=6)
    for tick in bx.get_xticklabels():
        tick.set_ha("left")
        tick.set_rotation_mode("anchor")
    bx.tick_params(axis="y", length=0, pad=4)
    bx.set_xticks(np.arange(-.5, 5, 1), minor=True)
    bx.set_yticks(np.arange(-.5, len(genes), 1), minor=True)
    bx.grid(which="minor", color="white", linewidth=1.5)
    bx.tick_params(which="minor", bottom=False, top=False, left=False)
    bx.axhline(8.5, color="white", linewidth=5)
    for spine in bx.spines.values():
        spine.set_visible(False)
    bx.legend(handles=[Patch(facecolor=navy, label="Yes"), Patch(facecolor=pale, label="No")],
              loc="upper left", bbox_to_anchor=(-.05, -.09), ncol=2, fontsize=6.8, handlelength=1, columnspacing=1.5)

    fig.text(.028, .965, "Inherited HVG selection limits the current gene universe", fontsize=11,
             fontweight="bold", ha="left", va="top", color=ink)
    fig.text(.028, .902, "The available raw matrix contains 32,287 mouse features across 19,037 nuclei.",
             fontsize=7.4, ha="left", color=ink)
    fig.text(.028, .832, "a", fontsize=9, fontweight="bold", color=ink)
    fig.text(.062, .832, "Feature retention", fontsize=8, fontweight="bold", color=ink)
    fig.text(.678, .832, "b", fontsize=9, fontweight="bold", color=ink)
    fig.text(.712, .832, "Selected gene coverage", fontsize=8, fontweight="bold", color=ink)
    fig.text(.028, .118, "The original flag marks 3,002 mouse HVGs. Mapping and expression filtering leave 2,516 biological columns.",
             fontsize=6.7, ha="left", color=ink)
    fig.text(.028, .076, "The common model axis has 2,498 positions representing 2,471 unique human symbols. Legacy v12 used 2,465 biological columns.",
             fontsize=6.7, ha="left", color=ink)
    fig.text(.028, .034, "Gene examples are selected coverage checks. No new HVG ranking or model training was performed.",
             fontsize=6.7, ha="left", color=ink)
    fig.savefig(args.output / "feature_selection_audit.png", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
