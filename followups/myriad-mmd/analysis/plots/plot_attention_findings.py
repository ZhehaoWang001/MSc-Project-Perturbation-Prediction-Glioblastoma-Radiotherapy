"""Attention changes and RNA agreement for the current MMD-selected checkpoints.

Figure contract
Claim: scGPT has pair-dependent late attention changes; scGenePT concentrates
late attention on a few keys, despite RNA responses in both models.
Evidence: a, all four mouse-level layer-11 focal module changes; b, the share
of the 100 strongest positive edges belonging to the most frequent key gene;
c, Pearson agreement between observed RNA changes and mean matched-label
prediction changes across 2,471 symbols.
Archetype: quantitative comparison with one larger attention panel.
Backend: the established Python/matplotlib analysis workflow.
Format: 183 × 124 mm, 600-dpi PNG. All mouse observations
for the selected prespecified modules are shown. No tests or intervals.
Attention rows are query genes and columns key genes. RNA is separate evidence.
"""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

MODELS = ["scgpt_mmd", "scgenept_mmd"]
NAMES = {"scgpt_mmd": "scGPT, epoch 14", "scgenept_mmd": "scGenePT, epoch 57"}
COLORS = {"scgpt_mmd": "#4477AA", "scgenept_mmd": "#CC8844"}
MARKERS = {"scgpt_mmd": "s", "scgenept_mmd": "^"}
PAIRS = [
    ("Cell cycle", "Cell cycle", "Cycle to cycle"),
    ("Cell cycle", "Interferon and PD-L1", "Cycle to IFN/PD-L1"),
    ("NPC markers", "Interferon and PD-L1", "NPC markers to IFN/PD-L1"),
    ("Interferon and PD-L1", "Interferon and PD-L1", "IFN/PD-L1 to IFN/PD-L1"),
]


def title(axis, letter, text):
    axis.text(-0.035, 1.09, letter, transform=axis.transAxes, ha="right",
              va="baseline", fontsize=9, weight="bold")
    axis.set_title(text, loc="left", fontsize=8.2, pad=10)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_modules(axis, root, source):
    title(axis, "a", "One-week attention changes at layer 11")
    for model_index, model in enumerate(MODELS):
        table = pd.read_csv(root / model / "mouse_modules.csv", dtype={"head": str})
        table = table.loc[
            table.layer.eq(11) & table.contrast.eq("1week_vs_ctrl")
            & table.cell_type.eq("all") & table["head"].eq("mean")
        ]
        for index, (query, key, label) in enumerate(PAIRS):
            values = table.loc[table.query_module.eq(query) & table.key_module.eq(key)].sort_values("Sample")
            assert values.Sample.nunique() == len(values) == 4
            y = index + (-0.18 if model_index == 0 else 0.18)
            effect = values.delta.to_numpy() * 1e4
            axis.scatter(effect, y + np.linspace(-0.15, 0.15, 4), s=12, alpha=0.56,
                         color=COLORS[model], marker=MARKERS[model], lw=0, zorder=2)
            axis.scatter(effect.mean(), y, s=44, marker=MARKERS[model], facecolor="none",
                         edgecolor=COLORS[model], linewidths=1.1, zorder=3)
            for (_, row), effect_value in zip(values.iterrows(), effect):
                source.append({"panel": "a", "model": model, "Sample": row.Sample,
                               "layer": 11, "contrast": "1week_vs_ctrl", "query_module": query,
                               "key_module": key, "delta": row.delta, "plotted_delta_times_1e4": effect_value})
    axis.axvline(0, color="#82878D", lw=0.8, zorder=0)
    axis.set_yticks(range(4), [pair[2] for pair in PAIRS])
    axis.set_ylim(3.55, -0.5)
    axis.set_xlim(-3.1, 3.75)
    axis.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    axis.set_xlabel(r"Change in mean attention per pair ($\times 10^{-4}$)")
    axis.tick_params(axis="y", length=0)


def draw_concentration(axis, root, source):
    title(axis, "b", "Gains concentrated on one key gene")
    for layer_index, layer in enumerate([5, 11]):
        for model_index, model in enumerate(MODELS):
            edges = pd.read_csv(root / model / "top_edges.csv")
            gains = edges.loc[edges.layer.eq(layer) & edges.contrast.eq("1week_vs_ctrl") & edges.delta.gt(0)]
            assert len(gains) == 100
            key, count = gains.key_gene.value_counts().items().__next__()
            x = layer_index + (-0.15 if model_index == 0 else 0.15)
            axis.bar(x, count, 0.26, color=COLORS[model], alpha=0.92)
            axis.text(x, count + 3, f"{key}\n{count}%", ha="center", va="bottom",
                      fontsize=6.6, color=COLORS[model])
            source.append({"panel": "b", "model": model, "layer": layer, "contrast": "1week_vs_ctrl",
                           "dominant_key": key, "n_positive_edges": len(gains),
                           "n_positive_edges_with_dominant_key": count, "percent": count})
    axis.set_xticks([0, 1], ["Layer 5", "Layer 11"])
    axis.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    axis.set_ylim(0, 133)
    axis.set_xlim(-0.53, 1.53)
    axis.set_ylabel("Largest key share of top 100 gains", fontsize=7)


def draw_rna(axis, metrics, source):
    title(axis, "c", "Matched-label RNA agreement")
    aliases = {"scgpt_mmd": "scgpt_epoch14", "scgenept_mmd": "scgenept_epoch57"}
    for index, contrast in enumerate(["24h_vs_ctrl", "1week_vs_ctrl"]):
        for model_index, model in enumerate(MODELS):
            rows = metrics.loc[metrics.model.eq(aliases[model]) & metrics.contrast.eq(contrast)]
            assert len(rows) == 1
            r = float(rows.pearson.iloc[0])
            x = index + (-0.15 if model_index == 0 else 0.15)
            axis.bar(x, r, 0.26, color=COLORS[model], alpha=0.92)
            offset = 0.025 if r >= 0 else -0.025
            axis.text(x, r + offset, f"{r:.2f}", ha="center",
                      va="bottom" if r >= 0 else "top", fontsize=7, color=COLORS[model])
            source.append({"panel": "c", "model": model, "contrast": contrast,
                           "n_symbols": int(rows.n_symbols.iloc[0]), "pearson": r,
                           "rmse": float(rows.rmse.iloc[0])})
    axis.axhline(0, lw=0.75, color="#82878D")
    axis.set_ylim(-0.16, 0.85)
    axis.set_yticks([0, 0.25, 0.5, 0.75])
    axis.set_xticks([0, 1], ["24 hours", "One week"])
    axis.set_ylabel("RNA effect correlation\n(2,471 symbols)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.input_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["checkpoints"]["scgpt_mmd"]["epoch"] == 14
    assert manifest["checkpoints"]["scgenept_mmd"]["epoch"] == 57
    assert all(v["mmd_weight"] == 0.1 for v in manifest["checkpoints"].values())
    assert all(v == 32 for v in manifest["controls_per_mouse"].values())
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "legend.frameon": False,
    })
    fig = plt.figure(figsize=(7.205, 4.882))  # 183 × 124 mm
    grid = fig.add_gridspec(2, 2, height_ratios=[1.55, 1],
                          left=0.30, right=0.975, bottom=0.15, top=0.84,
                          hspace=1.0, wspace=0.52)
    source = []
    draw_modules(fig.add_subplot(grid[0, :]), args.input_dir, source)
    draw_concentration(fig.add_subplot(grid[1, 0]), args.input_dir, source)
    draw_rna(fig.add_subplot(grid[1, 1]), pd.read_csv(args.metrics), source)
    handles = [Line2D([], [], marker=MARKERS[model], color=COLORS[model], lw=0,
                      ms=5, label=NAMES[model]) for model in MODELS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.61, 0.975),
               ncol=2, handletextpad=0.3, columnspacing=2, fontsize=8)
    fig.text(0.30, 0.075, "Small points: four familiar mice. Open markers: equal-mouse means.",
             fontsize=6.7, color="#555B61")
    fig.text(0.30, 0.035, "Query attends to key. Same 128 control nuclei; RNA is a descriptive label probe.",
             fontsize=6.7, color="#555B61")
    fig.savefig(args.output_dir / "attention_key_findings.png", dpi=600)
    pd.DataFrame(source).to_csv(args.output_dir / "source_data.csv", index=False)
    hashes = {"manifest": hash_file(args.input_dir / "manifest.json"), "rna_metrics": hash_file(args.metrics)}
    for model in MODELS:
        for file in ["mouse_modules.csv", "top_edges.csv"]:
            hashes[f"{model}/{file}"] = hash_file(args.input_dir / model / file)
    qa = {
        "backend": "Python/matplotlib", "dimensions_mm": [183, 124], "source_sha256": hashes,
        "biological_replicates": 4, "matched_control_nuclei": 128,
        "exclusion_rule": "Panels a-b report the specified one-week-vs-control contrasts and layers. Panel a uses the four listed module pairs; all four mouse observations are retained. Panel b uses every edge in each exported 100-edge positive tail.",
        "statistics": "Descriptive. No p values or confidence intervals. Open markers are equal-mouse means.",
        "attention_direction": "query attends to key", "rna_metric": "Pearson correlation of equal-mouse mean matched-label effects versus measured independent-mouse contrasts across 2471 symbols.",
        "raster_policy": "Single 600-dpi PNG.",
        "review_status": "Pending rendered inspection",
        "scope_caveats": ["Same four familiar source mice; these are not held-out mouse generalisation results.", "The all-zero control flag was outside the scGenePT directly supervised treatment configurations; each comparison to this control flag is a diagnostic matched-label probe.", "Panel b describes the exported top-100 positive edge tails, not whole-network causal regulatory structure.", "Module names denote gene panels, not the input-cell state classification.", "scGPT also shows key concentration at layer 11 (78 of 100 gains share ADAMTS3)."],
    }
    (args.output_dir / "qa_notes.json").write_text(json.dumps(qa, indent=2) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
