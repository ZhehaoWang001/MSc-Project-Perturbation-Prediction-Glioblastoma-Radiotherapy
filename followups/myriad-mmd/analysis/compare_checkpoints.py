"""Compare checkpoint selection on the same Myriad nuclei and feature axis."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

from audit_results import CONDITIONS, CONTRASTS, expression_contrasts, measured_rna, model_rna
from analyse_pathways import HALLMARK, REACTOME, read_gene_sets, run_gsea


def load_verified_cohort(older, newer):
    same_files = ["common_feature_map.csv", "selected_control_nuclei.csv", "observed_expression_by_mouse.csv"]
    for file in same_files:
        assert (older / file).read_bytes() == (newer / file).read_bytes(), file
    for path in (older / "scgpt_mmd").iterdir():
        assert path.read_bytes() == (newer / "scgpt_mmd" / path.name).read_bytes(), path.name
    manifests = [json.loads((root / "manifest.json").read_text()) for root in (older, newer)]
    for manifest in manifests:
        assert manifest["status"] == "completed"
    for key in ["seed", "layers", "cells_per_mouse", "query_block", "batch_size"]:
        assert manifests[0]["arguments"][key] == manifests[1]["arguments"][key], key
    assert [m["checkpoints"]["scgenept_mmd"]["epoch"] for m in manifests] == [28, 57]
    assert [m["checkpoints"]["scgenept_mmd"]["selection_metric"] for m in manifests] == ["pearson_delta", "mmd"]
    return pd.read_csv(older / "common_feature_map.csv")


def energy_distance(x, y, within_y):
    within_x = 2 * pdist(x).sum() / len(x)**2
    return 2 * cdist(x, y).mean() - within_x - within_y


def pc1_share(values):
    centered = values - values.mean(axis=0)
    gram = centered @ centered.T
    return 100 * np.linalg.eigvalsh(gram)[-1] / np.trace(gram)


def distribution_checks(predicted, measured, states, observed_values):
    rows = []
    for position, label in enumerate(CONDITIONS):
        observed = observed_values[states[label].index]
        observed_mean = measured[label].mean(axis=0)
        observed_var = observed.var(axis=0, ddof=1).sum()
        observed_pc1 = pc1_share(observed) if label == "IR-1week" else np.nan
        within_observed = 2 * pdist(observed).sum() / len(observed)**2
        for model, (_, profiles) in predicted.items():
            values = profiles[position]
            for mode, scores in [("raw", values), ("floored", values.clip(min=0))]:
                rows.append({
                    "checkpoint": model, "condition": label, "output_range": mode,
                    "variance_retained_pct": 100 * scores.var(axis=0, ddof=1).sum()/observed_var,
                    "negative_pct": 100 * np.mean(scores < 0),
                    "n_profiles_majority_negative": int((np.mean(scores < 0, axis=1) > 0.5).sum()),
                    "week_pc1_share_pct": pc1_share(scores) if label == "IR-1week" else np.nan,
                    "observed_week_pc1_share_pct": observed_pc1,
                    "pseudobulk_rmse": np.sqrt(np.mean((scores.mean(axis=0)-observed_mean)**2)),
                    "energy_distance": energy_distance(scores, observed, within_observed),
                })
    return pd.DataFrame(rows)


def compare_attention(older, newer):
    inputs = [pd.read_csv(root / "scgenept_mmd" / "focus_edges.csv") for root in (older, newer)]
    ids = ["layer", "contrast", "query_feature", "key_feature"]
    aligned = inputs[0].merge(inputs[1], on=ids, validate="one_to_one", suffixes=("_e28", "_e57"))
    assert len(aligned) == len(inputs[0]) == len(inputs[1])
    rows = []
    for (layer, contrast), group in aligned.groupby(["layer", "contrast"]):
        row = {"layer": layer, "contrast": contrast, "n_edges": len(group),
               "rank_correlation": group.delta_e28.corr(group.delta_e57, method="spearman"),
               "same_direction_pct": 100 * (np.sign(group.delta_e28) == np.sign(group.delta_e57)).mean()}
        for epoch in (28, 57):
            values = group[[f"key_feature", f"delta_e{epoch}"]]
            key_mean = values.groupby("key_feature")[f"delta_e{epoch}"].transform("mean")
            delta = values[f"delta_e{epoch}"]
            row[f"epoch{epoch}_key_mean_r2"] = 1 - (delta - key_mean).pow(2).sum() / (delta - delta.mean()).pow(2).sum()
            row[f"epoch{epoch}_median_abs_delta"] = delta.abs().median()
        rows.append(row)
    return pd.DataFrame(rows)


def pathway_checks(measured, predicted, genes, gmt_dir, out):
    observed = np.stack([measured[condition].mean(axis=0) for condition in CONDITIONS])
    rows = []
    for contrast, (after, before) in CONTRASTS.items():
        models = {"observed": observed[after] - observed[before]}
        models.update({model: (means[after]-means[before]).mean(axis=0)
                       for model, (means, _) in predicted.items()})
        for model, delta in models.items():
            rows.append(pd.DataFrame({"gene": genes, "score": delta, "contrast": contrast,
                                      "condition": CONDITIONS[after], "family": model, "model": model}))
    libraries = read_gene_sets(gmt_dir, genes, out)
    assert len(libraries["Hallmark+Reactome"]) == 366
    results = run_gsea(pd.concat(rows, ignore_index=True), {"Hallmark+Reactome": libraries["Hallmark+Reactome"]}, out)
    agreement = []
    for contrast, group in results.groupby("contrast"):
        scores = group.pivot(index="term", columns="model", values="nes")
        for model in predicted:
            agreement.append({"contrast": contrast, "checkpoint": model, "n_pathways": len(scores),
                              "pearson_nes": scores[model].corr(scores.observed)})
    pd.DataFrame(agreement).to_csv(out / "pathway_agreement.csv", index=False)
    focus = set(HALLMARK.values()) | set(REACTOME.values())
    results.loc[results.pathway.isin(focus)].to_csv(out / "focus_pathways.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["older", "newer", "scgpt_export_dir", "gmt_dir", "out"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    common = load_verified_cohort(args.older, args.newer)
    codes, genes = pd.factorize(common.gene, sort=False)
    copies = np.bincount(codes)
    measured, states, values = measured_rna(args.scgpt_export_dir, common, codes, copies)
    previous = model_rna(args.older, common, codes, copies)
    current = model_rna(args.newer, common, codes, copies)
    predicted = {"scgpt_epoch14": previous["scgpt_mmd"],
                 "scgenept_epoch28": previous["scgenept_mmd"],
                 "scgenept_epoch57": current["scgenept_mmd"]}
    expression, markers = expression_contrasts(measured, predicted, genes)
    expression.to_csv(args.out / "expression_agreement.csv", index=False)
    markers.to_csv(args.out / "extended_marker_checks.csv", index=False)
    distribution_checks(predicted, measured, states, values).to_csv(args.out / "distribution_checks.csv", index=False)
    compare_attention(args.older, args.newer).to_csv(args.out / "focus_edge_comparison_across_epochs.csv", index=False)
    pathway_checks(measured, predicted, genes, args.gmt_dir, args.out)


if __name__ == "__main__":
    main()
