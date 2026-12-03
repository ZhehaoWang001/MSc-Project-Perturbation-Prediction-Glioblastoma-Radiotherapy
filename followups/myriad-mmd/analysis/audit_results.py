"""Recompute RNA agreement, attention agreement and selected-marker sensitivity."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

MODELS = ["scgpt_mmd", "scgenept_mmd"]
CONDITIONS = ["ctrl", "IR-24h", "IR-1week"]
CONTRASTS = {"24h_vs_ctrl": (1, 0), "1week_vs_ctrl": (2, 0), "1week_vs_24h": (2, 1)}
MARKERS = ["OSMR", "NRXN3", "TENM3", "CCN4", "CD274", "CD44", "CXCL10", "ISG15"]
LAYER_VALUES = [0, 5, 11]


def collapse_symbols(matrix, feature_to_symbol, copies):
    collapsed = np.zeros((len(matrix), len(copies)), dtype=np.float64)
    np.add.at(collapsed.T, feature_to_symbol, matrix.T)
    return collapsed / copies


def measured_rna(reference, common, codes, copies):
    metadata = pd.read_csv(reference / "test_metadata.csv")
    expression = np.load(reference / "test_expression.npy", mmap_mode="r", allow_pickle=False)
    genes = np.asarray(json.loads((reference / "gene_names.json").read_text()))
    ids = np.load(reference / "gene_ids.npy", allow_pickle=False)
    columns = common.scgpt_mmd_export_column.to_numpy()
    assert np.array_equal(genes[columns], common.gene) and np.array_equal(ids[columns], common.token_id)
    assert len(metadata) == len(expression) and metadata.cell_id.is_unique
    values = collapse_symbols(expression[:, columns], codes, copies)
    mouse_means = {}
    state_inputs = {}
    for condition in CONDITIONS:
        group = metadata.loc[metadata.condition.eq(condition)]
        assert group.Sample.nunique() == 4
        mouse_means[condition] = np.stack([values[mouse.index].mean(axis=0)
                                           for _, mouse in group.groupby("Sample")])
        state_inputs[condition] = group
    return mouse_means, state_inputs, values


def model_rna(input_dir, common, codes, copies):
    selected = pd.read_csv(input_dir / "selected_control_nuclei.csv").set_index("cell_id")
    assert len(selected) == 128 and selected.groupby("Sample").size().eq(32).all()
    mapped = {}
    for model in MODELS:
        predfile = input_dir / model / "matched_predictions.npz"
        with np.load(predfile, allow_pickle=False) as data:
            assert data["conditions"].tolist() == CONDITIONS
            assert np.array_equal(data["feature_positions"], common.feature_position)
            assert set(data["cell_ids"]) == set(selected.index)
            mice = selected.loc[data["cell_ids"], "Sample"].to_numpy()
            values = np.stack([collapse_symbols(array, codes, copies) for array in data["predictions"]])
        means = np.stack([[array[mice == mouse].mean(axis=0) for mouse in sorted(set(mice))]
                          for array in values])
        mapped[model] = (means, values)
    return mapped


def expression_contrasts(measured, predicted, genes):
    observed = np.stack([measured[condition].mean(axis=0) for condition in CONDITIONS])
    marker_results, comparison_results = [], []
    for contrast, (after, before) in CONTRASTS.items():
        shift = observed[after] - observed[before]
        observed_top = set(np.argsort(-np.abs(shift))[:100])
        for model, (mouse_means, values) in predicted.items():
            predicted_delta = (mouse_means[after] - mouse_means[before]).mean(axis=0)
            comparison_results.append({
                "model": model, "contrast": contrast, "n_symbols": len(genes),
                "pearson": np.corrcoef(shift, predicted_delta)[0, 1],
                "rmse": np.sqrt(np.mean((shift-predicted_delta)**2)),
                "zero_change_rmse": np.sqrt(np.mean(shift**2)),
                "observed_abs_mean_delta": np.abs(shift).mean(),
                "predicted_abs_mean_delta": np.abs(predicted_delta).mean(),
                "predicted_mean_abs_cell_gene_delta": np.abs(values[after]-values[before]).mean(),
                "top100_absolute_overlap": len(observed_top & set(np.argsort(-np.abs(predicted_delta))[:100])),
            })
        for gene in MARKERS:
            index = genes.get_loc(gene)
            a = measured[CONDITIONS[after]][:, index]
            b = measured[CONDITIONS[before]][:, index]
            omitted_a = (a.sum() - a) / (len(a) - 1)
            omitted_b = (b.sum() - b) / (len(b) - 1)
            omission = omitted_a[:, None] - omitted_b[None, :]
            marker_results.append({
                "gene": gene, "contrast": contrast, "observed_delta": shift[index],
                **{model: (means[after, :, index]-means[before, :, index]).mean()
                   for model, (means, _) in predicted.items()},
                "observed_positive_omissions": int((omission > 0).sum()),
                "observed_omission_min": omission.min(), "observed_omission_max": omission.max(),
            })
    return pd.DataFrame(comparison_results), pd.DataFrame(marker_results)


def state_decomposition(input_dir, states, values, genes):
    coverage = pd.read_csv(input_dir / "focus_gene_coverage.csv")
    panels = {
        name: genes.get_indexer(coverage.loc[coverage.module.eq(name), "gene"])
        for name in ("Interferon and PD-L1", "Cell cycle")
    }
    panels.update({gene: [genes.get_loc(gene)] for gene in ["CD274", "CD44", "OSMR"]})
    labels = sorted(set().union(*(set(frame.cell_type) for frame in states.values())))
    rows = []
    for panel, indexes in panels.items():
        assert np.min(indexes) >= 0
        score = values[:, indexes].mean(axis=1)
        estimated = {}
        for condition, metadata in states.items():
            fraction, contribution = [], []
            for _, mouse in metadata.groupby("Sample"):
                fractions = mouse.cell_type.value_counts().reindex(labels, fill_value=0) / len(mouse)
                sums = pd.Series(score[mouse.index], index=mouse.cell_type).groupby(level=0).sum()
                fraction.append(fractions)
                contribution.append(sums.reindex(labels, fill_value=0) / len(mouse))
            weight = np.mean(fraction, axis=0)
            assert (weight > 0).all()
            estimated[condition] = (weight, np.mean(contribution, axis=0) / weight)
        for contrast, (after, before) in CONTRASTS.items():
            pa, sa = estimated[CONDITIONS[after]]
            pb, sb = estimated[CONDITIONS[before]]
            delta = pa @ sa - pb @ sb
            within = ((pa + pb) / 2) @ (sa - sb)
            composition = ((sa + sb) / 2) @ (pa - pb)
            assert np.isclose(delta, within + composition)
            rows.append({"panel": panel, "contrast": contrast, "observed_delta": delta,
                         "within_state": within, "composition": composition})
    return pd.DataFrame(rows)


def key_mean_r2(edges):
    prediction = edges.groupby("key_feature").delta.transform("mean")
    return 1 - (edges.delta-prediction).pow(2).sum() / (edges.delta-edges.delta.mean()).pow(2).sum()


def focus_edge_concordance(input_dir):
    edges = pd.read_csv(input_dir / "focus_edge_comparison.csv")
    rows, key_fit = [], []
    for (layer, contrast), block in edges.groupby(["layer", "contrast"]):
        wide = block.pivot(index=["query_feature", "key_feature"], columns="model", values="delta")
        assert len(wide) == 342 and wide.notna().all().all()
        left, right = wide.scgpt_mmd, wide.scgenept_mmd
        rows.append({
            "layer": layer, "contrast": contrast, "n_directed_edges": len(wide),
            "signed_rank_correlation": left.corr(right, method="spearman"),
            "direction_agreement": (np.sign(left) == np.sign(right)).mean(),
            **{f"{model}_median_abs_delta": wide[model].abs().median() for model in MODELS},
        })
        for model, estimates in block.groupby("model"):
            strongest = estimates.groupby("key_feature").delta.mean().abs().nlargest(3).index
            reduced = estimates.loc[~estimates.key_feature.isin(strongest)]
            key_fit.append({
                "model": model, "layer": layer, "contrast": contrast,
                "key_mean_r2": key_mean_r2(estimates), "n_edges": len(estimates),
                "key_mean_r2_excluding_top3_keys": key_mean_r2(reduced),
                "remaining_edges": len(reduced),
            })
    return pd.DataFrame(rows), pd.DataFrame(key_fit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("scgpt_export_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.input_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed" and manifest["arguments"]["layers"] == LAYER_VALUES
    common = pd.read_csv(args.input_dir / "common_feature_map.csv")
    codes, genes = pd.factorize(common.gene, sort=False)
    copies = np.bincount(codes)
    assert len(common) == 2498 and len(genes) == 2471
    measured, states, values = measured_rna(args.scgpt_export_dir, common, codes, copies)
    predicted = model_rna(args.input_dir, common, codes, copies)
    expression, markers = expression_contrasts(measured, predicted, genes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    expression.to_csv(args.output_dir / "expression_agreement.csv", index=False)
    markers.to_csv(args.output_dir / "extended_marker_checks.csv", index=False)
    pair_agreement, key_fit = focus_edge_concordance(args.input_dir)
    pair_agreement.to_csv(args.output_dir / "focus_edge_concordance.csv", index=False)
    key_fit.to_csv(args.output_dir / "attention_key_concentration.csv", index=False)
    state_decomposition(args.input_dir, states, values, genes).to_csv(
        args.output_dir / "observed_state_decomposition.csv", index=False
    )


if __name__ == "__main__":
    main()
