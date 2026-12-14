#!/usr/bin/env python3
"""Compare saved Myriad pathway rankings on verified common cell and gene support."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import gseapy as gp
import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr, spearmanr
from population_inputs import add_population_args, population_source


RUNS = {
    ("scGPT", "No MMD"): "v13_regularise_34036",
    ("scGPT", "MMD 0.1"): "v13_regularise_34037",
    ("scGenePT", "No MMD"): "scGenePT_MMD_adamson_Nov02-001521_33999",
    ("scGenePT", "MMD 0.1"): "scGenePT_MMD_adamson_Nov02-051548_34000",
}
GMT_FILES = {
    "Hallmark": "h.all.v2026.1.Hs.symbols.gmt",
    "Reactome": "c2.cp.reactome.v2026.1.Hs.symbols.gmt",
}
SPLITS = ("train", "val", "test")
CONDITIONS = ("IR-24h", "IR-1week")
POPULATION = "population_training_control"
CELL_WEIGHTED = "population_cell_weighted"
MATCHED = "matched_saved_sources"
FIXED = "fixed_saved_sources"
GROUP_COLS = ["contrast", "condition", "family", "model"]
KEY = ["library", *GROUP_COLS]
SEED, PERMUTATIONS = 42, 500
MIN_SIZE, MAX_SIZE = 10, 500

HALLMARK = {
    "Interferon alpha": "HALLMARK_INTERFERON_ALPHA_RESPONSE",
    "Interferon gamma": "HALLMARK_INTERFERON_GAMMA_RESPONSE",
    "E2F targets": "HALLMARK_E2F_TARGETS",
    "G2/M checkpoint": "HALLMARK_G2M_CHECKPOINT",
}
REACTOME = {
    "Interferon signalling": "REACTOME_INTERFERON_SIGNALING",
    "Interferon alpha/beta signalling": "REACTOME_INTERFERON_ALPHA_BETA_SIGNALING",
    "Interferon gamma signalling": "REACTOME_INTERFERON_GAMMA_SIGNALING",
    "Cell cycle": "REACTOME_CELL_CYCLE",
    "Cell cycle checkpoints": "REACTOME_CELL_CYCLE_CHECKPOINTS",
    "Chromosome maintenance": "REACTOME_CHROMOSOME_MAINTENANCE",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_metadata(run, split):
    frame = pd.read_csv(run / f"{split}_metadata.csv")
    frame = frame.rename(columns={frame.columns[0]: "cell_id"})
    assert frame.cell_id.is_unique and frame.cell_id.notna().all()
    assert frame.split.eq(split).all()
    return frame


def native_genes(run):
    mask = np.load(run / "biological_gene_mask.npy", allow_pickle=False)
    names = np.asarray(json.loads((run / "gene_names.json").read_text()))
    assert mask.dtype == np.bool_ and mask.shape == names.shape
    return names, mask


def collapse_expression(matrix, names, mask, common):
    """Apply equal weights to repeated biological columns with each symbol."""
    symbol_indices = {}
    for index in np.flatnonzero(mask):
        symbol_indices.setdefault(names[index], []).append(index)
    first = [symbol_indices[gene][0] for gene in common]
    values = np.asarray(matrix[:, first], dtype=np.float64)
    for index, gene in enumerate(common):
        cols = symbol_indices[gene]
        if len(cols) > 1:
            values[:, index] = matrix[:, cols].mean(axis=1, dtype=np.float64)
    return values


def equal_sample_mean(matrix, samples):
    samples = np.asarray(samples)
    assert len(matrix) and len(matrix) == len(samples)
    return np.stack([matrix[samples == name].mean(axis=0) for name in sorted(set(samples))]).mean(axis=0)


def mean_over_rows(matrix, mask, metadata, sample_balanced=True):
    values = matrix[mask]
    if sample_balanced:
        return equal_sample_mean(values, metadata.Sample.to_numpy()[mask])
    return values.mean(axis=0)


def assign_target_indices(test_x, test_meta, truth, condition):
    """Link graph rows by exact native-scale vector equality within condition."""
    lookup = {}
    for index, vector in enumerate(test_x):
        key = (test_meta.condition.iat[index], vector.tobytes())
        lookup.setdefault(key, []).append(index)
    matches = [lookup.get((label, vector.tobytes()), []) for label, vector in zip(condition, truth)]
    ambiguous = sum(len(ids) > 1 for ids in matches)
    missing = sum(not ids for ids in matches)
    assert ambiguous == missing == 0, (ambiguous, missing)
    positions = np.fromiter((ids[0] for ids in matches), dtype=int, count=len(matches))
    assert np.array_equal(test_x[positions], truth)
    return positions


def unique_target_prediction(values, positions, meta):
    indices, counts = np.unique(positions, return_counts=True)
    assert np.array_equal(indices, np.flatnonzero(meta.condition.ne("ctrl")))
    pred = np.zeros((len(meta), values.shape[1]), dtype=np.float64)
    np.add.at(pred, positions, values)
    pred[indices] /= counts[:, None]
    pred[meta.condition.eq("ctrl")] = np.nan
    return pred, counts


def collect_rankings(inputs, out, replay=None):
    metas, features, input_manifest = {}, {}, {}
    predictions = {tag: population_source(run, replay) for tag, run in inputs.items()}
    for tag, run in inputs.items():
        metas[tag] = {split: read_metadata(run, split) for split in SPLITS}
        features[tag] = native_genes(run)
        ids = [set(metas[tag][split].cell_id) for split in SPLITS]
        assert all(not (ids[a] & ids[b]) for a, b in [(0, 1), (0, 2), (1, 2)])
        selection = json.loads((predictions[tag] / "checkpoint_selection.json").read_text())
        args = json.loads((run / "run_args.json").read_text())
        inputs_used = ["test_results.npz", "gene_names.json", "biological_gene_mask.npy",
                       "checkpoint_selection.json", "run_args.json"]
        inputs_used.extend(f"{split}_{suffix}" for split in SPLITS for suffix in ["metadata.csv", "expression.npy"])
        input_manifest[" / ".join(tag)] = {
            "run": run.name, "selection": selection, "mmd_weight": args["mmd_weight"],
            "file_sha256": {name: sha256((predictions[tag] if name in ("test_results.npz", "checkpoint_selection.json") else run) / name)
                            for name in inputs_used},
        }
    first_tag = next(iter(inputs))
    reference = metas[first_tag]
    identity_cols = ["cell_id", "Sample", "condition", "GBM_malig_subtypes"]
    for tag, split_frames in metas.items():
        for split, frame in split_frames.items():
            assert reference[split][identity_cols].equals(frame[identity_cols]), (tag, split)
    common = sorted(set.intersection(*(set(names[mask]) for names, mask in features.values())))
    pd.DataFrame({"gene": common}).to_csv(out / "common_gene_universe.csv", index=False)

    test_meta, train_meta = reference["test"], reference["train"]
    native_test = {}
    cohort_audit = []
    for split in SPLITS:
        reference_expression = None
        for tag, run in inputs.items():
            matrix = np.load(run / f"{split}_expression.npy", mmap_mode="r", allow_pickle=False)
            names, mask = features[tag]
            assert matrix.shape == (len(reference[split]), len(names))
            if split == "test":
                native_test[tag] = matrix
            common_expression = collapse_expression(matrix, names, mask, common)
            if reference_expression is None:
                reference_expression = common_expression
            max_diff = np.abs(common_expression - reference_expression).max()
            assert max_diff == 0, (tag, split, max_diff)
            for condition, frame in reference[split].groupby("condition", sort=True):
                cohort_audit.append({
                    "family": tag[0], "model": tag[1], "split": split, "condition": condition,
                    "cells": len(frame), "mice": frame.Sample.nunique(),
                    "cell_order_exact": True, "native_biological_columns": int(mask.sum()),
                    "native_unique_symbols": len(set(names[mask])), "shared_symbols": len(common),
                    "max_abs_shared_truth_difference": max_diff,
                })
        if split == "train":
            train_refs = {
                "cell": mean_over_rows(reference_expression, train_meta.condition.eq("ctrl"), train_meta, False),
                "sample": mean_over_rows(reference_expression, train_meta.condition.eq("ctrl"), train_meta),
            }
        elif split == "test":
            observed = reference_expression
    pd.DataFrame(cohort_audit).to_csv(out / "cohort_audit.csv", index=False)

    contrasts, counts, targets, source_audit, fixed_members = [], [], [], [], []
    test_ctrl = test_meta.condition.eq("ctrl")
    test_ctrl_mean = mean_over_rows(observed, test_ctrl, test_meta)
    observed_matched = {
        condition: mean_over_rows(observed, test_meta.condition.eq(condition), test_meta) - test_ctrl_mean
        for condition in CONDITIONS
    }

    def add_ranking(contrast, condition, family, model, values, n_cells, n_mice, aggregation):
        assert np.isfinite(values).all()
        contrasts.append(pd.DataFrame({
            "contrast": contrast, "condition": condition, "family": family, "model": model,
            "gene": common, "score": values,
        }))
        counts.append({
            "contrast": contrast, "condition": condition, "family": family, "model": model,
            "n_cells": n_cells, "n_mice": n_mice, "aggregation": aggregation,
        })

    for condition in CONDITIONS:
        rows = test_meta.condition.eq(condition)
        n_cells, n_mice = int(rows.sum()), test_meta[rows].Sample.nunique()
        for contrast, balance in [(POPULATION, True), (CELL_WEIGHTED, False)]:
            delta = mean_over_rows(observed, rows, test_meta, balance) - train_refs["sample" if balance else "cell"]
            add_ranking(contrast, condition, "Shared", "Observed", delta, n_cells, n_mice,
                        "treated test mean minus observed training control mean")
        for contrast in [MATCHED, FIXED]:
            add_ranking(contrast, condition, "Shared", "Observed", observed_matched[condition], n_cells, n_mice,
                        "equal-mouse observed treated test mean minus equal-mouse observed test control mean")

    first_alignment = {}
    for tag, run in inputs.items():
        family, model = tag
        names, mask = features[tag]
        meta = metas[tag]["test"]
        with np.load(predictions[tag] / "test_results.npz", allow_pickle=False) as export:
            condition = export["pert_cat"]
            truth = export["truth"]
            assert condition.ndim == 1 and len(condition) == len(truth)
            prediction = collapse_expression(export["pred"], names, mask, common)
            assert prediction.shape == (len(truth), len(common)) and np.isfinite(prediction).all()

            if family == "scGenePT":
                positions = assign_target_indices(native_test[tag], meta, truth, condition)
                cell_prediction, repeat_count = unique_target_prediction(prediction, positions, meta)
                expected_repeats = json.loads((run / "run_args.json").read_text())["graph_num_samples"]
                assert np.all(repeat_count == expected_repeats)
                alignment = {"positions": positions, "condition": condition}
                link = "unique exact condition + native truth vector; predictions averaged per target"
            else:
                positions = np.arange(len(meta))
                assert np.array_equal(export["row_id"], meta.row_id)
                assert np.array_equal(export["source_row_id"], meta.source_row_id)
                assert np.array_equal(condition, meta.condition)
                assert np.array_equal(truth, native_test[tag])
                cell_prediction = prediction
                alignment = {"positions": positions, "condition": condition, "source_row_id": export["source_row_id"]}
                link = "saved row_id"
        if family in first_alignment:
            for name, value in alignment.items():
                assert np.array_equal(value, first_alignment[family][name]), (tag, name)
        else:
            first_alignment[family] = alignment

        for condition_label in CONDITIONS:
            rows = meta.condition.eq(condition_label)
            n_cells, n_mice = int(rows.sum()), meta[rows].Sample.nunique()
            n_export_rows = int(np.sum(condition == condition_label))
            targets.append({
                "family": family, "model": model, "condition": condition_label,
                "export_rows": n_export_rows, "unique_targets": n_cells, "target_mice": n_mice,
                "predictions_per_target": n_export_rows / n_cells, "verified_target_link": link,
                "verified_source_link": family == "scGPT",
                "saved_control_prediction": family == "scGPT",
            })
            for contrast, balance in [(POPULATION, True), (CELL_WEIGHTED, False)]:
                delta = mean_over_rows(cell_prediction, rows, meta, balance) - train_refs["sample" if balance else "cell"]
                weighting = "equal target mouse weight" if balance else "equal target cell weight"
                add_ranking(contrast, condition_label, family, model, delta, n_cells, n_mice,
                            f"predicted treated population minus observed training controls; {weighting}")
        if family != "scGPT":
            continue

        source_row_id = alignment["source_row_id"]
        index = pd.Series(np.arange(len(meta)), index=meta.row_id)
        source_positions = index.loc[source_row_id].to_numpy()
        assert meta.condition.iloc[source_positions].eq("ctrl").all()
        assert np.array_equal(meta.cell_id.to_numpy()[source_positions], meta.source_cell_id)
        assert np.array_equal(source_positions[test_ctrl], np.flatnonzero(test_ctrl))
        by_condition = {}
        for condition_label in CONDITIONS:
            rows = np.flatnonzero(meta.condition.eq(condition_label))
            ids, inverse, repeat_count = np.unique(source_positions[rows], return_inverse=True, return_counts=True)
            diffs = prediction[rows] - prediction[source_positions[rows]]
            averaged = np.zeros((len(ids), len(common)), dtype=np.float64)
            np.add.at(averaged, inverse, diffs)
            averaged /= repeat_count[:, None]
            labels = meta.Sample.iloc[ids].to_numpy()
            by_condition[condition_label] = pd.DataFrame(averaged, index=ids)
            max_repeated_difference = np.abs(diffs - averaged[inverse]).max()
            for mouse in sorted(set(labels)):
                source_audit.append({
                    "family": family, "model": model, "contrast": MATCHED, "condition": condition_label,
                    "source_mouse": mouse, "n_unique_sources": int(np.sum(labels == mouse)),
                    "n_prediction_rows": int(np.sum(repeat_count[labels == mouse])),
                    "max_abs_repeated_source_delta_error": max_repeated_difference,
                })
            add_ranking(MATCHED, condition_label, family, model,
                        equal_sample_mean(averaged, labels), len(ids), len(set(labels)),
                        "same-input irradiation prediction minus control prediction; repeats averaged; equal source mouse weight")

        common_ids = sorted(set.intersection(*(set(v.index) for v in by_condition.values())))
        labels = meta.Sample.iloc[common_ids].to_numpy()
        assert len(set(labels)) == test_meta[test_ctrl].Sample.nunique()
        for condition_label, averaged in by_condition.items():
            for mouse in sorted(set(labels)):
                source_audit.append({
                    "family": family, "model": model, "contrast": FIXED, "condition": condition_label,
                    "source_mouse": mouse, "n_unique_sources": int(np.sum(labels == mouse)),
                    "n_prediction_rows": int(np.sum(labels == mouse)),
                    "max_abs_repeated_source_delta_error": np.nan,
                })
            add_ranking(FIXED, condition_label, family, model,
                        equal_sample_mean(averaged.loc[common_ids].to_numpy(), labels), len(common_ids), len(set(labels)),
                        "same saved control inputs available at both time points and in both scGPT arms; equal source mouse weight")
        if not fixed_members:
            fixed_members = meta.iloc[common_ids][["cell_id", "row_id", "Sample"]].to_dict("records")

    rankings = pd.concat(contrasts, ignore_index=True)
    assert not rankings.duplicated([*GROUP_COLS, "gene"]).any()
    rankings.to_csv(out / "gene_delta_rankings.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "contrast_provenance.csv", index=False)
    pd.DataFrame(targets).to_csv(out / "target_alignment.csv", index=False)
    pd.DataFrame(source_audit).to_csv(out / "scgpt_source_audit.csv", index=False)
    pd.DataFrame(fixed_members).to_csv(out / "scgpt_fixed_source_members.csv", index=False)
    return rankings, common, input_manifest


def read_gene_sets(gmt_dir, common, out):
    records, combined = [], {}
    universe = set(common)
    for database, filename in GMT_FILES.items():
        for line in (gmt_dir / filename).read_text().splitlines():
            pathway, _, *genes = line.split("\t")
            members = set(genes)
            overlap = sorted(members & universe)
            term = f"{database}::{pathway}"
            retained = MIN_SIZE <= len(overlap) <= MAX_SIZE
            if retained:
                combined[term] = overlap
            records.append({
                "database": database, "term": term, "pathway": pathway,
                "original_size": len(members), "overlap_size": len(overlap),
                "coverage_fraction": len(overlap) / len(members), "retained": retained,
                "overlap_genes": ";".join(overlap),
            })
    pd.DataFrame(records).to_csv(out / "gene_set_coverage.csv", index=False)
    return {
        "Hallmark+Reactome": combined,
        "Reactome": {term: genes for term, genes in combined.items() if term.startswith("Reactome::")},
    }


def run_gsea(rankings, libraries, out):
    frames, cache = [], {}
    for tags, frame in rankings.groupby(GROUP_COLS, sort=True):
        ranked = frame[["gene", "score"]].sort_values(["score", "gene"], ascending=[False, True]).reset_index(drop=True)
        # Retain the prior deterministic rank tie-break and its scale.
        ranked.score += np.linspace(1.0, 0.0, len(ranked), endpoint=False) * max(1.0, ranked.score.abs().max()) * 1e-12
        rank_key = (tuple(ranked.gene), ranked.score.to_numpy().tobytes())
        for library, sets in libraries.items():
            if (library, rank_key) not in cache:
                print(f"GSEA {library} | {' / '.join(tags)} | {len(sets)} sets", flush=True)
                result = gp.prerank(
                    rnk=ranked, gene_sets=sets, min_size=MIN_SIZE, max_size=MAX_SIZE,
                    permutation_num=PERMUTATIONS, weight=1.0, ascending=False, outdir=None,
                    seed=SEED, threads=4, verbose=False, no_plot=True,
                ).res2d.rename(columns={
                    "Term": "term", "ES": "es", "NES": "nes", "NOM p-val": "nominal_p",
                    "FDR q-val": "gsea_fdr", "FWER p-val": "fwer_p", "Lead_genes": "leading_edge_genes",
                    "Tag %": "tag_fraction", "Gene %": "gene_fraction",
                })
                assert set(result.term) == set(sets)
                for col in ["es", "nes", "nominal_p", "gsea_fdr", "fwer_p"]:
                    result[col] = pd.to_numeric(result[col])
                cache[library, rank_key] = result
            result = cache[library, rank_key].copy()
            result["library"] = library
            for col, tag in zip(GROUP_COLS, tags):
                result[col] = tag
            result["database"], result["pathway"] = result.term.str.split("::", n=1, expand=True).to_numpy().T
            frames.append(result.drop(columns=["Name"]))
    gsea = pd.concat(frames, ignore_index=True)
    assert not gsea.duplicated([*KEY, "term"]).any()
    gsea.to_csv(out / "gsea_results.csv", index=False)
    return gsea


def leading_edge_set(value):
    return set(str(value).split(";")) if pd.notna(value) and value else set()


def summarise(gsea, rankings, out):
    row_tables, summary = [], []
    cols = ["term", "nes", "gsea_fdr", "leading_edge_genes"]
    for (library, contrast, condition), frame in gsea.groupby(["library", "contrast", "condition"], sort=True):
        observed = frame.loc[frame.model.eq("Observed"), cols]
        for (family, model), prediction in frame.loc[frame.model.ne("Observed")].groupby(["family", "model"]):
            data = prediction.merge(observed, on="term", suffixes=("_predicted", "_observed"), validate="one_to_one")
            assert len(data) == len(observed) == len(prediction)
            data["sign_concordant"] = np.sign(data.nes_predicted) == np.sign(data.nes_observed)
            data["abs_nes_error"] = np.abs(data.nes_predicted - data.nes_observed)
            observed_edges = data.leading_edge_genes_observed.map(leading_edge_set)
            predicted_edges = data.leading_edge_genes_predicted.map(leading_edge_set)
            shared = [a & b for a, b in zip(observed_edges, predicted_edges)]
            union = [a | b for a, b in zip(observed_edges, predicted_edges)]
            data["shared_leading_edge_genes"] = [";".join(sorted(genes)) for genes in shared]
            data["leading_edge_jaccard"] = [len(a) / len(b) if b else np.nan for a, b in zip(shared, union)]
            data["observed_fdr_lt_005"] = data.gsea_fdr_observed < .05
            data["predicted_fdr_lt_005"] = data.gsea_fdr_predicted < .05
            row_tables.append(data)
            subsets = {"all": data, **{db: sub for db, sub in data.groupby("database")}}
            for database, sub in subsets.items():
                same_sig = sub.observed_fdr_lt_005 & sub.predicted_fdr_lt_005
                summary.append({
                    "library": library, "contrast": contrast, "condition": condition, "family": family,
                    "model": model, "database": database, "n_pathways": len(sub),
                    "pearson_nes": pearsonr(sub.nes_observed, sub.nes_predicted).statistic,
                    "spearman_nes": spearmanr(sub.nes_observed, sub.nes_predicted).statistic,
                    "sign_concordance": sub.sign_concordant.mean(),
                    "mean_absolute_nes_error": sub.abs_nes_error.mean(),
                    "observed_fdr_lt_005": int(sub.observed_fdr_lt_005.sum()),
                    "predicted_fdr_lt_005": int(sub.predicted_fdr_lt_005.sum()),
                    "both_fdr_lt_005": int(same_sig.sum()),
                    "both_fdr_lt_005_same_sign": int((same_sig & sub.sign_concordant).sum()),
                    "mean_leading_edge_jaccard": sub.leading_edge_jaccard.mean(),
                })
    comparisons = pd.concat(row_tables, ignore_index=True)
    comparisons.to_csv(out / "pathway_recovery.csv", index=False)
    metrics = pd.DataFrame(summary)
    metrics.to_csv(out / "pathway_recovery_metrics.csv", index=False)

    display_names = {pathway: title for title, pathway in {**HALLMARK, **REACTOME}.items()}
    focus = gsea[gsea.pathway.isin(display_names)].copy()
    focus["pathway_display"] = focus.pathway.map(display_names)
    focus.to_csv(out / "focus_pathways.csv", index=False)
    focus_recovery = comparisons[comparisons.pathway.isin(display_names)].copy()
    focus_recovery["pathway_display"] = focus_recovery.pathway.map(display_names)
    focus_recovery.to_csv(out / "focus_pathway_recovery.csv", index=False)

    # Use observed leading edges only to select focused gene panels.
    panels = []
    for (contrast, condition), frame in rankings.groupby(["contrast", "condition"]):
        observed_scores = frame[frame.model.eq("Observed")].set_index("gene").score
        focus_obs = focus.query("library == 'Hallmark+Reactome' and model == 'Observed' and database == 'Hallmark'")
        for theme, terms, direction in [
            ("Interferon", ["Interferon alpha", "Interferon gamma"], 1),
            ("Cell cycle", ["E2F targets", "G2/M checkpoint"], -1),
        ]:
            selection_condition = "IR-1week"
            base = focus_obs.loc[focus_obs.contrast.eq(contrast)
                                 & focus_obs.condition.eq(selection_condition)
                                 & focus_obs.pathway_display.isin(terms)]
            universe = set().union(*(leading_edge_set(x) for x in base.leading_edge_genes))
            selection_scores = rankings.loc[
                rankings.contrast.eq(contrast) & rankings.condition.eq(selection_condition) & rankings.model.eq("Observed")
            ].set_index("gene").score
            candidates = selection_scores.loc[sorted(universe)]
            selected = (direction * candidates).sort_values(ascending=False, kind="stable").head(24).index
            for (family, model), group in frame.groupby(["family", "model"]):
                scores = group.set_index("gene").score
                row = pd.DataFrame({
                    "contrast": contrast, "condition": condition, "theme": theme, "family": family, "model": model,
                    "gene": selected, "selection_condition": selection_condition,
                    "observed_delta": observed_scores.loc[selected].to_numpy(), "score": scores.loc[selected].to_numpy(),
                })
                row["direction_concordant"] = np.sign(row.observed_delta) == np.sign(row.score)
                panels.append(row)
    panel = pd.concat(panels, ignore_index=True)
    panel.to_csv(out / "focused_gene_effects.csv", index=False)
    panel_summary = []
    for labels, sub in panel.groupby(["contrast", "condition", "theme", "family", "model"]):
        panel_summary.append({
            **dict(zip(["contrast", "condition", "theme", "family", "model"], labels)),
            "n_genes": len(sub), "n_concordant": int(sub.direction_concordant.sum()),
            "pearson_delta": pearsonr(sub.observed_delta, sub.score).statistic,
            "mean_abs_model_to_observed": sub.score.abs().mean() / sub.observed_delta.abs().mean(),
        })
    pd.DataFrame(panel_summary).to_csv(out / "focused_gene_summary.csv", index=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--gmt-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    add_population_args(parser)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = {tag: args.input_dir / name for tag, name in RUNS.items()}
    rankings, common, input_manifest = collect_rankings(inputs, args.out, args.scgenept_mmd_export)
    print(f"Verified and wrote {len(rankings):,} gene rank rows across {len(common):,} common symbols.", flush=True)
    libraries = read_gene_sets(args.gmt_dir, common, args.out)
    metrics = summarise(run_gsea(rankings, libraries, args.out), rankings, args.out)
    manifest = {
        "inputs": input_manifest,
        "script_sha256": sha256(Path(__file__)),
        "gmt_sha256": {db: sha256(args.gmt_dir / name) for db, name in GMT_FILES.items()},
        "common_symbols": len(common), "symbol_duplicate_policy": "arithmetic mean of biological columns with the same symbol",
        "cohort_identity": "Exact rowwise cell ID, condition, sample and subtype across all four split exports; exact expression equality on the shared symbols.",
        "library_counts": {library: len(sets) for library, sets in libraries.items()},
        "gsea": {"seed": SEED, "permutations": PERMUTATIONS, "min_overlap": MIN_SIZE,
                 "max_overlap": MAX_SIZE, "weight": 1.0, "fdr": "GSEApy pooled null within each library and ranking"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "gseapy": gp.__version__},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(metrics.query("database == 'all' and library == 'Hallmark+Reactome'").to_string(index=False))


if __name__ == "__main__":
    main()
