"""Write mouse-level expression and attention views for the Myriad cohorts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FOCUS_MODULES = {
    "Interferon and PD-L1": ("IRF1", "STAT2", "CXCL10", "ISG15", "CD274", "IFIT2", "DDX60"),
    "Cell cycle": ("MKI67", "TOP2A", "CENPF", "UBE2C"),
    "MES and AP-1": ("CD44", "CEBPB", "FOSL2", "FOS", "JUNB", "JUN"),
    "NPC markers": ("SOX11", "DCX"),
}
CONDITIONS = ("ctrl", "IR-24h", "IR-1week")
EXPRESSION_COMPARISONS = (("IR-24h", "ctrl"), ("IR-1week", "ctrl"), ("IR-1week", "IR-24h"))
MODEL_LABELS = {
    "scgpt_mmd": "scGPT, weight 0.1",
    "scgenept_mmd": "scGenePT, weight 0.1",
    "observed": "Observed RNA",
}


def _focus_columns(common):
    """Use the same orthologue feature positions across runs, keeping coverage auditable."""
    genes = common["gene"].astype(str).to_numpy()
    positions, coverage = {}, []
    for module, members in FOCUS_MODULES.items():
        for gene in members:
            columns = np.flatnonzero(genes == gene)
            coverage.append({
                "module": module, "gene": gene, "n_common_features": len(columns),
                "status": "represented" if len(columns) else "outside common feature axis",
            })
            if len(columns):
                positions[gene] = columns
    return positions, pd.DataFrame(coverage)


def _panel_matrix(values, positions):
    """Average duplicate orthologue positions for expression reporting only."""
    return np.column_stack([values[:, columns].mean(axis=1, dtype=np.float64)
                            for columns in positions.values()])


def _meta(run):
    required = ["cell_id", "Sample", "condition", "cell_type"]
    meta = run.metadata[required].reset_index(drop=True).copy()
    if meta[["cell_id", "Sample", "condition"]].isna().any().any() or not meta.cell_id.is_unique:
        raise ValueError(f"{run.key} requires unique nucleus IDs and complete condition and mouse labels")
    if not set(meta.condition).issubset(CONDITIONS):
        raise ValueError(f"{run.key} contains unexpected condition labels")
    meta["cell_type"] = meta.cell_type.fillna("unknown").astype(str)
    if meta.cell_type.eq("all").any():
        raise ValueError(f"{run.key} contains the reserved cell type 'all'")
    return meta


def _mouse_groups(metadata, flags_or_labels):
    groups = metadata[["Sample", "cell_type"]].assign(condition=flags_or_labels)
    for grouping in (["condition", "Sample"], ["condition", "Sample", "cell_type"]):
        for group_key, indices in groups.groupby(grouping, observed=True, sort=False).indices.items():
            condition, mouse = group_key[:2]
            cell_type = group_key[2] if len(group_key) == 3 else "all"
            yield condition, mouse, cell_type, indices


def _mouse_expression(model, flags_or_labels, values, metadata, genes, *, predicted):
    """Report observed or matched-prediction expression at mouse level."""
    if values.shape != (len(metadata), len(genes)) or len(flags_or_labels) != len(metadata):
        raise ValueError("Panel observations and metadata have different dimensions")
    if not np.isfinite(values).all():
        raise ValueError(f"{model} panel expression contains non-finite values")
    frequency_name = "negative_fraction" if predicted else "detected_fraction"
    rows = []
    for condition, mouse, cell_type, indices in _mouse_groups(metadata, flags_or_labels):
        block = values[indices]
        frequency = (block < 0).mean(axis=0) if predicted else (block > 0).mean(axis=0)
        for gene, mean, fraction in zip(genes, block.mean(axis=0), frequency):
            rows.append({
                "model": model, "condition": condition, "Sample": mouse, "cell_type": cell_type,
                "gene": gene, "n_cells": len(indices), "mean_expression": mean, frequency_name: fraction,
            })
    return pd.DataFrame(rows)


def _observed_coexpression(metadata, values, genes):
    """Descriptive within-mouse Pearson correlations of processed expression."""
    fields = ["condition", "Sample", "cell_type", "query_gene", "key_gene", "n_cells", "pearson_r"]
    records = []
    for condition, mouse, state, indices in _mouse_groups(metadata, metadata.condition.to_numpy()):
        correlations = np.full((len(genes), len(genes)), np.nan)
        if len(indices) >= 3:
            block = values[indices]
            centered = block - block.mean(axis=0, keepdims=True)
            norm = np.linalg.norm(centered, axis=0)
            denominator = np.outer(norm, norm)
            np.divide(centered.T @ centered, denominator, out=correlations, where=denominator > 0)
        for query, query_gene in enumerate(genes):
            for key, key_gene in enumerate(genes):
                if query != key:
                    records.append((condition, mouse, state, query_gene, key_gene,
                                    len(indices), correlations[query, key]))
    per_mouse = pd.DataFrame.from_records(records, columns=fields)
    groups = ["condition", "cell_type", "query_gene", "key_gene"]
    summary = per_mouse.groupby(groups, observed=True, as_index=False).agg(
        mean_pearson_r=("pearson_r", "mean"), mice_with_estimate=("pearson_r", "count"),
        mice_with_nuclei=("Sample", "nunique"),
    )
    return per_mouse, summary


def _state_composition(meta):
    by_mouse = meta.groupby(["condition", "Sample", "cell_type"], observed=True).size().unstack(fill_value=0)
    per_mouse = by_mouse.stack().rename("n_cells").reset_index()
    per_mouse["n_total_mouse"] = per_mouse.groupby(["condition", "Sample"]).n_cells.transform("sum")
    per_mouse["fraction"] = per_mouse.n_cells / per_mouse.n_total_mouse
    equal_mouse = per_mouse.groupby(["condition", "cell_type"], observed=True, as_index=False).agg(
        mean_fraction=("fraction", "mean"), n_mice=("Sample", "nunique"),
        n_mice_with_state=("n_cells", lambda cells: int((cells > 0).sum())), n_cells_total=("n_cells", "sum"),
    )
    return per_mouse, equal_mouse


def _contrast_tables(observed, predicted):
    """Keep the unpaired measured comparisons distinct from matched source nuclei."""
    rows, matched_mice = [], []
    measured = observed.groupby(["condition", "cell_type", "gene"], observed=True, as_index=False).agg(
        mean=("mean_expression", "mean"), n_mice=("Sample", "nunique"), n_cells=("n_cells", "sum"),
    )
    for target, baseline in EXPRESSION_COMPARISONS:
        # Groups in the measured comparison consist of different mice.
        fields = ["cell_type", "gene", "mean", "n_mice", "n_cells"]
        observed_pair = measured.loc[measured.condition.eq(target), fields].merge(
            measured.loc[measured.condition.eq(baseline), fields],
            on=["cell_type", "gene"], suffixes=("_target", "_baseline"), how="outer", validate="one_to_one",
        )
        observed_pair["effect"] = observed_pair["mean_target"] - observed_pair["mean_baseline"]
        rows.append(observed_pair.assign(
            model="observed", comparison="observed_unpaired_equal_mouse",
            baseline=baseline, condition=target,
        ))

        identity = ["model", "Sample", "cell_type", "gene"]
        fields = [*identity, "mean_expression", "n_cells"]
        pair = predicted.loc[predicted.condition.eq(target), fields].merge(
            predicted.loc[predicted.condition.eq(baseline), fields],
            on=identity, suffixes=("_target", "_baseline"), validate="one_to_one",
        )
        if not pair.n_cells_target.eq(pair.n_cells_baseline).all():
            raise ValueError("Matched predictions use different numbers of nuclei across flags")
        pair["effect"] = pair.mean_expression_target - pair.mean_expression_baseline
        matched_mice.append(pair.assign(baseline=baseline, condition=target).rename(
            columns={"n_cells_target": "n_cells", "mean_expression_target": "mean_target",
                     "mean_expression_baseline": "mean_baseline"},
        ).drop(columns="n_cells_baseline"))
        model_results = pair.groupby(["model", "cell_type", "gene"], observed=True, as_index=False).agg(
            effect=("effect", "mean"), mean_target=("mean_expression_target", "mean"),
            mean_baseline=("mean_expression_baseline", "mean"),
            n_mice_target=("Sample", "nunique"), n_cells_target=("n_cells_target", "sum"),
            n_cells_baseline=("n_cells_baseline", "sum"),
        )
        model_results["n_mice_baseline"] = model_results["n_mice_target"]
        rows.append(model_results.assign(
            comparison="matched_control_flag_equal_mouse", baseline=baseline, condition=target,
        ))
    contrasts = pd.concat(rows, ignore_index=True)
    return contrasts, pd.concat(matched_mice, ignore_index=True)


def _load_tables(output, run_keys, filename, required):
    tables = []
    for key in run_keys:
        path = output / key / filename
        if path.is_file():
            table = pd.read_csv(path)
            missing = set(required) - set(table)
            if missing:
                raise ValueError(f"{path} needs columns {sorted(missing)}")
            tables.append(table.assign(model=key))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _annotate_tf_evidence(edges, path):
    """Attach independent candidate evidence for key TF and query target pairs."""
    evidence = pd.read_csv(path, dtype=str)
    if not {"tf", "target"}.issubset(evidence):
        raise ValueError("Independent TF evidence CSV needs 'tf' and 'target' columns")
    if evidence[["tf", "target"]].isna().any().any():
        raise ValueError("Independent TF evidence contains missing TF or target symbols")
    evidence["tf"] = evidence.tf.str.strip()
    evidence["target"] = evidence.target.str.strip()
    if evidence.tf.eq("").any() or evidence.target.eq("").any():
        raise ValueError("Independent TF evidence contains empty TF or target symbols")
    # Preserve all evidence per pair while keeping one row per attention edge.
    info_columns = [column for column in evidence if column not in {"tf", "target"}]
    evidence["records"] = evidence.apply(
        lambda row: " | ".join(f"{column}={row[column]}" for column in info_columns if pd.notna(row[column])),
        axis=1,
    ) if info_columns else ""
    evidence = evidence.groupby(["tf", "target"], as_index=False).agg(
        reference_records=("records", "size"),
        reference_details=("records", lambda values: " || ".join(dict.fromkeys(value for value in values if value))),
    )
    merged = edges.merge(
        evidence, how="left", left_on=["key_gene", "query_gene"], right_on=["tf", "target"],
        validate="many_to_one",
    ).drop(columns=["tf", "target"])
    merged["reference_records"] = merged.reference_records.fillna(0).astype(int)
    return merged


def _summarise_module_deltas(modules):
    """Average within-mouse delta estimates and count sign agreement."""
    fields = ["model", "layer", "contrast", "cell_type", "query_module", "key_module"]
    summary = modules.groupby(fields, as_index=False, observed=True).agg(
        mean_delta=("delta", "mean"), n_mice=("Sample", "nunique"),
        total_nuclei=("n_cells", "sum"), min_nuclei_per_mouse=("n_cells", "min"),
        mice_positive=("delta", lambda deltas: int((deltas > 0).sum())),
        mice_negative=("delta", lambda deltas: int((deltas < 0).sum())),
    )
    return summary


def _label(model):
    return MODEL_LABELS.get(model, model)


def _add_scale(fig, axes, image, label):
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.78, pad=0.02)
    colorbar.set_label(label)


def _plot_expression(output, contrasts, genes, run_keys):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    effects = contrasts.loc[contrasts.cell_type.eq("all")]
    models = ["observed", *run_keys]
    matrix_list = []
    for target, baseline in EXPRESSION_COMPARISONS:
        subset = effects[effects.condition.eq(target) & effects.baseline.eq(baseline)]
        matrix = subset.pivot(index="model", columns="gene", values="effect").reindex(index=models, columns=genes)
        matrix_list.append(matrix.to_numpy())
    finite = np.concatenate([matrix[np.isfinite(matrix)] for matrix in matrix_list])
    if not len(finite):
        return
    maximum = max(float(np.max(np.abs(finite))), 1e-12)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#e7e7e7")
    fig, axes = plt.subplots(
        len(matrix_list), 1, squeeze=False, figsize=(max(10, len(genes) * 0.48), 8),
        sharex=True, layout="constrained",
    )
    for index, (axis, matrix, (target, baseline)) in enumerate(zip(axes[:, 0], matrix_list, EXPRESSION_COMPARISONS)):
        image = axis.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap=cmap, vmin=-maximum, vmax=maximum)
        axis.set_yticks(range(len(models)), labels=[_label(model) for model in models], fontsize=8)
        axis.set_title(f"{target} minus {baseline}", fontsize=10, loc="left")
        if index == len(matrix_list) - 1:
            axis.set_xticks(range(len(genes)), labels=genes, rotation=65, ha="right", fontsize=8)
    _add_scale(fig, axes, image, "Change in processed expression")
    fig.suptitle("Measured mouse contrasts and model changes on the same control nuclei")
    fig.savefig(output / "focus_expression.pdf")
    plt.close(fig)


def _plot_attention(output, edges, genes, run_keys):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    contrasts = edges.contrast.drop_duplicates().tolist()
    layers = sorted(edges.layer.unique())
    models = [key for key in run_keys if key in set(edges.model)]
    finite = edges.delta[np.isfinite(edges.delta)].to_numpy()
    if not len(models) or not len(contrasts) or not len(finite):
        return
    maximum = max(float(np.max(np.abs(finite))), 1e-12)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#e7e7e7")
    with PdfPages(output / "focus_attention.pdf") as pdf:
        for layer in layers:
            fig, axes = plt.subplots(
                len(models), len(contrasts), squeeze=False,
                figsize=(3.8 * len(contrasts) + 1.5, 3.7 * len(models) + 1.2),
                layout="constrained",
            )
            for row, model in enumerate(models):
                for col, contrast in enumerate(contrasts):
                    axis = axes[row, col]
                    subset = edges[edges.layer.eq(layer) & edges.model.eq(model) & edges.contrast.eq(contrast)]
                    matrix = subset.pivot_table(index="query_gene", columns="key_gene",
                                                values="delta", aggfunc="mean")
                    matrix = matrix.reindex(index=genes, columns=genes).to_numpy()
                    image = axis.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-maximum, vmax=maximum)
                    axis.set_yticks(range(len(genes)), labels=genes if col == 0 else [], fontsize=6)
                    axis.set_xticks(range(len(genes)), labels=genes if row == len(models) - 1 else [],
                                    rotation=65, ha="right", fontsize=6)
                    if col == 0:
                        axis.set_ylabel(_label(model), fontsize=9)
                    if row == 0:
                        axis.set_title(str(contrast), fontsize=9)
            _add_scale(fig, axes, image, "Change in attention weight")
            fig.suptitle(f"Focus genes, transformer layer {layer}")
            fig.supxlabel("Key gene")
            fig.supylabel("Query gene")
            pdf.savefig(fig)
            plt.close(fig)


def write_report(output: Path, runs: list, common: pd.DataFrame,
                 predictions: dict[str, np.ndarray], selected_ids: list[str], split: str,
                 *, tf_evidence: Path | None = None):
    """Compare observed mouse-level expression to matched-flag prediction and attention."""
    if not runs or not len(selected_ids) or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Reporting requires runs and a nonempty list of unique control nuclei")
    output.mkdir(parents=True, exist_ok=True)
    positions, coverage = _focus_columns(common)
    coverage.to_csv(output / "focus_gene_coverage.csv", index=False)
    if not positions:
        raise ValueError("No focus gene is represented on the shared feature axis")
    panel_genes = tuple(positions)
    focus_columns = np.concatenate(list(positions.values()))
    panel_positions = {}
    offset = 0
    for gene, columns in positions.items():
        panel_positions[gene] = np.arange(offset, offset + len(columns))
        offset += len(columns)

    reference = runs[0]
    observed_meta = _meta(reference)
    observed_columns = common[f"{reference.key}_export_column"].to_numpy(dtype=np.intp)[focus_columns]
    observed_values = _panel_matrix(reference.expression[:, observed_columns], panel_positions)
    observed = _mouse_expression("observed", observed_meta.condition.to_numpy(), observed_values,
                                 observed_meta, panel_genes, predicted=False).assign(split=split)
    observed.to_csv(output / "observed_expression_by_mouse.csv", index=False)
    coexpression, coexpression_summary = _observed_coexpression(observed_meta, observed_values, panel_genes)
    coexpression.assign(split=split).to_csv(output / "observed_focus_coexpression_by_mouse.csv", index=False)
    coexpression_summary.assign(split=split).to_csv(output / "observed_focus_coexpression.csv", index=False)
    counts, state_fractions = _state_composition(observed_meta)
    counts.assign(split=split).to_csv(output / "observed_state_composition.csv", index=False)
    state_fractions.assign(split=split).to_csv(output / "equal_mouse_state_composition.csv", index=False)

    expected_shape = (len(CONDITIONS), len(selected_ids), len(common))
    predicted_rows = []
    reference_selected = observed_meta.set_index("cell_id").loc[selected_ids].reset_index()
    for run in runs:
        values = predictions[run.key]
        if values.shape != expected_shape:
            raise ValueError(f"{run.key} prediction dimensions {values.shape} differ from {expected_shape}")
        selected = _meta(run).set_index("cell_id").loc[selected_ids].reset_index()
        if not selected.equals(reference_selected) or not selected.condition.eq("ctrl").all():
            raise ValueError(f"{run.key} has different matched control nucleus metadata")
        for index, flag in enumerate(CONDITIONS):
            panel = _panel_matrix(values[index][:, focus_columns], panel_positions)
            predicted_rows.append(_mouse_expression(
                run.key, np.repeat(flag, len(selected)), panel, selected, panel_genes, predicted=True,
            ))
    predicted = pd.concat(predicted_rows, ignore_index=True).assign(split=split)
    predicted.to_csv(output / "predicted_expression_by_mouse.csv", index=False)
    contrasts, matched_mice = _contrast_tables(observed, predicted)
    matched_mice.assign(split=split).to_csv(output / "matched_expression_delta_by_mouse.csv", index=False)
    contrasts.assign(split=split).to_csv(output / "expression_contrasts.csv", index=False)

    keys = [run.key for run in runs]
    _plot_expression(output, contrasts, panel_genes, keys)
    edges = _load_tables(
        output, keys, "focus_edges.csv",
        {"layer", "contrast", "query_gene", "key_gene", "delta", "mice_agree", "n_mice"},
    )
    if not edges.empty:
        if tf_evidence is not None:
            edges = _annotate_tf_evidence(edges, tf_evidence)
        edges.to_csv(output / "focus_edge_comparison.csv", index=False)
        plot_edges = edges
        if "cell_type" in plot_edges:
            plot_edges = plot_edges.loc[plot_edges.cell_type.eq("all")]
        if "head" in plot_edges:
            plot_edges = plot_edges.loc[plot_edges["head"].astype(str).eq("mean")]
        _plot_attention(output, plot_edges, panel_genes, keys)
    modules = _load_tables(
        output, keys, "mouse_modules.csv",
        {"layer", "contrast", "Sample", "cell_type", "query_module", "key_module", "delta", "n_cells"},
    )
    if "head" in modules:
        modules = modules.loc[modules["head"].astype(str).eq("mean")]
    if not modules.empty:
        _summarise_module_deltas(modules).to_csv(output / "focus_module_summary.csv", index=False)
