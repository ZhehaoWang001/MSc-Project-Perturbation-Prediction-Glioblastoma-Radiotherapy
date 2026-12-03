#!/usr/bin/env python3
"""Extract differential attention from the two MMD-regularised Myriad runs."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import resource
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from attention import AttentionTap
from models import CONDITIONS, RUNS, file_sha256, load_run
from report import FOCUS_MODULES, write_report


CONTRASTS = {
    "24h_vs_ctrl": (1, 0),
    "1week_vs_ctrl": (2, 0),
    "1week_vs_24h": (2, 1),
}
UNION = "all"
HERE = Path(__file__).resolve().parent


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    parser.add_argument("--checkpoint-metric", choices=("exported", "mmd", "pearson_delta"), default="exported")
    parser.add_argument("--feature-map", type=Path, default=HERE / "common_feature_map.csv")
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 5, 11])
    parser.add_argument("--cells-per-mouse", type=int, default=32)
    parser.add_argument("--min-state-cells", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--query-block", type=int, default=128)
    parser.add_argument("--top-edges", type=int, default=100)
    parser.add_argument("--tf-evidence", type=Path, help="Optional CSV with tf,target and source columns.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dense", action="store_true", help="Save the mouse-weighted contrast matrices.")
    args = parser.parse_args()
    for name in ("cells_per_mouse", "min_state_cells", "batch_size", "query_block", "top_edges", "cpu_threads"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if len(set(args.runs)) != len(args.runs):
        parser.error("--runs must contain distinct checkpoints")
    if min(args.layers) < 0 or len(set(args.layers)) != len(args.layers):
        parser.error("--layers must contain distinct zero-based layer indices")
    return args


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare_cohort(runs, common, cap, seed):
    required = {"feature_position", "gene", "token_id", *(r.key + "_export_column" for r in runs)}
    if not required.issubset(common) or common.empty:
        raise ValueError("Feature map is empty or lacks required columns")
    if not np.array_equal(common.feature_position, np.arange(len(common))):
        raise ValueError("Feature map must be ordered and consecutively indexed")

    canonical = runs[0].metadata.set_index("cell_id")
    strata = ["Sample", "condition", "cell_type"]
    reference_values = None
    positions = {}
    row_index = {}
    for run in runs:
        metadata = run.metadata.set_index("cell_id")
        if set(metadata.index) != set(canonical.index):
            raise ValueError(f"{run.key}: test nuclei do not match the comparison cohort")
        if not metadata.loc[canonical.index, strata].equals(canonical[strata]):
            raise ValueError(f"{run.key}: condition, mouse or cell-state metadata differ")
        indexes = pd.Series(np.arange(len(metadata)), index=metadata.index).loc[canonical.index].to_numpy()
        index = common[run.key + "_export_column"].to_numpy()
        if (not np.issubdtype(index.dtype, np.integer) or len(set(index)) != len(index)
                or index.min() < 0 or index.max() >= len(run.genes)):
            raise ValueError(f"{run.key}: invalid position mapping")
        if (not np.array_equal(np.asarray(run.genes)[index], common.gene)
                or not np.array_equal(run.gene_ids[index], common.token_id)
                or not run.valid_biological[index].all()):
            raise ValueError(f"{run.key}: mapped positions disagree with saved genes or token IDs")
        values = np.array(run.expression[np.ix_(indexes, index)], dtype=np.float32)
        if reference_values is None:
            reference_values = values
        elif not np.array_equal(reference_values, values):
            raise ValueError(f"{run.key}: observed expression differs on the common position axis")
        positions[run.key] = index
        row_index[run.key] = pd.Series(indexes, index=canonical.index)

    controls = canonical.loc[canonical.condition.eq("ctrl")].sort_index()
    if controls.empty or controls.Sample.nunique() < 2:
        raise ValueError("Matched analysis needs held-out control nuclei from at least two mice")
    rng = np.random.default_rng(seed)
    groups = [
        group.loc[sorted(rng.choice(group.index.to_numpy(), min(cap, len(group)), replace=False))]
        for _, group in controls.groupby("Sample", sort=True)
    ]
    selected = pd.concat(groups)
    return selected, groups, positions, row_index, reference_values


def module_pairs(genes):
    modules = {name: np.flatnonzero(np.isin(genes, list(members))) for name, members in FOCUS_MODULES.items()}
    modules = {name: idx for name, idx in modules.items() if len(idx)}
    if not modules:
        raise ValueError("No oncology panel genes are represented on the common axis")
    focus = np.unique(np.concatenate(list(modules.values())))
    return modules, focus


class MouseAttention:
    def __init__(self, size, layers, common_pos, module_positions, run, device):
        self.layers = layers
        self.axis = {position: i for i, position in enumerate(common_pos.tolist())}
        self.key_pos = torch.as_tensor(common_pos, device=device, dtype=torch.long)
        self.tmp = {layer: np.zeros((size, size), dtype=np.float64) for layer in layers}
        self.modules = module_positions
        self.members = list(module_positions)
        self.module_keys = torch.zeros((size, len(self.members)), dtype=torch.float32, device=device)
        for column, name in enumerate(self.members):
            self.module_keys[module_positions[name], column] = 1
        self.key_sets = {
            "common_biological": self.key_pos,
            "other_valid_biological": torch.as_tensor(
                np.flatnonzero(run.valid_biological & ~np.isin(np.arange(len(run.genes)), common_pos)), device=device
            ),
            "unmapped_biological": torch.as_tensor(np.flatnonzero(run.biological & ~run.valid_biological), device=device),
            **{
                gene: torch.as_tensor([run.genes.index(gene)], device=device)
                for gene in CONDITIONS[1:]
            },
        }
        self.module_numerators = {layer: None for layer in layers}
        self.mass = {layer: None for layer in layers}
        self.module_batches = {layer: [] for layer in layers}
        self.mass_batches = {layer: [] for layer in layers}

    def start_batch(self, batch, device):
        for layer in self.layers:
            self.module_numerators[layer] = None
            self.mass[layer] = torch.zeros((batch, len(self.key_sets)), device=device)

    def finish_batch(self):
        for layer in self.layers:
            self.module_batches[layer].append(self.module_numerators[layer].cpu().numpy())
            self.mass_batches[layer].append(self.mass[layer].cpu().numpy() / len(self.axis))

    def __call__(self, layer, query_positions, weights):
        query = np.array([self.axis[int(position)] for position in query_positions])
        biological = weights.index_select(-1, self.key_pos)
        self.tmp[layer][query] += biological.mean(dim=1).sum(dim=0).cpu().numpy()

        # Module scores average every eligible query–key pair, excluding self-edges.
        projected = biological @ self.module_keys
        diagonal_cols = torch.as_tensor(query, device=weights.device)
        self_weight = biological.gather(
            -1, diagonal_cols.view(1, 1, -1, 1).expand(*biological.shape[:-1], 1)
        ).squeeze(-1)
        projected -= self_weight[..., None] * self.module_keys[diagonal_cols]
        if self.module_numerators[layer] is None:
            self.module_numerators[layer] = weights.new_zeros(
                (weights.shape[0], weights.shape[1], len(self.members), len(self.members))
            )
        for index, name in enumerate(self.members):
            participating = np.flatnonzero(np.isin(query, self.modules[name]))
            if len(participating):
                self.module_numerators[layer][:, :, index] += projected[:, :, participating].sum(dim=-2)

        for index, keys in enumerate(self.key_sets.values()):
            if keys.numel():
                self.mass[layer][:, index] += weights.index_select(-1, keys).sum(dim=(-2, -1)).mean(dim=-1)


def summarize_mouse(run, model, group, indices, common_pos, modules, args, device, store, check_parity):
    mouse = str(group.Sample.iloc[0])
    labels = []
    predictions = []
    state_rows = []
    mass_rows = []
    parity = {}
    values_array = run.expression[indices]
    output_positions = torch.as_tensor(common_pos, device=device, dtype=torch.long)
    with torch.inference_mode():
        for label_index, label in enumerate(CONDITIONS):
            started = time.monotonic()
            summary = MouseAttention(len(common_pos), args.layers, common_pos, modules, run, device)
            output = []
            with AttentionTap(model, args.layers, common_pos, args.query_block, summary) as tap:
                for start in range(0, len(group), args.batch_size):
                    values = torch.as_tensor(values_array[start:start + args.batch_size], device=device, dtype=torch.float32)
                    summary.start_batch(len(values), device)
                    predicted = run.forward(model, values, label).index_select(-1, output_positions)
                    tap.verify()
                    summary.finish_batch()
                    if not torch.isfinite(predicted).all():
                        raise FloatingPointError(f"{run.key} {mouse} {label}: non-finite prediction")
                    output.append(predicted.float().cpu().numpy())
            if check_parity:
                native = run.forward(model, values, label).index_select(-1, output_positions).float().cpu().numpy()
                np.testing.assert_allclose(output[-1], native, atol=5e-5, rtol=5e-4,
                                           err_msg="Instrumented and native predictions differ")
                parity[label] = float(np.max(np.abs(output[-1] - native)))
            predictions.append(np.concatenate(output))
            labels.append(summary.module_batches)
            for layer in args.layers:
                mean = summary.tmp[layer] / len(group)
                np.save(store / f"layer{layer}_label{label_index}.npy", mean.astype(np.float32))
                mass = np.concatenate(summary.mass_batches[layer]).mean(axis=0)
                for key_set, value in zip(summary.key_sets, mass):
                    mass_rows.append((mouse, layer, label, key_set, value, len(group)))
            print(f"{run.key} {mouse} {label} {len(group)} nuclei in {time.monotonic()-started:.1f}s", flush=True)

    subtypes = group.cell_type.to_numpy()
    cohort_masks = [(UNION, np.ones(len(group), dtype=bool))]
    cohort_masks += [(state, subtypes == state) for state in sorted(set(subtypes)) if state != UNION]
    module_names = list(modules)
    for layer in args.layers:
        module_by_label = [np.concatenate(values[layer]) for values in labels]
        for contrast, (after, before) in CONTRASTS.items():
            delta = module_by_label[after] - module_by_label[before]
            for state, mask in cohort_masks:
                n_cells = int(mask.sum())
                if state != UNION and n_cells < args.min_state_cells:
                    continue
                effects = delta[mask].mean(axis=0)
                for q, query_name in enumerate(module_names):
                    for k, key_name in enumerate(module_names):
                        denominator = len(modules[query_name]) * len(modules[key_name])
                        denominator -= np.intersect1d(modules[query_name], modules[key_name]).size
                        if denominator:
                            scores = effects[:, q, k] / denominator
                            for head, score in [("mean", scores.mean()), *enumerate(scores)]:
                                state_rows.append((layer, contrast, mouse, state, query_name, key_name,
                                                   head, float(score), n_cells))
    return np.stack(predictions), state_rows, mass_rows, parity


def top_signed_edges(matrix, limit):
    size = len(matrix)
    flat = matrix.ravel()
    indexes = np.arange(flat.size)
    eligible = indexes[(indexes // size != indexes % size) & (flat != 0)]
    ranked_groups = []
    for sign in (1, -1):
        eligible_sign = eligible[sign * flat[eligible] > 0]
        count = min(limit, len(eligible_sign))
        if count == 0:
            continue
        scores = sign * flat[eligible_sign]
        cutoff = np.partition(scores, len(scores) - count)[len(scores) - count]
        larger = eligible_sign[scores > cutoff]
        tied = eligible_sign[scores == cutoff][:count - len(larger)]
        chosen = np.concatenate([larger, tied])
        ranked_groups.append(chosen[np.lexsort((chosen, -sign * flat[chosen]))])
    chosen = np.concatenate(ranked_groups) if ranked_groups else np.empty(0, dtype=np.int64)
    return chosen // size, chosen % size


def observed_coexpression(values, metadata, query, key):
    # Calculate correlations separately for each mouse and average available values
    # equally within condition. Zero-variance pairs have no correlation estimate.
    statistics = {}
    for label in CONDITIONS:
        mouse_scores = []
        for sample in metadata.loc[metadata.condition.eq(label), "Sample"].unique():
            rows = np.flatnonzero((metadata.condition.eq(label) & metadata.Sample.eq(sample)).to_numpy())
            left = values[np.ix_(rows, query)].astype(np.float64)
            right = values[np.ix_(rows, key)].astype(np.float64)
            left -= left.mean(axis=0)
            right -= right.mean(axis=0)
            denominator = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
            mouse_scores.append(np.divide((left * right).sum(axis=0), denominator,
                                          out=np.full(len(query), np.nan), where=denominator > 0))
        scores = np.array(mouse_scores).reshape(len(mouse_scores), len(query))
        valid = np.isfinite(scores).sum(axis=0)
        statistics[f"observed_r_{label}"] = np.divide(
            np.nansum(scores, axis=0), valid, out=np.full(len(query), np.nan), where=valid > 0
        )
        statistics[f"observed_r_mice_{label}"] = valid
    return statistics


def edge_table(delta, before, after, query, key, common, layer, contrast, mice, values, metadata, go):
    prior = np.stack([matrix[query, key] for matrix in before]).astype(np.float64)
    subsequent = np.stack([matrix[query, key] for matrix in after]).astype(np.float64)
    effects = subsequent - prior
    mean = delta[query, key]
    frame = pd.DataFrame({
        "layer": layer, "contrast": contrast,
        "query_feature": query, "key_feature": key,
        "query_gene": common.gene.to_numpy()[query], "key_gene": common.gene.to_numpy()[key],
        "attention_before": prior.mean(axis=0),
        "attention_after": subsequent.mean(axis=0),
        "delta": mean, "n_mice": len(effects),
        "mice_agree": ((np.sign(effects) == np.sign(mean)) & (mean != 0)).sum(axis=0),
        "loo_sign_agreement": ((np.sign(effects.sum(axis=0) - effects) == np.sign(mean)) & (mean != 0)).sum(axis=0),
        "mouse_sd": effects.std(axis=0, ddof=1),
        **{f"delta_mouse_{mouse}": row for mouse, row in zip(mice, effects)},
        **observed_coexpression(values, metadata, query, key),
    })
    if go is not None:
        frame["projected_go_cosine"] = np.einsum("ij,ij->i", go[query], go[key])
    return frame


def summarize_edges(run_output, stores, mice, common, focus, values, metadata, go, args):
    top_frames = []
    focus_frames = []
    score_rows = []
    focus_query, focus_key = np.meshgrid(focus, focus, indexing="ij")
    nonself = focus_query != focus_key
    fq = focus_query[nonself]
    fk = focus_key[nonself]
    focal_is_same_symbol = common.gene.to_numpy()[fq] == common.gene.to_numpy()[fk]
    fq, fk = fq[~focal_is_same_symbol], fk[~focal_is_same_symbol]
    for layer in args.layers:
        label_matrices = [
            [np.load(store / f"layer{layer}_label{label}.npy", mmap_mode="r") for store in stores]
            for label in range(len(CONDITIONS))
        ]
        # Incoming score excludes diagonal self-attention and uses a fixed denominator.
        received = np.stack([
            np.mean([m.sum(axis=0, dtype=np.float64) - np.diag(m) for m in matrices], axis=0) / (len(common) - 1)
            for matrices in label_matrices
        ])
        for contrast, (after_id, before_id) in CONTRASTS.items():
            after, before = label_matrices[after_id], label_matrices[before_id]
            delta = np.zeros((len(common), len(common)), dtype=np.float64)
            for a, b in zip(after, before):
                delta += a
                delta -= b
            delta /= len(mice)
            np.fill_diagonal(delta, 0)
            query, key = top_signed_edges(delta, args.top_edges)
            top_frames.append(edge_table(delta, before, after, query, key, common, layer, contrast,
                                         mice, values, metadata, go))
            focus_frames.append(edge_table(delta, before, after, fq, fk, common, layer, contrast,
                                           mice, values, metadata, go))
            score_rows.append(common[["feature_position", "gene"]].assign(
                layer=layer, contrast=contrast, attention_received_before=received[before_id],
                attention_received_after=received[after_id], delta=received[after_id]-received[before_id]
            ))
            if args.save_dense:
                np.save(run_output / f"attention_delta_layer{layer}_{contrast}.npy", delta.astype(np.float32))
    pd.concat(top_frames, ignore_index=True).to_csv(run_output / "top_edges.csv", index=False)
    pd.concat(focus_frames, ignore_index=True).to_csv(run_output / "focus_edges.csv", index=False)
    pd.concat(score_rows, ignore_index=True).to_csv(run_output / "gene_attention.csv", index=False)


def run_analysis(args):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "condition_order": list(CONDITIONS), "contrasts": CONTRASTS, "seed": args.seed,
        "python": platform.python_version(), "torch": str(torch.__version__),
        "job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("JOB_ID"),
        "resampling_unit": "mouse", "split": "test",
        "scgenept_control_flag": "all-zero reference outside supervised training graphs",
        "edge_direction": "query attends to key", "precision": "float32",
        "checkpoints": {},
    }
    save_json(args.output / "manifest.json", manifest)
    try:
        try:
            manifest["scgpt_version"] = version("scgpt")
        except PackageNotFoundError:
            manifest["scgpt_version"] = None
        if args.tf_evidence is not None:
            evidence = pd.read_csv(args.tf_evidence, nrows=0)
            if not {"tf", "target"}.issubset(evidence):
                raise ValueError("--tf-evidence CSV requires tf and target columns")
            manifest["tf_evidence_sha256"] = file_sha256(args.tf_evidence)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the selected environment")
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            manifest["gpu"] = torch.cuda.get_device_name(device)
            manifest["torch_cuda"] = torch.version.cuda
        else:
            torch.set_num_threads(args.cpu_threads)
        torch.manual_seed(args.seed)
        started = time.monotonic()
        common = pd.read_csv(args.feature_map)
        if len(common) < 2:
            raise ValueError("Attention comparisons require at least two common feature positions")
        runs = [load_run(args.runs_root, key, args.checkpoint_metric) for key in args.runs]
        selected, groups, positions, row_index, observed_values = prepare_cohort(
            runs, common, args.cells_per_mouse, args.seed
        )
        selected.to_csv(args.output / "selected_control_nuclei.csv")
        common.to_csv(args.output / "common_feature_map.csv", index=False)
        manifest["feature_map_sha256"] = file_sha256(args.feature_map)
        manifest["controls_per_mouse"] = selected.groupby("Sample").size().to_dict()
        modules, focus = module_pairs(common.gene.to_numpy())
        predictions = {}
        for run in runs:
            run_started = time.monotonic()
            output = args.output / run.key
            output.mkdir()
            model = run.build_model(device)
            if max(args.layers) >= len(model.transformer_encoder.layers):
                raise ValueError(f"{run.key}: requested layer outside the checkpoint")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            check = run.verify_export(model)
            manifest["checkpoints"][run.key] = {
                "checkpoint": str(run.checkpoint), "sha256": file_sha256(run.checkpoint),
                "selection_metric": run.selection_metric, "epoch": run.selected_epoch,
                "mmd_weight": run.mmd_weight, "native_export_check": check,
            }
            save_json(args.output / "manifest.json", manifest)
            pos = positions[run.key]
            go = run.go_prior(model, pos)
            if go is not None:
                norm = np.linalg.norm(go, axis=1, keepdims=True)
                go = np.divide(go, norm, out=np.zeros_like(go), where=norm > 0)
            prediction_groups, module_rows, mass_rows = [], [], []
            with tempfile.TemporaryDirectory(dir=output) as temporary:
                stores = []
                for mouse_index, group in enumerate(groups):
                    store = Path(temporary) / str(mouse_index)
                    store.mkdir()
                    stores.append(store)
                    indices = row_index[run.key].loc[group.index].to_numpy()
                    predicted, module, mass, parity = summarize_mouse(
                        run, model, group, indices, pos, modules, args, device, store,
                        check_parity=mouse_index == 0,
                    )
                    if parity:
                        manifest["checkpoints"][run.key]["instrumented_prediction_max_abs"] = parity
                    prediction_groups.append(predicted)
                    module_rows.extend(module)
                    mass_rows.extend(mass)
                summarize_edges(output, stores, [str(group.Sample.iloc[0]) for group in groups], common,
                                focus, observed_values, runs[0].metadata, go, args)
            predictions[run.key] = np.concatenate(prediction_groups, axis=1)
            np.savez_compressed(
                output / "matched_predictions.npz",
                predictions=predictions[run.key],
                cell_ids=selected.index.to_numpy(dtype=str),
                conditions=np.asarray(CONDITIONS),
                feature_positions=common.feature_position.to_numpy(),
            )
            pd.DataFrame(module_rows, columns=["layer", "contrast", "Sample", "cell_type", "query_module",
                        "key_module", "head", "delta", "n_cells"]).to_csv(output / "mouse_modules.csv", index=False)
            pd.DataFrame(mass_rows, columns=["Sample", "layer", "condition", "key_group", "attention_mass",
                        "n_cells"]).to_csv(output / "attention_mass.csv", index=False)
            manifest["checkpoints"][run.key]["elapsed_seconds"] = time.monotonic() - run_started
            if device.type == "cuda":
                manifest["checkpoints"][run.key]["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                manifest["checkpoints"][run.key]["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
            save_json(args.output / "manifest.json", manifest)
            del model
        write_report(args.output, runs, common, predictions, selected.index.tolist(), "test",
                     tf_evidence=args.tf_evidence)
        manifest.update(status="completed", elapsed_seconds=time.monotonic() - started)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest["peak_process_ram_bytes"] = rss if platform.system() == "Darwin" else rss * 1024
        save_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    run_analysis(arguments())
