"""Re-evaluate the saved scGenePT MMD checkpoint on the original test graph draws.

Outputs contain private predictions. Run outside the repository. No retraining.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention.models import CONDITIONS, load_run, file_sha256
from population_inputs import check_reference


def export(root, attention, out, device, batch):
    run = load_run(root, 'scgenept_mmd', 'mmd')
    if run.selected_epoch != 57 or run.run_args['graph_num_samples'] != 5:
        raise ValueError('Expected job 34000 epoch 57 and five draws per target')
    manifest = json.loads((attention/'manifest.json').read_text())
    selected = manifest['checkpoints'][run.key]
    checkpoint_sha = file_sha256(run.checkpoint)
    if (manifest['status'] != 'completed' or selected['selection_metric'] != 'mmd'
            or selected['epoch'] != run.selected_epoch or selected['sha256'] != checkpoint_sha):
        raise ValueError('Mismatched reference checkpoint')
    if out.resolve().is_relative_to(root.resolve()) or out.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError('Save predictions separately from both the original runs and repository')
    out.mkdir(parents=True, exist_ok=True)
    if (out/'test_results.npz').exists():
        raise FileExistsError('Use a new private output directory')
    with np.load(run.path/'test_results.npz', allow_pickle=False) as archive:
        labels, truth, previous = (archive[k] for k in ('pert_cat', 'truth', 'pred'))
    source, target = run._replay_genept_test_graphs(labels, np.arange(len(labels)))
    np.testing.assert_array_equal(run.expression[target], truth)
    if len(labels) != 3200 or not run.metadata.condition.iloc[source].eq('ctrl').all():
        raise ValueError('Unexpected source or target cohort')
    table = pd.read_csv(attention/'common_feature_map.csv')
    cols = table.scgenept_mmd_export_column.to_numpy()
    np.testing.assert_array_equal(np.array(run.genes)[cols], table.gene)
    with np.load(attention/run.key/'matched_predictions.npz', allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref['conditions'], CONDITIONS)
        np.testing.assert_array_equal(ref['feature_positions'], table.feature_position)
        ids = pd.Index(run.metadata.cell_id).get_indexer(ref['cell_ids'])
        if np.any(ids < 0) or len(np.unique(ids)) != 128:
            raise ValueError('Reference controls missing from test export')
        matched = ref['predictions']
    # Cast to FP32 before transfer. Metal does not support FP64 parameters.
    model = run.build_model('cpu').to(device)
    if device == 'mps':
        model.transformer_encoder.enable_nested_tensor = False
        model.transformer_encoder.use_nested_tensor = False
    result = np.full_like(truth, np.nan, dtype=np.float32)
    checks = {}
    start = time.monotonic()
    with torch.inference_mode():
        for label in CONDITIONS[1:]:
            rows = np.flatnonzero(labels == label)
            unique, first, inverse = np.unique(source[rows], return_index=True, return_inverse=True)
            np.testing.assert_array_equal(previous[rows], previous[rows[first]][inverse])
            print(label, len(rows), 'draws,', len(unique), 'unique source profiles', flush=True)
            predicted = np.empty((len(unique), len(run.genes)), dtype=np.float32)
            for i in range(0, len(unique), batch):
                key = unique[i:i+batch]
                values = torch.from_numpy(run.expression[key].copy()).float().to(device)
                y = run.forward(model, values, label).cpu().numpy()
                if not np.isfinite(y).all():
                    raise FloatingPointError(f'Non-finite {label} output at {i}')
                predicted[i:i+len(key)] = y
                if (i // batch) % 50 == 0:
                    print(f'{label} {i+len(key)}/{len(unique)}  {time.monotonic()-start:.1f} seconds', flush=True)
            result[rows] = predicted[inverse]
            _, u, v = np.intersect1d(unique, ids, return_indices=True)
            actual = predicted[u][:, cols].astype(float)
            expected = matched[CONDITIONS.index(label), v].astype(float)
            if len(u) == 0:
                raise RuntimeError('No reference predictions to check')
            residual = actual - expected
            stat = dict(draws=len(rows), unique_targets=len(np.unique(target[rows])),
                        unique_sources=len(unique), matched_sources=len(u), checked_features=len(cols),
                        rmse=float(np.sqrt(np.mean(residual**2))), max_abs=float(np.abs(residual).max()),
                        min_pearson=float(min(np.corrcoef(x, y)[0,1] for x,y in zip(actual,expected))))
            print(label, stat, flush=True)
            checks[label] = stat
            np.save(out/(label+'_unique.npy'), predicted, allow_pickle=False)
    if not np.isfinite(result).all():
        raise ValueError('Some test draws are missing or non-finite')
    report = dict(run=run.path.name, checkpoint=run.checkpoint.name, sha256=checkpoint_sha,
                  selection_metric=run.selection_metric, epoch=run.selected_epoch, mmd_weight=run.mmd_weight,
                  reference_job=str(manifest['job_id']), device=device, torch_version=str(torch.__version__),
                  dtype='float32', batch_size=batch, graph_seed=42, draws_per_target=5, validation=checks)
    check_reference(report)
    selection = json.loads((run.path/'checkpoint_selection.json').read_text())
    selection.update(selection_metric='mmd', selected_epoch=run.selected_epoch)
    (out/'checkpoint_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    np.savez(out/'test_results.npz', pred=result, truth=truth, pert_cat=labels)
    report['predictions_sha256'] = file_sha256(out/'test_results.npz')
    (out/'population_replay.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Completed held-out evaluation', result.shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root', required=True, type=Path)
    parser.add_argument('--attention', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=['mps','cuda','cpu'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    export(args.runs_root, args.attention, args.output, args.device, args.batch_size)
