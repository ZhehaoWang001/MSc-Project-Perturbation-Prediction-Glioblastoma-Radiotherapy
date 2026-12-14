#!/usr/bin/env python3
"""Re-evaluate the four MYRIAD exports on verified shared cells and features."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.linear_model import MultiTaskElasticNet
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import population_metrics as metric
import pseudobulk_rf as rf
from population_inputs import add_population_args, population_source

METRIC_SOURCE = Path(metric.__file__)
RF_SOURCE = Path(rf.__file__)
CONDITIONS = ('IR-24h', 'IR-1week')
STATES = ('AC-like', 'MES-like', 'NPC-like', 'OPC-like')
RUNS = {
    'scgpt_noreg': 'v13_regularise_34036',
    'scgpt_mmd': 'v13_regularise_34037',
    'scgenept_noreg': 'scGenePT_MMD_adamson_Nov02-001521_33999',
    'scgenept_mmd': 'scGenePT_MMD_adamson_Nov02-051548_34000',
}


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else digest_stream(handle)


def digest_stream(handle):
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1048576), b''):
        digest.update(chunk)
    return digest.hexdigest()


def write(out, name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(out / f'{name}.csv', index=False)
    return frame


def load_runs(root, replay=None):
    runs = {}
    for model, subdir in RUNS.items():
        path = root / subdir
        meta = {s: pd.read_csv(path / f'{s}_metadata.csv', index_col=0) for s in ('train', 'val', 'test')}
        observed = {s: np.load(path / f'{s}_expression.npy', mmap_mode='r') for s in meta}
        columns = np.flatnonzero(np.load(path / 'biological_gene_mask.npy'))
        names = np.array(read_json(path / 'gene_names.json'))
        tokens = np.load(path / 'gene_ids.npy')
        assert all(meta[s].index.is_unique and observed[s].shape == (len(meta[s]), len(names)) for s in meta)
        assert not any(set(meta[a].index) & set(meta[b].index) for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')))
        assert len(names) == len(tokens)
        prediction_dir = population_source(path, replay)
        with np.load(prediction_dir / 'test_results.npz', allow_pickle=False) as z:
            result = {key: z[key] for key in z.files}
        assert result['pred'].shape == result['truth'].shape
        assert result['pred'].shape[1] == len(names) and np.isfinite(result['pred']).all()
        test = meta['test']
        condition = test.condition.to_numpy()
        if model.startswith('scgpt_'):
            assert np.array_equal(result['truth'], observed['test'])
            for k in ('row_id', 'source_row_id'):
                assert np.array_equal(result[k], test[k])
            assert np.array_equal(result['pert_cat'], condition)
            positions = pd.Series(np.arange(len(test)), index=test.row_id).loc[test.source_row_id].to_numpy()
            assert test.condition.iloc[positions].eq('ctrl').all()
            assert np.array_equal(test.index[positions], test.source_cell_id)
        else:
            assert set(result['pert_cat']) == set(CONDITIONS)
            positions = None
            for c in CONDITIONS:
                selected = result['pert_cat'] == c
                assert np.array_equal(result['truth'][selected], np.repeat(observed['test'][condition == c], 5, axis=0))
        runs[model] = SimpleNamespace(path=path, prediction_dir=prediction_dir, meta=meta, observed=observed, columns=columns,
                                      names=names, tokens=tokens, result=result, sources=positions)
    return runs


def feature_key(run, col):
    values = run.observed['test'][:, col].tobytes()
    return run.names[col], int(run.tokens[col]), hashlib.sha256(values).hexdigest()


def align_runs(runs, out):
    reference = runs['scgpt_noreg']
    reference_keys = [feature_key(reference, col) for col in reference.columns]
    assert len(set(reference_keys)) == len(reference_keys)
    axis = {'feature_position': np.arange(len(reference.columns)),
            'gene': reference.names[reference.columns], 'token_id': reference.tokens[reference.columns]}
    run_rows, split_rows, excluded_rows = [], [], []
    for key, run in runs.items():
        candidates = defaultdict(list)
        for col in run.columns:
            candidates[feature_key(run, col)].append(col)
        assert all(len(candidates[k]) == 1 for k in reference_keys)
        run.common = np.array([candidates[k][0] for k in reference_keys])
        assert np.all(np.diff(run.common) > 0)
        axis[f'{key}_export_column'] = run.common
        for col in sorted(set(run.columns) - set(run.common)):
            excluded_rows.append(dict(model=key, export_column=col, gene=run.names[col], token_id=run.tokens[col]))
        for split, m in run.meta.items():
            ref_meta = reference.meta[split]
            assert m.index.equals(ref_meta.index)
            for column in ('condition', 'Sample', 'Batch', 'Sex', 'GBM_malig_subtypes', 'cell_type'):
                assert m[column].equals(ref_meta[column])
            assert np.array_equal(run.observed[split][:, run.common], reference.observed[split][:, reference.columns])
            for (c, sample), n in m.groupby(['condition', 'Sample']).size().items():
                split_rows.append(dict(model=key, split=split, condition=c, sample=sample, n_cells=n))
        if run.sources is not None:
            assert np.array_equal(run.sources, reference.sources)
        args = read_json(run.path / 'run_args.json')
        selection = read_json(run.prediction_dir / 'checkpoint_selection.json')
        run_rows.append(dict(model=key, directory=run.path.name, mmd_weight=args['mmd_weight'],
                             selection_metric=selection['selection_metric'], selected_epoch=selection['best_epochs'][selection['selection_metric']],
                             biological_columns=len(run.columns), biological_symbols=len(set(run.names[run.columns])),
                             common_columns=len(run.common), graph_rows=len(run.result['pred']),
                             unique_treated_targets=run.meta['test'].condition.isin(CONDITIONS).sum(),
                             source_ids_available=run.sources is not None,
                             control_label_predictions=int(np.sum(run.result['pert_cat'] == 'ctrl'))))
    write(out, 'common_feature_map', pd.DataFrame(axis))
    write(out, 'run_axis_audit', run_rows)
    write(out, 'excluded_biological_columns', excluded_rows)
    write(out, 'split_sample_counts', split_rows)
    return reference


def baseline_predictions(train, train_meta, source, source_meta, target_meta, rf, out):
    labels = target_meta.condition.to_numpy()
    means = {c: train[train_meta.condition == c].mean(0, dtype=np.float64) for c in ('ctrl', *CONDITIONS)}
    mean_by_row = np.stack([means[c] for c in labels])
    shift = source + mean_by_row - means['ctrl']
    onehot = {c: np.eye(3)[i] for i, c in enumerate(('ctrl', *CONDITIONS))}
    train_design = np.stack([onehot[c] for c in train_meta.condition])
    test_design = np.stack([onehot[c] for c in labels])
    enet = MultiTaskElasticNet(alpha=.1, l1_ratio=.5, max_iter=1000, random_state=42)
    enet.fit(train_design, train - means['ctrl'])
    rng = np.random.default_rng(42)
    resampled = np.empty_like(source)
    for c in ('ctrl', *CONDITIONS):
        train_pool = np.flatnonzero(train_meta.condition == c)
        resampled[labels == c] = train[rng.choice(train_pool, int(np.sum(labels == c)), replace=True)]
    groups, group_expr = rf.aggregate_pseudobulk(train, train_meta)
    refs = rf.build_control_references(groups, group_expr)
    group_delta = rf.subtract_control_reference(groups, group_expr, refs)
    query = source_meta.copy()
    query['condition'] = labels
    config = SimpleNamespace(n_components=20, n_estimators=500, max_depth=6, min_samples_leaf=2,
                             max_features=.7, random_state=42)
    rf_delta, importance, diagnostics = rf.fit_predict_rf_pca(groups, group_delta, query, config)
    rf_pred = rf.add_control_reference(query, rf_delta, refs)
    importance.to_csv(out / 'rf_source_feature_importance.csv', index=False)
    (out / 'rf_source_fit_diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    state_delta = rf.predict_delta_mean(groups, group_delta, query, ['condition', 'cell_type'])
    state_pred = rf.add_control_reference(query, state_delta, refs)
    return {'seen_condition_mean': mean_by_row, 'source_identity': source,
            'train_mean_shift': shift, 'train_mean_shift_floor': np.maximum(shift, 0),
            'train_condition_resample': resampled, 'elastic_net': enet.predict(test_design) + means['ctrl'],
            'source_state_mean': state_pred, 'source_rf_pca20': rf_pred}


def effective_rank(cov):
    eig = np.maximum(np.linalg.eigvalsh(cov), 0)
    if eig.sum() <= 1e-10:
        return 0.
    fractions = eig[eig > 0] / eig.sum()
    return float(np.exp(-np.sum(fractions * np.log(fractions))))


def geometry_metrics(p, q, geometry, corr):
    hvg, scaler, pca = geometry
    p_scaled = scaler.transform(p[:, hvg])
    q_scaled = scaler.transform(q[:, hvg])
    a, b = pca.transform(p_scaled), pca.transform(q_scaled)
    cp, cq = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    diag = np.triu_indices(len(cp), 1)
    total_p = p_scaled.var(0, ddof=1).sum()
    return {'pc20_variance_retained_percent': 100 * np.trace(cp) / np.trace(cq),
            'pc20_covariance_relative_error': np.linalg.norm(cp - cq) / np.linalg.norm(cq),
            'pc20_covariance_offdiag_pearson': corr(cp[diag], cq[diag]),
            'pc20_pair_distance_median_ratio': np.median(pdist(a)) / np.median(pdist(b)),
            'pc20_effective_rank': effective_rank(cp), 'observed_pc20_effective_rank': effective_rank(cq),
            'predicted_HVG_variance_fraction_outside_pc20': max(0., 1 - np.trace(cp) / total_p) if total_p > 1e-10 else np.nan,
            'observed_HVG_variance_fraction_outside_pc20': max(0., 1 - np.trace(cq) / q_scaled.var(0, ddof=1).sum())}


def score_population(model, condition, p, q, train_ctrl, test_ctrl, bandwidth, geometry, metric, mode):
    results, arrays = metric.metrics(p, q, train_ctrl, test_ctrl, bandwidth)
    results.update(geometry_metrics(p, q, geometry, metric.corr))
    results.update(prediction_exact_zero_fraction=float(np.mean(p == 0)),
                   observed_exact_zero_fraction=float(np.mean(q == 0)),
                   below_minus_0p1_fraction=float(np.mean(p < -.1)),
                   prediction_minimum=float(p.min()), prediction_maximum=float(p.max()),
                   observed_minimum=float(q.min()), observed_maximum=float(q.max()),
                   fraction_above_observed_gene_maximum=float(np.mean(p > q.max(0))),
                   n_predicted=len(p), n_observed=len(q), model=model, condition=condition, mode=mode)
    return results, arrays


def sample_mean(values, samples):
    sample_values = [values[samples == s].mean(0, dtype=np.float64) for s in np.unique(samples)]
    return np.mean(sample_values, axis=0)


def matched_response(predictions, q, meta, source_meta, source_pos, geometry, metric, genes, out):
    rows, genes_out, centroid_rows, audit_rows = [], [], [], []
    labels = meta.condition.to_numpy()
    states = meta.GBM_malig_subtypes.to_numpy()
    hvg, scaler, pca = geometry
    project = lambda x: pca.transform(scaler.transform(x[:, hvg]))
    for c in CONDITIONS:
        c_pos = np.flatnonzero(labels == c)
        used_sources, first, inverse = np.unique(source_pos[c_pos], return_index=True, return_inverse=True)
        rows_to_keep = c_pos[first]
        observed_pc = project(q[c_pos])[:, :10]
        source_states = source_meta.GBM_malig_subtypes.iloc[rows_to_keep].to_numpy()
        audit_rows.append(dict(condition=c, n_target_rows=len(c_pos), n_unique_sources=len(used_sources),
                               n_source_target_state_agreement=int(np.sum(source_meta.GBM_malig_subtypes.iloc[c_pos].to_numpy() == states[c_pos]))))
        for model, pred in predictions.items():
            if model == 'train_condition_resample':
                continue
            assert np.max(np.abs(pred[c_pos] - pred[rows_to_keep][inverse])) < 1e-6
            delta = pred[rows_to_keep] - pred[used_sources]
            pred_pc = project(pred[rows_to_keep])[:, :10]
            if model.startswith('scgpt_') or model in ('source_identity', 'train_mean_shift', 'source_rf_pca20'):
                for i, state_a in enumerate(STATES):
                    for state_b in STATES[i + 1:]:
                        p_a, p_b = pred_pc[source_states == state_a], pred_pc[source_states == state_b]
                        o_a, o_b = observed_pc[states[c_pos] == state_a], observed_pc[states[c_pos] == state_b]
                        if min(len(p_a), len(p_b), len(o_a), len(o_b)) == 0:
                            continue
                        p_distance = np.linalg.norm(p_a.mean(0) - p_b.mean(0))
                        o_distance = np.linalg.norm(o_a.mean(0) - o_b.mean(0))
                        centroid_rows.append(dict(model=model, condition=c, state_a=state_a, state_b=state_b,
                                                  predicted_pc10_distance=p_distance, observed_pc10_distance=o_distance,
                                                  ratio=p_distance / o_distance, n_unique_source_a=len(p_a),
                                                  n_unique_source_b=len(p_b), n_observed_a=len(o_a), n_observed_b=len(o_b)))
            for state in ('all', *STATES):
                target = labels == c
                control = labels == 'ctrl'
                selected = np.ones(len(rows_to_keep), dtype=bool)
                if state != 'all':
                    target &= states == state
                    control &= states == state
                    selected &= source_states == state
                if min(target.sum(), control.sum(), selected.sum()) == 0:
                    continue
                source_samples = source_meta.Sample.iloc[rows_to_keep].to_numpy()[selected]
                target_samples = meta.Sample.to_numpy()[target]
                control_samples = meta.Sample.to_numpy()[control]
                observed_delta = sample_mean(q[target], target_samples) - sample_mean(q[control], control_samples)
                model_delta = sample_mean(delta[selected], source_samples)
                rows.append(dict(model=model, condition=c, state=state, n_unique_sources=int(selected.sum()),
                                 n_source_samples=len(set(source_samples)), n_observed_treated_samples=len(set(target_samples)),
                                 n_observed_ctrl_samples=len(set(control_samples)), matched_delta_PCC=metric.corr(model_delta, observed_delta),
                                 matched_delta_MAE=float(np.mean(np.abs(model_delta - observed_delta))),
                                 matched_delta_L2_ratio=float(np.linalg.norm(model_delta) / np.linalg.norm(observed_delta)),
                                 n_observed_treated=int(target.sum()), n_observed_ctrl=int(control.sum())))
                if state == 'all':
                    genes_out.append(pd.DataFrame(dict(model=model, condition=c, feature_position=np.arange(len(genes)), gene=genes,
                                                       matched_model_delta=model_delta, sample_balanced_observed_delta=observed_delta)))
    write(out, 'matched_source_delta', rows)
    write(out, 'matched_source_delta_per_feature', pd.concat(genes_out, ignore_index=True))
    centroids = write(out, 'matched_source_state_centroid_distances', centroid_rows)
    summary = centroids.groupby(['model', 'condition']).agg(
        n_pairs=('ratio', 'size'), mean_pair_ratio=('ratio', 'mean'),
        mean_predicted_distance=('predicted_pc10_distance', 'mean'), mean_observed_distance=('observed_pc10_distance', 'mean')).reset_index()
    write(out, 'matched_source_state_centroid_summary', summary)
    write(out, 'matched_source_counts', audit_rows)


def variance_sensitivity(runs, out):
    """Recalculate total variance after clipping negative outputs on the same features."""
    rows = []
    for key in ('scgpt_mmd', 'scgenept_mmd'):
        run = runs[key]
        for condition in CONDITIONS:
            p = run.result['pred'][run.result['pert_cat'] == condition][:, run.common].astype(float)
            q = run.observed['test'][run.meta['test'].condition == condition][:, run.common].astype(float)
            observed = q.var(axis=0, ddof=1).sum()
            rows.append(dict(model=key, condition=condition, n_predicted=len(p), n_observed=len(q),
                             negative_percent=100 * (p < 0).mean(),
                             raw_variance_percent=100 * p.var(axis=0, ddof=1).sum() / observed,
                             floored_variance_percent=100 * np.maximum(p, 0).var(axis=0, ddof=1).sum() / observed))
    write(out, 'variance_sensitivity', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    add_population_args(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.input, args.scgenept_mmd_export)
    ref = align_runs(runs, args.output)
    variance_sensitivity(runs, args.output)
    train = ref.observed['train'][:, ref.common]
    train_meta = ref.meta['train']
    test = ref.observed['test'][:, ref.common]
    meta = ref.meta['test']
    source_meta = meta.iloc[ref.sources]
    source = test[ref.sources]
    train_ctrl = train[train_meta.condition == 'ctrl'].mean(0, dtype=np.float64)
    test_ctrl = test[meta.condition == 'ctrl']
    bandwidths = read_json(ref.path / 'validation_mmd_bandwidths.json')
    assert bandwidths == read_json(runs['scgpt_mmd'].path / 'validation_mmd_bandwidths.json')
    names = ref.names[ref.common]
    hvg = np.argsort(train.var(axis=0, ddof=1))[-500:]
    scaler = StandardScaler().fit(train[:, hvg])
    pca = PCA(n_components=20, svd_solver='randomized', random_state=1).fit(scaler.transform(train[:, hvg]))
    geometry = hvg, scaler, pca
    write(args.output, 'train_pca_features', pd.DataFrame(dict(feature_position=hvg, gene=names[hvg])))
    write(args.output, 'train_pca_explained_variance', pd.DataFrame(dict(component=np.arange(1, 21), explained_variance_ratio=pca.explained_variance_ratio_)))
    baseline = baseline_predictions(train, train_meta, source, source_meta, meta, rf, args.output)
    predictions = {k: r.result['pred'][:, r.common] for k, r in runs.items() if r.sources is not None}
    floors = {k + '_floor': np.maximum(p, 0) for k, p in predictions.items()}
    matched_response({**predictions, **floors, **baseline}, test, meta, source_meta, ref.sources, geometry, metric, names, args.output)
    primary, draws, features, draw_variance, native, collapsed = [], [], [], [], [], []
    all_rows = {**predictions, **floors, **baseline}
    unique_names, groups = np.unique(names, return_inverse=True)
    group_weights = np.eye(len(unique_names), dtype=np.float64)[groups] / np.bincount(groups)[groups, None]
    for condition in CONDITIONS:
        ix = meta.condition == condition
        q = test[ix]
        by_condition = {k: x[ix] for k, x in all_rows.items()}
        for key, r in runs.items():
            if r.sources is None:
                selected = r.result['pert_cat'] == condition
                p = r.result['pred'][selected][:, r.common]
                by_condition[key] = p
                original = r.result['pred'][selected][:, r.columns]
                observed = r.result['truth'][selected][:, r.columns]
                native.append(dict(model=key, condition=condition, n_graph_rows=len(original), n_features=len(r.columns),
                                   native_graph_repeated_truth_variance_retained_percent=100 * original.var(0, ddof=1, dtype=np.float64).sum() / observed.var(0, ddof=1, dtype=np.float64).sum()))
        for key, p in by_condition.items():
            print(f'Scoring {condition} {key}', flush=True)
            values, arrays = score_population(key, condition, p, q, train_ctrl, test_ctrl, bandwidths[condition], geometry, metric, 'all_saved_draws')
            primary.append(values)
            pm, qm, dp, dq, vp, vq, water = arrays
            features.append(pd.DataFrame(dict(model=key, condition=condition, feature_position=np.arange(len(names)), gene=names,
                                              predicted_mean=pm, observed_mean=qm, predicted_delta=dp, observed_delta=dq,
                                              predicted_variance=vp, observed_variance=vq, wasserstein=water)))
            pp, qq = p @ group_weights, q @ group_weights
            collapsed.append(dict(model=key, condition=condition, n_symbols=len(unique_names),
                                  variance_retained_percent=100 * pp.var(0, ddof=1).sum() / qq.var(0, ddof=1).sum(),
                                  mean_expression_MSE=float(np.mean((pp.mean(0) - qq.mean(0)) ** 2))))
            if key.startswith('scgenept_'):
                cube = p.reshape(len(q), 5, len(names)).astype(np.float64)
                per_target_means = cube.mean(1)
                centred = cube - cube.mean((0, 1), keepdims=True)
                within_target = cube - per_target_means[:, None, :]
                draw_variance.append(dict(model=key, condition=condition,
                                          n_target_cells=len(q), n_saved_draws_per_target=5,
                                          fraction_variance_within_target_draws=float(np.square(within_target).sum() / np.square(centred).sum()),
                                          target_averaged_variance_retained_percent=100 * per_target_means.var(0, ddof=1).sum() / vq.sum()))
                for draw in range(5):
                    d_metrics, _ = score_population(key, condition, cube[:, draw], q, train_ctrl, test_ctrl,
                                                    bandwidths[condition], geometry, metric, f'draw_{draw + 1}')
                    draws.append(d_metrics)
    write(args.output, 'population_metrics_common', primary)
    write(args.output, 'population_scgenept_equal_n_draws', draws)
    write(args.output, 'population_per_feature', pd.concat(features, ignore_index=True))
    write(args.output, 'unique_symbol_sensitivity', collapsed)
    write(args.output, 'scgenept_target_draw_dispersion', draw_variance)
    write(args.output, 'scgenept_native_repeated_target_variance', native)
    source_files = {str(f.relative_to(args.input)): sha256(f) for r in runs.values()
                    for f in sorted(r.path.iterdir()) if f.suffix in ('.json', '.npy', '.npz', '.csv', '.py')}
    if args.scgenept_mmd_export:
        for name in ('test_results.npz', 'checkpoint_selection.json', 'population_replay.json'):
            source_files.pop(f"{RUNS['scgenept_mmd']}/{name}", None)
            source_files[f'scgenept_epoch57/{name}'] = sha256(args.scgenept_mmd_export / name)
    provenance = dict(metric_source_sha256=sha256(METRIC_SOURCE), baseline_RF_source_sha256=sha256(RF_SOURCE),
                      source_file_sha256=source_files, common_features=len(names), common_symbols=len(unique_names),
                      common_bandwidths=bandwidths, numpy_version=np.__version__, pandas_version=pd.__version__,
                      metric_note='Exact prior v13 definition, evaluated on full common genes and unique observed treated cells. E-distance uses all rows; Local-E independently caps each population at 400. MMD2 is biased; unbiased sensitivity included.',
                      five_draw_note='All five scGenePT predictions per target retained for population scoring. The equal-N table holds one prediction per target at each of five export positions. Neither table treats draws as biological replicates.',
                      feature_matching='Column symbol, vocab token ID, and SHA256 of expression column for duplicate resolution; exact ordered expression confirmed in all three splits.',
                      geometry='StandardScaler and PCA20 fit only on observed train cells, using 500 features with largest train variance. Prior v13 choices retained.',
                      matched_scope='Only scGPT and eligible baselines. Deduplicated actual input-control IDs; same-input treated minus ctrl-label prediction; equal sample weighting. Observed treated minus ctrl are independent sample means, optionally state-stratified.',
                      training_baselines='Same historical seed-42 with-replacement condition resample, condition mean, paired source mean shifts, ElasticNet and source-state pseudobulk/RF-PCA refit. Historical RF query covariates come from scGPT control source only.')
    (args.output / 'evaluation_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
