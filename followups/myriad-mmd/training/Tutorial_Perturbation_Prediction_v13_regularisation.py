#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""scGPT RT perturbation prediction: masked MSE + timepoint-specific RBF MMD.

Derived from Tutorial_Perturbation_Prediction_v12_revised.py. Input is the
already normalised/log1p/HVG-selected perturb_processed.h5ad; do not normalise
it again. A control cell and an irradiated target are unpaired observations.
MMD compares populations; it does not validate an individual cell trajectory.

Loss = v12 masked, DEG-weighted MSE + warmed-up weight * conditional MMD^2.
MMD uses a second UNMASKED forward pass (with dropout disabled), biological
columns only, and separate IR-24h / IR-1week populations. Multiple RBF scales
are averaged. The biased V-statistic includes diagonals and is nonnegative
up to numerical error; minibatch MMD is not an unbiased population estimate.
The installed affine decoder is A*input+B: zero-masked MSE gives its A branch
no direct gradient. The unmasked MMD pass trains that branch as well. This is
an additional source of difference from v12, not proof of recovered biology.

Run --mmd_weight 0 as the matched baseline. Both runs must use the same input,
seed, split, model, selection rule and training budget. Default cell splitting
matches v12's intended 80/10/10 design; --split_unit sample holds out mice
(2 train / 1 validation / 1 test per condition for this four-mouse dataset).
Upstream HVGs/normalisation were already fitted before these splits.

Like v12, CUDA runs automatically use DataParallel when multiple GPUs are
visible. Batch sizes are GLOBAL: 32 cells split across two GPUs is normally
16 per GPU. Both expression losses are computed after predictions are gathered,
so timepoint MMD uses the global population, including cross-GPU cell pairs.
Use --no_data_parallel to keep a multi-GPU allocation on the primary GPU only.

AMP overflows skip the unsafe optimizer update and lower the loss scale; clipping
uses a float64 norm to distinguish actual bad gradients from float32 reduction
overflow. Non-finite forward losses and persistent gradient failures still stop
the run. --checkpoint_path can warm-start from saved weights in an interrupted
run when paired with that run's --load_model directory; optimizer state resets.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import logging
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, wasserstein_distance, entropy, ttest_ind
from sklearn.metrics import mean_squared_error, precision_recall_curve, auc

logger = logging.getLogger("scGPT_RT_MMD")
RT_CONDITIONS = ("IR-24h", "IR-1week")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--save_dir', default='./save', help='Parent directory for a new run directory.')
    p.add_argument('--run_name', default=None, help='New subdirectory name; existing directories are refused.')
    p.add_argument('--data_dir', default='./data')
    p.add_argument('--data_name', default='adamson')
    p.add_argument('--data_path', default=None, help='Optional explicit perturb_processed.h5ad path.')
    p.add_argument('--load_model', default='./save/scGPT_human')
    p.add_argument('--checkpoint_path', default=None, help='Optional weight file paired with load_model args.json/vocab.json; weights-only warm start, not an exact resume.')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--eval_batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--schedule_interval', type=int, default=1)
    p.add_argument('--early_stop', type=int, default=15, help='0 disables early stopping.')
    p.add_argument('--log_interval', type=int, default=100)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--no_amp', action='store_true')
    p.add_argument('--max_consecutive_amp_skips', type=int, default=8, help='Stop after this many consecutive non-finite AMP-gradient updates; isolated overflows are skipped safely.')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--no_data_parallel', action='store_true', help='Disable automatic DataParallel on multiple visible CUDA GPUs.')
    p.add_argument('--fast_transformer', action='store_true', help='Use installed scGPT FlashAttention backend on CUDA.')
    p.add_argument('--max_seq_len', type=int, default=1536, help='Training gene subsample; evaluation uses all genes.')
    p.add_argument('--mask_ratio', type=float, default=0.20)
    p.add_argument('--de_top_k', type=int, default=50, help='Train-only Wilcoxon genes per RT timepoint; 0 disables.')
    p.add_argument('--de_weight', type=float, default=5.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--split_seed', type=int, default=1)
    p.add_argument('--split_unit', choices=['cell', 'sample'], default='cell')
    p.add_argument('--sample_key', default='Sample')
    p.add_argument('--mmd_weight', type=float, default=0.1, help='Starting experiment, not a validated optimum; 0 for ablation.')
    p.add_argument('--mmd_warmup_epochs', type=int, default=5)
    p.add_argument('--mmd_min_cells', type=int, default=4)
    p.add_argument('--mmd_max_cells', type=int, default=128)
    p.add_argument('--mmd_bandwidth_scales', type=float, nargs='+', default=[0.5, 1.0, 2.0, 4.0])
    p.add_argument('--eval_mmd_max_cells', type=int, default=512, help='Deterministic sample per timepoint for checkpoint selection.')
    p.add_argument('--selection_metric', choices=['mmd', 'pearson_delta'], default='mmd')
    p.add_argument('--dry_run', action='store_true', help='Prepare and audit data/splits without loading or training a model.')
    a = p.parse_args(argv)
    for key in ['epochs', 'batch_size', 'eval_batch_size', 'schedule_interval', 'log_interval', 'max_consecutive_amp_skips']:
        if getattr(a, key) < 1:
            p.error(f'--{key} must be positive')
    if a.max_seq_len < 3 or not 0 < a.mask_ratio <= 1 or a.lr <= 0:
        p.error('Require max_seq_len >= 3, 0 < mask_ratio <= 1 and lr > 0')
    if not 0 <= a.dropout < 1 or a.mmd_weight < 0 or a.de_top_k < 0 or a.de_weight <= 0:
        p.error('Invalid dropout, MMD weight or DEG setting')
    if a.early_stop < 0 or a.mmd_warmup_epochs < 0:
        p.error('early_stop and mmd_warmup_epochs must be nonnegative')
    if a.mmd_min_cells < 2 or a.mmd_max_cells < a.mmd_min_cells or a.eval_mmd_max_cells < 2:
        p.error('MMD needs at least two cells; max_cells must be >= min_cells')
    if not all(np.isfinite(s) and s > 0 for s in a.mmd_bandwidth_scales):
        p.error('MMD bandwidth scales must be finite and positive')
    if not all(np.isfinite(getattr(a, k)) for k in ['lr', 'mmd_weight', 'de_weight', 'dropout']):
        p.error('Numeric hyperparameters must be finite')
    return a


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_json(path, value):
    # Strict JSON: undefined metrics are null, never non-standard NaN literals.
    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, np.ndarray)):
            return [clean(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (float, np.floating)):
            return float(obj) if np.isfinite(obj) else None
        return obj
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')


def autocast_context(device, enabled):
    return torch.cuda.amp.autocast(enabled=True) if device.type == 'cuda' and enabled else nullcontext()


def unwrap_model(model):
    """Return the underlying model so checkpoints have no DataParallel prefix."""
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def configure_data_parallel(model, device, disable=False):
    """Split tensor forwards by cell; gather before MSE and conditional MMD.

    Call after moving the base model to the primary device, before constructing
    the optimizer. Both training and evaluation keep the returned wrapper.
    This divides activation memory across devices; model/optimizer and gather
    memory are not evenly pooled, so the primary GPU may still need smaller
    batches. The scheduler must allocate the GPUs and make them visible first.
    """
    device = torch.device(device)
    visible = torch.cuda.device_count()
    report = {'parallelism': 'cpu', 'visible_cuda_devices': visible,
              'active_cuda_devices': 0, 'device_ids': []}
    if device.type != 'cuda':
        return model, report
    if visible < 1:
        raise RuntimeError('CUDA selected but no CUDA GPUs are visible')
    primary = device.index if device.index is not None else torch.cuda.current_device()
    if primary < 0 or primary >= visible:
        raise ValueError('Primary CUDA device is outside the visible GPU list')
    device_ids = [primary] + [i for i in range(visible) if i != primary]
    if visible > 1 and not disable:
        model = torch.nn.DataParallel(model, device_ids=device_ids, output_device=primary)
        report.update(parallelism='data_parallel', active_cuda_devices=visible, device_ids=device_ids)
    else:
        report.update(parallelism='single_gpu', active_cuda_devices=1, device_ids=[primary])
    return model, report


def read_vocab(model_dir):
    vocab = json.loads((model_dir / 'vocab.json').read_text())
    if not isinstance(vocab, dict) or sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError('Expected a contiguous gene -> integer pretrained vocab.json')
    original_size = len(vocab)
    for token in ['<pad>', '<cls>', '<eoc>', *RT_CONDITIONS]:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab, original_size


def load_pretrained_weights(model, model_file, original_vocab_size, vocab=None):
    """Preserve old embedding rows when appending RT tokens, and port QKV names."""
    source = torch.load(model_file, map_location='cpu', weights_only=True)
    if 'model_state_dict' in source:
        source = source['model_state_dict']
    destination = model.state_dict()
    usable, ignored, renamed = {}, [], {}
    for source_key, value in source.items():
        key = source_key.removeprefix('module.')
        alternative = key.replace('.self_attn.Wqkv.weight', '.self_attn.in_proj_weight').replace(
            '.self_attn.Wqkv.bias', '.self_attn.in_proj_bias')
        if alternative in destination and key not in destination:
            key = alternative
        # Also allow loading a standard PyTorch checkpoint into the Flash backend.
        alternative = key.replace('.self_attn.in_proj_weight', '.self_attn.Wqkv.weight').replace(
            '.self_attn.in_proj_bias', '.self_attn.Wqkv.bias')
        if alternative in destination and key not in destination:
            key = alternative
        if key != source_key:
            renamed[source_key] = key
        if key == 'encoder.embedding.weight':
            dest = destination[key].clone()
            checkpoint_rows = value.shape[0]
            if checkpoint_rows > original_vocab_size or value.shape[1:] != dest.shape[1:]:
                raise ValueError('Pretrained gene embedding does not match its original vocabulary/architecture')
            # Some local vocabularies already contain RT tokens appended after
            # pretraining. Only an explicitly recognised suffix may lack rows.
            if checkpoint_rows < original_vocab_size:
                allowed = {'IR_24h', 'IR_1week', *RT_CONDITIONS, '<pad>', '<cls>', '<eoc>'}
                suffix = {} if vocab is None else {t: i for t, i in vocab.items()
                                                   if checkpoint_rows <= i < original_vocab_size}
                if len(suffix) != original_vocab_size - checkpoint_rows or not set(suffix) <= allowed:
                    raise ValueError('Vocabulary/checkpoint mismatch outside recognised appended RT/special tokens')
            dest[:checkpoint_rows] = value
            usable[key] = dest
        elif key in destination and value.shape == destination[key].shape:
            usable[key] = value
        else:
            ignored.append(source_key)
    required = [k for k in destination if k.startswith(('encoder.', 'value_encoder.', 'transformer_encoder.'))]
    absent = [k for k in required if k not in usable]
    if absent:
        raise ValueError(f'Cannot safely initialise the pretrained encoder; missing keys: {absent}')
    result = model.load_state_dict(usable, strict=False)
    report = {'loaded_keys': sorted(usable), 'newly_initialised_keys': result.missing_keys,
              'ignored_pretrained_keys': ignored, 'renamed_keys': renamed,
              'supplied_vocab_size': original_vocab_size,
              'preserved_embedding_rows': checkpoint_rows,
              'appended_embedding_rows': destination['encoder.embedding.weight'].shape[0] - checkpoint_rows}
    logger.info('Loaded %d pretrained tensors; %d task-specific tensors initialised afresh.',
                len(usable), len(result.missing_keys))
    return report


def build_model(args, vocab, original_vocab_size, device):
    from scgpt.model import TransformerGenerator
    model_dir = Path(args.load_model)
    cfg = json.loads((model_dir / 'args.json').read_text())
    model = TransformerGenerator(
        len(vocab), cfg['embsize'], cfg['nheads'], cfg['d_hid'], cfg['nlayers'],
        nlayers_cls=cfg['n_layers_cls'], n_cls=1, vocab=vocab,
        dropout=args.dropout, pad_token='<pad>', pad_value=0, pert_pad_id=0,
        use_fast_transformer=args.fast_transformer and device.type == 'cuda')
    checkpoint = Path(args.checkpoint_path) if args.checkpoint_path else model_dir / 'best_model.pt'
    report = load_pretrained_weights(model, checkpoint, original_vocab_size, vocab=vocab)
    report['checkpoint_path'] = str(checkpoint.resolve())
    return model.to(device), report


def train_de_mask(X, obs, train_rows, biological_mask, genes, top_k):
    """Recompute v12's top-DE supervision on training biological columns only."""
    out = np.zeros(X.shape[1], dtype=bool)
    if top_k == 0:
        return out, {}
    import scanpy as sc
    from anndata import AnnData
    bio_indices = np.flatnonzero(biological_mask)
    # Unique column IDs allow duplicate ortholog symbols to retain their original columns.
    ad = AnnData(X=X[train_rows][:, biological_mask].copy(),
                 obs=pd.DataFrame({'condition': pd.Categorical(obs.iloc[train_rows]['condition'].to_numpy())},
                                  index=obs.index[train_rows].astype(str)),
                 var=pd.DataFrame(index=[str(i) for i in bio_indices]))
    sc.tl.rank_genes_groups(ad, groupby='condition', groups=list(RT_CONDITIONS), reference='ctrl',
                           method='wilcoxon', n_genes=min(top_k, len(bio_indices)), use_raw=False)
    selected = {}
    for cond in RT_CONDITIONS:
        cols = np.asarray(ad.uns['rank_genes_groups']['names'][cond], dtype=int)
        # v12 weighted all columns with a selected gene symbol/vocab ID.
        selected[cond] = [{'column': int(i), 'gene': genes[i]} for i in cols]
        out |= np.isin(genes, [genes[i] for i in cols]) & biological_mask
    return out, selected


def forward_values(model, ids, values, flags):
    return model(ids, values, flags, src_key_padding_mask=torch.zeros_like(values, dtype=torch.bool),
                 CLS=False, CCE=False, MVC=False, ECS=False)['mlm_output']


@torch.no_grad()
def optimizer_step_with_grad_guard(model, optimizer, scaler, max_norm=1.0):
    """Clip finite gradients robustly, or let enabled AMP skip/back off.

    unscale_ records NaN/Inf for GradScaler.step(), which then skips the optimizer
    update. Raising from clip_grad_norm_ before step/update prevents this normal
    AMP recovery. Do not clip non-finite gradients or apply them with AMP off.
    Compute the norm in float64: finite float32 gradient elements can have an
    overflowing float32 sum of squares. This is distinct from actual bad grads.
    """
    if not np.isfinite(max_norm) or max_norm <= 0:
        raise ValueError('max_norm must be finite and positive')
    scale_before = float(scaler.get_scale())
    scaler.unscale_(optimizer)
    entries = [(name, parameter.grad) for name, parameter in unwrap_model(model).named_parameters()
               if parameter.grad is not None]
    if not entries:
        raise RuntimeError('No gradients were produced for the optimizer update')
    if any(gradient.is_sparse for _, gradient in entries):
        raise RuntimeError('This scGPT/Adam gradient guard expects dense gradients')
    values = [gradient for _, gradient in entries]
    primary = values[0].device
    norms = [torch.linalg.vector_norm(value.detach(), ord=2, dtype=torch.float64).to(primary)
             for value in values]
    total_norm = torch.linalg.vector_norm(torch.stack(norms), ord=2)
    info = {'stepped': False, 'gradient_norm': float(total_norm.item()),
            'amp_scale_before': scale_before, 'amp_scale_after': scale_before,
            'nonfinite_gradients': []}
    if not np.isfinite(info['gradient_norm']):
        # Diagnose only on the exceptional path; do not scan every tensor twice
        # on normal updates. The scaler's unscale_ already recorded bad elements.
        bad = [name for (name, _), value in zip(entries, values)
               if not torch.isfinite(value).all()]
        info['nonfinite_gradients'] = bad
        if not bad:
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError('Gradient norm overflowed even in float64; optimizer was not updated')
        if not scaler.is_enabled():
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f'Non-finite gradients with AMP disabled; optimizer was not updated: {bad[:8]}')
        # GradScaler will skip the unsafe step using unscale_'s recorded flags.
        # Let it reduce the scale before processing the next batch.
        # Clear grads first as an additional safeguard: Adam has no gradients
        # to apply even if the scaler did not flag an unexpected overflow
        # produced during unscaling. Its recorded flags survive zero_grad.
        optimizer.zero_grad(set_to_none=True)
        scaler.step(optimizer)
        scaler.update()
        info['amp_scale_after'] = float(scaler.get_scale())
        if not 0 < info['amp_scale_after'] < scale_before:
            raise FloatingPointError('AMP overflow did not produce a positive, reduced scale; stopping')
        return info
    coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    for _, gradient in entries:
        gradient.mul_(coefficient.to(device=gradient.device, dtype=gradient.dtype))
    scaler.step(optimizer)
    scaler.update()
    info.update(stepped=True, amp_scale_after=float(scaler.get_scale()))
    return info


def train_epoch(model, loader, optimizer, scaler, device, args, epoch, gene_ids, bio_mask, de_mask):
    model.train()
    ids = torch.as_tensor(gene_ids, dtype=torch.long, device=device)
    bio = torch.as_tensor(bio_mask, dtype=torch.bool, device=device)
    de = torch.as_tensor(de_mask, dtype=torch.bool, device=device)
    dummy_cols, bio_cols = torch.where(~bio)[0], torch.where(bio)[0]
    # Keep masking/subsampling reproducible across weight-zero and MMD experiments.
    generator = torch.Generator(device=device).manual_seed(args.seed + epoch * 1009)
    coefficient = warmup_mmd_weight(epoch, args.mmd_weight, args.mmd_warmup_epochs)
    sums = {'loss': 0.0, 'masked_mse': 0.0, 'mmd': 0.0, 'weighted_mmd': 0.0}
    used, skipped = {c: 0 for c in RT_CONDITIONS}, {c: 0 for c in RT_CONDITIONS}
    updates, amp_skips, consecutive_skips = 0, 0, 0
    for step, batch in enumerate(loader):
        batch = batch.to(device)
        B = batch.y.shape[0]
        values = batch.x[:, 0].reshape(B, -1)
        flags = batch.x[:, 1].long().reshape(B, -1)
        cols = torch.arange(len(ids), device=device)
        if len(cols) > args.max_seq_len:
            selected = bio_cols[torch.randperm(len(bio_cols), generator=generator, device=device)
                                [:args.max_seq_len - len(dummy_cols)]]
            cols = torch.cat([dummy_cols, selected])
            cols = cols[torch.randperm(len(cols), generator=generator, device=device)]
        inp, target, cond_flags = values[:, cols], batch.y[:, cols], flags[:, cols]
        tokens = ids[cols].expand(B, -1)
        mask = ((torch.rand(inp.shape, generator=generator, device=device) < args.mask_ratio)
                | de[cols].expand(B, -1)) & bio[cols].expand(B, -1)
        weights = torch.where(de[cols], args.de_weight, 1.0)
        masked = inp.masked_fill(mask, 0.0)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, not args.no_amp):
            pred = forward_values(model, tokens, masked, cond_flags)
        # Float32 loss arithmetic, including under mixed precision.
        mse = (((pred.float() - target.float()).square() * weights) * mask).sum() / mask.sum().clamp_min(1)
        if not torch.isfinite(mse):
            raise FloatingPointError(f'Non-finite masked MSE at epoch {epoch}, batch {step + 1}; optimizer was not updated')
        # Backprop each objective separately to avoid holding two transformer graphs.
        scaler.scale(mse).backward()
        mmd = mse.detach() * 0.0
        if coefficient > 0:
            # Evaluate the same unmasked mapping used at inference, retaining gradients.
            # Dropout-generated variance is not rewarded as biological heterogeneity.
            model.eval()
            with autocast_context(device, not args.no_amp):
                unmasked_pred = forward_values(model, tokens, inp, cond_flags)
            model.train()
            mmd, diagnostics = conditional_mmd_loss(
                unmasked_pred, target, batch.pert, bio[cols],
                min_cells=args.mmd_min_cells, max_cells=args.mmd_max_cells,
                bandwidth_scales=args.mmd_bandwidth_scales)
            if not torch.isfinite(mmd):
                raise FloatingPointError(f'Non-finite MMD at epoch {epoch}, batch {step + 1}; optimizer was not updated')
            scaler.scale(coefficient * mmd).backward()
            # Counts explicitly show how often minority timepoint batches were usable.
            for cond in RT_CONDITIONS:
                count = sum(c == cond for c in batch.pert)
                used[cond] += int(count >= args.mmd_min_cells)
                skipped[cond] += int(count < args.mmd_min_cells)
        if not torch.isfinite(mse) or not torch.isfinite(mmd):
            raise FloatingPointError('Non-finite training loss; stopping before optimizer update')
        update = optimizer_step_with_grad_guard(model, optimizer, scaler, max_norm=1.0)
        if update['stepped']:
            updates += 1
            consecutive_skips = 0
        else:
            amp_skips += 1
            consecutive_skips += 1
            logger.warning('Epoch %d batch %d/%d: skipped unsafe AMP update; scale %g -> %g; '
                           'masked MSE %.6f, MMD %.6f; non-finite gradients in %s',
                           epoch, step + 1, len(loader), update['amp_scale_before'], update['amp_scale_after'],
                           mse.item(), mmd.item(), update['nonfinite_gradients'][:8])
            if consecutive_skips >= args.max_consecutive_amp_skips:
                raise FloatingPointError(f'{consecutive_skips} consecutive AMP updates overflowed at epoch {epoch}; '
                                         'stopping for investigation, with unsafe updates skipped')
        sums['masked_mse'] += mse.item()
        sums['mmd'] += mmd.item()
        sums['weighted_mmd'] += coefficient * mmd.item()
        sums['loss'] += mse.item() + coefficient * mmd.item()
        if (step + 1) % args.log_interval == 0:
            logger.info('Epoch %d batch %d/%d: masked MSE %.5f, MMD %.5f, lambda %.4g, '
                        'gradient norm %.5g, AMP scale %.5g, skipped updates %d',
                        epoch, step + 1, len(loader), mse.item(), mmd.item(), coefficient,
                        update['gradient_norm'], update['amp_scale_after'], amp_skips)
    if len(loader) == 0:
        raise ValueError('Empty training loader')
    summary = {key: value / len(loader) for key, value in sums.items()}
    summary.update({'mmd_coefficient': coefficient, 'mmd_eligible_batches': used, 'mmd_skipped_batches': skipped})
    summary.update({'optimizer_updates': updates, 'amp_skipped_batches': amp_skips,
                    'amp_skip_fraction': amp_skips / len(loader), 'amp_scale_last': float(scaler.get_scale()),
                    'loss_average_includes_skipped_batches': True})
    if updates == 0:
        raise FloatingPointError('No safe optimizer updates completed in this epoch')
    if coefficient > 0 and any(used[c] == 0 for c in RT_CONDITIONS):
        raise ValueError('No usable MMD batches for a timepoint. Increase batch_size or lower mmd_min_cells.')
    return summary


@torch.no_grad()
def evaluate_predictions(model, loader, device, args, gene_ids):
    model.eval()
    ids = torch.as_tensor(gene_ids, device=device, dtype=torch.long)
    collected = {k: [] for k in ['pred', 'truth', 'pert_cat', 'row_id', 'source_row_id']}
    for batch in loader:
        batch = batch.to(device)
        B = batch.y.shape[0]
        values = batch.x[:, 0].reshape(B, -1)
        flags = batch.x[:, 1].long().reshape(B, -1)
        with autocast_context(device, not args.no_amp):
            pred = forward_values(model, ids.expand(B, -1), values, flags)
        if pred.shape != batch.y.shape or pred.shape[1] != len(gene_ids):
            raise ValueError('Prediction/gene dimensions differ; refusing silent truncation')
        if not torch.isfinite(pred).all():
            raise FloatingPointError('Non-finite evaluation prediction')
        collected['pred'].append(pred.float().cpu().numpy())
        collected['truth'].append(batch.y.cpu().numpy())
        collected['pert_cat'].extend(batch.pert)
        for key in ['row_id', 'source_row_id']:
            collected[key].append(getattr(batch, key).cpu().numpy().reshape(-1))
    return {k: np.asarray(v) if k == 'pert_cat' else np.concatenate(v) for k, v in collected.items()}


def full_metrics(result, biological_mask, ctrl_mean, bandwidths, args):
    pred, truth = result['pred'][:, biological_mask], result['truth'][:, biological_mask]
    labels = result['pert_cat']
    control = truth[labels == 'ctrl']
    metrics = {}
    for cond in RT_CONDITIONS:
        p, q = pred[labels == cond], truth[labels == cond]
        if min(len(p), len(q), len(control)) < 2:
            raise ValueError(f'Evaluation needs >=2 cells for {cond} and ctrl')
        m = compute_metrics_no_auprc(p, q, ctrl_mean, seed=args.seed)
        m['AUPRC'], m['AUPRC-positive-genes'], _ = compute_auprc_trapezoidal(p, q, control, ctrl_mean)
        # Hold both population samples and the TRAIN-fitted bandwidth fixed over epochs.
        rng = np.random.default_rng(args.seed)
        pi = rng.choice(len(p), min(len(p), args.eval_mmd_max_cells), replace=False)
        qi = rng.choice(len(q), min(len(q), args.eval_mmd_max_cells), replace=False)
        m['MMD2'] = rbf_mmd2(torch.from_numpy(p[pi]), torch.from_numpy(q[qi]),
                             bandwidth_scales=args.mmd_bandwidth_scales, bandwidth=bandwidths[cond]).item()
        vp, vq = p.var(axis=0, ddof=1, dtype=np.float64), q.var(axis=0, ddof=1, dtype=np.float64)
        m['Variance-retained-percent'] = 100.0 * vp.sum() / vq.sum() if vq.sum() > 0 else float('nan')
        eligible = vq > 1e-8
        m['Median-gene-variance-ratio'] = float(np.median(vp[eligible] / vq[eligible])) if eligible.any() else float('nan')
        m['Predicted-total-variance'] = float(vp.sum())
        m['Observed-total-variance'] = float(vq.sum())
        m['Pearson-mean'] = float(pearsonr(p.mean(0), q.mean(0))[0]) if np.std(p.mean(0)) > 1e-8 else 0.0
        # Descriptive top-20 response correlations, matching scGenePT's report.
        # Keep the existing all-gene Pearson/delta values and checkpoint criteria.
        pearson_metrics = compute_pearson_metrics(p, q, ctrl_mean, top_k=20)
        m['Pearson-DE'] = float(pearson_metrics['pearson_de'])
        m['PCC-delta-DE'] = float(pearson_metrics['pearson_delta_de'])
        m['n_cells'] = len(q)
        metrics[cond] = m
    average_keys = [k for k in metrics[RT_CONDITIONS[0]] if k not in ['n_cells', 'AUPRC-positive-genes']]
    metrics['average'] = {k: float(np.mean([metrics[c][k] for c in RT_CONDITIONS])) for k in average_keys}
    return metrics


def compute_pearson_metrics(pred, truth, ctrl_mean, top_k=20):
    pred_mean = pred.mean(axis=0)
    truth_mean = truth.mean(axis=0)
    p_all = np.corrcoef(pred_mean, truth_mean)[0, 1] if len(pred_mean) > 1 else 0.0
    pred_delta = pred_mean - ctrl_mean
    truth_delta = truth_mean - ctrl_mean
    p_delta = np.corrcoef(pred_delta, truth_delta)[0, 1] if len(pred_delta) > 1 else 0.0
    top_k = min(top_k, len(truth_delta))
    de_idx = np.argsort(np.abs(truth_delta))[-top_k:]
    p_de = np.corrcoef(pred_mean[de_idx], truth_mean[de_idx])[0, 1] if len(de_idx) > 1 else 0.0
    p_delta_de = (
        np.corrcoef(pred_delta[de_idx], truth_delta[de_idx])[0, 1]
        if len(de_idx) > 1
        else 0.0
    )
    return {
        "pearson": p_all,
        "pearson_de": p_de,
        "pearson_delta": p_delta,
        "pearson_delta_de": p_delta_de,
    }


def log_pearson_metrics_block(title, metrics, target_conditions):
    """Log per-condition and average Pearson-style metrics."""
    logger.info("%s", title)
    for cond in target_conditions:
        if cond not in metrics:
            continue
        m = metrics[cond]
        logger.info(
            "%-10s -> Pearson: %.4f | DE: %.4f | Delta: %.4f | DE_Delta: %.4f",
            cond,
            m["pearson"],
            m["pearson_de"],
            m["pearson_delta"],
            m["pearson_delta_de"],
        )
    if metrics.get("average"):
        m = metrics["average"]
        logger.info(
            "%-10s -> Pearson: %.4f | DE: %.4f | Delta: %.4f | DE_Delta: %.4f",
            "AVERAGE",
            m["pearson"],
            m["pearson_de"],
            m["pearson_delta"],
            m["pearson_delta_de"],
        )


def log_eight_metrics_block(title, metrics, target_conditions, note=None):
    """Log the eight full perturbation-prediction metrics."""
    logger.info("%s", title)
    if note:
        logger.info("%s", note)
    for cond in target_conditions:
        if cond not in metrics:
            continue
        m = metrics[cond]
        logger.info(
            "%-10s -> MSE: %.4f | PCC-delta: %.4f | E-dist: %.4f | "
            "Wasserstein: %.4f | KL: %.4f | Common-DEGs: %.4f | "
            "AUPRC: %.4f | Local-E: %.4f",
            cond,
            m["MSE"],
            m["PCC-delta"],
            m["E-distance"],
            m["Wasserstein"],
            m["KL-divergence"],
            m["Common-DEGs"],
            m["AUPRC"],
            m["Local-E-distance"],
        )
    if metrics.get("average"):
        m = metrics["average"]
        logger.info(
            "%-10s -> MSE: %.4f | PCC-delta: %.4f | E-dist: %.4f | "
            "Wasserstein: %.4f | KL: %.4f | Common-DEGs: %.4f | "
            "AUPRC: %.4f | Local-E: %.4f",
            "AVERAGE",
            m["MSE"],
            m["PCC-delta"],
            m["E-distance"],
            m["Wasserstein"],
            m["KL-divergence"],
            m["Common-DEGs"],
            m["AUPRC"],
            m["Local-E-distance"],
        )


def log_metrics(metrics, label):
    """Print scGenePT-style metric blocks without changing selection or training."""
    logger.info('\n%s [%s] %s', '-' * 20, label, '-' * 20)
    pearson_metrics = {
        cond: {'pearson': m['Pearson-mean'], 'pearson_de': m['Pearson-DE'],
               'pearson_delta': m['PCC-delta'], 'pearson_delta_de': m['PCC-delta-DE']}
        for cond, m in metrics.items()
    }
    log_pearson_metrics_block('Pearson metrics:', pearson_metrics, RT_CONDITIONS)
    if label.lower().startswith('test'):
        title = 'TEST SET FULL EIGHT METRICS'
    else:
        title = 'Full eight metrics on validation set:'
    log_eight_metrics_block(title, metrics, RT_CONDITIONS)
    logger.info('MMD and heterogeneity metrics:')
    for cond in [*RT_CONDITIONS, 'average']:
        m = metrics[cond]
        logger.info('%-10s -> MMD2: %.5f | variance retained: %.2f%%',
                    'AVERAGE' if cond == 'average' else cond,
                    m['MMD2'], m['Variance-retained-percent'])
    logger.info('%s', '-' * 64)



def plot_results(result, genes, bio_mask, ctrl_mean, save_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bio_genes = np.asarray(genes)[bio_mask]
    for cond in RT_CONDITIONS:
        rows = result['pert_cat'] == cond
        p, q = result['pred'][rows][:, bio_mask], result['truth'][rows][:, bio_mask]
        pd_, qd = p.mean(0) - ctrl_mean, q.mean(0) - ctrl_mean
        top = np.argsort(np.abs(qd))[-min(20, len(qd)):]
        top = top[np.argsort(qd[top])]
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
        x = np.arange(len(top))
        axes[0].bar(x - .18, qd[top], .36, label='Observed')
        axes[0].bar(x + .18, pd_[top], .36, label='Predicted')
        axes[0].set_xticks(x, bio_genes[top], rotation=90)
        axes[0].set_ylabel('Mean expression change from training controls')
        axes[0].set_title(f'{cond}: largest observed mean changes')
        axes[0].legend()
        vp, vq = p.var(0, ddof=1), q.var(0, ddof=1)
        axes[1].scatter(vq, vp, s=7, alpha=.4)
        limit = max(vq.max(), vp.max())
        axes[1].plot([0, limit], [0, limit], '--', color='grey')
        axes[1].set(xlabel='Observed variance across cells', ylabel='Predicted variance across cells',
                    title=f'{cond}: biological gene variances')
        fig.tight_layout()
        fig.savefig(save_dir / f'{cond}_mean_and_variance.png', dpi=160)
        plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', stream=sys.stdout)
    seed_everything(args.seed)
    data_path = Path(args.data_path) if args.data_path else Path(args.data_dir) / args.data_name / 'perturb_processed.h5ad'
    model_dir = Path(args.load_model)
    checkpoint = Path(args.checkpoint_path) if args.checkpoint_path else model_dir / 'best_model.pt'
    for path in [data_path, model_dir / 'vocab.json', model_dir / 'args.json', checkpoint]:
        if not path.is_file():
            raise FileNotFoundError(path)
    name = args.run_name or f'v13_{args.data_name}_mmd{args.mmd_weight:g}_{time.strftime("%Y%m%d-%H%M%S")}'
    if Path(name).name != name:
        raise ValueError('run_name must be one directory name')
    save_dir = Path(args.save_dir) / name
    save_dir.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(save_dir / 'run.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(handler)
    logger.info('Training revision: scgpt-v13-gradguard-20261018')
    write_json(save_dir / 'run_args.json', vars(args))
    architecture = json.loads((model_dir / 'args.json').read_text())
    architecture['dropout'] = args.dropout
    write_json(save_dir / 'args.json', architecture)
    shutil.copy2(Path(__file__), save_dir / Path(__file__).name)
    vocab, original_vocab_size = read_vocab(model_dir)
    write_json(save_dir / 'vocab.json', vocab)
    import scanpy as sc
    from torch_geometric.loader import DataLoader
    adata = sc.read_h5ad(data_path)
    X, obs, genes, bio_mask, data_report = prepare_expression(adata, vocab)
    del adata
    splits = split_rows(obs, unit=args.split_unit, seed=args.split_seed, sample_key=args.sample_key)
    datasets = {name: RTCellDataset(X, obs, rows, seed=args.seed + i)
                for i, (name, rows) in enumerate(splits.items())}
    obs['split'] = ''
    for split, rows in splits.items():
        obs.iloc[rows, obs.columns.get_loc('split')] = split
        metadata = obs.iloc[rows].copy()
        metadata['row_id'] = rows
        metadata['source_row_id'] = datasets[split].source_rows
        metadata['source_cell_id'] = obs.index[datasets[split].source_rows].to_numpy()
        metadata.to_csv(save_dir / f'{split}_metadata.csv', index_label='cell_id')
        np.save(save_dir / f'{split}_expression.npy', X[rows])
    write_json(save_dir / 'gene_names.json', genes)
    np.save(save_dir / 'biological_gene_mask.npy', bio_mask)
    split_counts = pd.crosstab(obs['split'], obs['condition']).to_dict(orient='index')
    data_report.update({'input_path': str(data_path.resolve()), 'input_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
                        'split_unit': args.split_unit, 'split_counts': split_counts,
                        'upstream_feature_selection': 'Input HVGs/normalisation were prepared before these splits.',
                        'pairing': 'Fixed random control from same split; targets are unpaired observations.'})
    write_json(save_dir / 'data_audit.json', data_report)
    logger.info('Data audit: %s', data_report)
    if args.split_unit == 'cell':
        logger.warning('Cell split is within-mouse evaluation, not held-out-mouse generalisation. Use --split_unit sample for mouse holdout.')
    logger.info('Local-E and trapezoidal AUPRC retain v12 definitions; AUPRC labels use uncorrected cell-level Welch p<0.05, not mouse-level inference.')
    de_mask, de_details = train_de_mask(X, obs, splits['train'], bio_mask, genes, args.de_top_k)
    write_json(save_dir / 'training_de_genes.json', de_details)
    bandwidths = fit_mmd_bandwidths(X[splits['train']], obs.iloc[splits['train']]['condition'].to_numpy(), bio_mask,
                                   max_cells=256, seed=args.seed)
    if set(bandwidths) != set(RT_CONDITIONS):
        raise ValueError('Training data must support a bandwidth for both RT conditions')
    write_json(save_dir / 'validation_mmd_bandwidths.json', bandwidths)
    ctrl_rows = splits['train'][obs.iloc[splits['train']]['condition'].to_numpy() == 'ctrl']
    ctrl_mean = X[ctrl_rows][:, bio_mask].mean(0)
    if args.dry_run:
        logger.info('Dry run complete: %s', save_dir.resolve())
        return save_dir
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if device.type == 'cpu':
        logger.info('CPU selected; full-size scGPT training can be slow.')
    model, loading_report = build_model(args, vocab, original_vocab_size, device)
    write_json(save_dir / 'pretrained_loading.json', loading_report)
    model, parallel_report = configure_data_parallel(model, device, disable=args.no_data_parallel)
    parallel_report.update({'global_train_batch_size': args.batch_size,
                            'global_eval_batch_size': args.eval_batch_size,
                            'mmd_population': 'Gathered global batch, separately by RT condition.'})
    write_json(save_dir / 'parallelism.json', parallel_report)
    logger.info('Parallelism: %s', parallel_report)
    if parallel_report['active_cuda_devices'] > 1:
        logger.info('DataParallel distributes global batch %d over %d GPUs; MMD is computed after gather.',
                    args.batch_size, parallel_report['active_cuda_devices'])
    train_loader = DataLoader(datasets['train'], batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed), num_workers=0)
    val_loader = DataLoader(datasets['val'], batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(datasets['test'], batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    gene_ids = np.asarray([vocab[g] for g in genes], dtype=np.int64)
    np.save(save_dir / 'gene_ids.npy', gene_ids)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.schedule_interval, gamma=0.9)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda' and not args.no_amp)
    best = {'mmd': float('inf'), 'pearson_delta': -float('inf')}
    best_epochs, history, patience = {}, [], 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        training = train_epoch(model, train_loader, optimizer, scaler, device, args, epoch, gene_ids, bio_mask, de_mask)
        validation = evaluate_predictions(model, val_loader, device, args, gene_ids)
        metrics = full_metrics(validation, bio_mask, ctrl_mean, bandwidths, args)
        log_metrics(metrics, f'Validation epoch {epoch}')
        candidates = {'mmd': metrics['average']['MMD2'], 'pearson_delta': metrics['average']['PCC-delta']}
        selected_improved = False
        for key, score in candidates.items():
            if not np.isfinite(score):
                raise FloatingPointError(f'Undefined validation selection metric: {key}')
            improved = score < best[key] if key == 'mmd' else score > best[key]
            if improved:
                best[key], best_epochs[key] = score, epoch
                torch.save(unwrap_model(model).state_dict(), save_dir / f'best_{key}_model.pt')
                selected_improved |= key == args.selection_metric
        patience = 0 if selected_improved else patience + 1
        history.append({'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], 'training': training,
                        'validation': metrics, 'seconds': time.time() - start})
        write_json(save_dir / 'training_history.json', history)
        logger.info('Epoch %d training: %s (%.1fs)', epoch, training, time.time() - start)
        scheduler.step()
        # Allow warm-up to finish before patience can stop an MMD experiment.
        if args.early_stop and patience >= args.early_stop and epoch >= args.mmd_warmup_epochs:
            logger.info('Early stopping on validation %s at epoch %d', args.selection_metric, epoch)
            break
    selected_path = save_dir / f'best_{args.selection_metric}_model.pt'
    shutil.copy2(selected_path, save_dir / 'best_model.pt')
    unwrap_model(model).load_state_dict(torch.load(selected_path, map_location=device, weights_only=True))
    write_json(save_dir / 'checkpoint_selection.json', {'selection_metric': args.selection_metric,
                                                      'best_values': best, 'best_epochs': best_epochs})
    # Test the preselected checkpoint once. Never choose weight/epoch using test data.
    result = evaluate_predictions(model, test_loader, device, args, gene_ids)
    np.savez_compressed(save_dir / 'test_results.npz', **result)
    metrics = full_metrics(result, bio_mask, ctrl_mean, bandwidths, args)
    write_json(save_dir / 'test_metrics_full.json', metrics)
    log_metrics(metrics, 'Test')
    plot_results(result, genes, bio_mask, ctrl_mean, save_dir)
    logger.info('Run complete: %s', save_dir.resolve())
    return save_dir


"""RT expression and cell loaders with explicit, disjoint row assignments.

These helpers retain the GEARS/scGPT two-column node representation without
using GEARS condition-level graph caches.  Duplicate biological symbols are
preserved because the supplied matrix has already been log-normalised.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


RT_CONDITIONS = ("IR-24h", "IR-1week")
_RT_ALIASES = {
    "ctrl": "ctrl",
    "IR_24h": "IR-24h",
    "IR-24h": "IR-24h",
    "IR_1week": "IR-1week",
    "IR-1week": "IR-1week",
}
_RT_DUMMY_NAMES = {"IR_24h", "IR-24h", "IR_1week", "IR-1week"}


def _canonical_conditions(obs):
    """Return a copied observation frame with unambiguous RT labels."""
    if "condition" not in obs:
        raise ValueError("Observation metadata must contain a 'condition' column.")
    result = obs.copy()
    raw = result["condition"].astype("string").str.strip()
    unknown = sorted(raw[~raw.isin(_RT_ALIASES)].dropna().unique().tolist())
    if raw.isna().any() or unknown:
        raise ValueError(f"Missing or unsupported RT condition labels: {unknown}")
    result["condition"] = raw.map(_RT_ALIASES).astype(str)
    result["condition_name"] = result["condition"]
    if set(result["condition"]) != {"ctrl", *RT_CONDITIONS}:
        raise ValueError("Expected ctrl, IR-24h and IR-1week cells in the dataset.")
    return result


def prepare_expression(adata, vocab_tokens):
    """Prepare expression without changing the supplied AnnData object.

    Exclude biological columns absent from the pretrained vocabulary rather
    than encoding all of them as the padding token.  The caller must add the
    returned two RT tokens to its vocabulary before building the model.
    """
    if "gene_name" not in adata.var:
        raise ValueError("adata.var must contain the existing 'gene_name' annotation.")
    obs = _canonical_conditions(adata.obs)
    names_raw = adata.var["gene_name"]
    if names_raw.isna().any():
        raise ValueError("gene_name contains missing entries.")
    names = names_raw.astype(str).to_numpy()
    var_names = np.asarray(adata.var_names.astype(str))
    vocabulary = set(vocab_tokens)
    dummy = np.isin(names, list(_RT_DUMMY_NAMES)) | np.isin(var_names, list(_RT_DUMMY_NAMES))
    biological = ~dummy
    in_vocabulary = np.fromiter((name in vocabulary for name in names), dtype=bool, count=len(names))
    keep = biological & in_vocabulary
    if not keep.any():
        raise ValueError("No biological gene columns match the supplied scGPT vocabulary.")
    selected = adata.X[:, keep]
    selected = selected.toarray() if sparse.issparse(selected) else np.asarray(selected)
    expression = np.asarray(selected, dtype=np.float32)
    if not np.isfinite(expression).all():
        raise ValueError("Expression contains non-finite values.")
    flags = np.column_stack([
        obs["condition"].eq(condition).to_numpy(dtype=np.float32)
        for condition in RT_CONDITIONS
    ])
    X = np.ascontiguousarray(np.column_stack([expression, flags]), dtype=np.float32)
    kept_names = names[keep].tolist()
    gene_counts = pd.Series(kept_names, dtype=str).value_counts()
    duplicated = gene_counts[gene_counts > 1]
    duplicate_excess = int((duplicated - 1).sum())
    if duplicate_excess:
        warnings.warn(
            f"Preserving {duplicate_excess} duplicate human-symbol columns across "
            f"{len(duplicated)} symbols; post-log expression is not aggregated.",
            UserWarning,
        )
    genes = kept_names + list(RT_CONDITIONS)
    biological_mask = np.r_[np.ones(len(kept_names), dtype=bool), [False, False]]
    oov = names[biological & ~in_vocabulary]
    report = {
        "n_cells": int(adata.n_obs),
        "input_features": int(adata.n_vars),
        "removed_existing_timepoint_columns": int(dummy.sum()),
        "removed_timepoint_names": names[dummy].tolist(),
        "biological_features_before_vocab_filter": int(biological.sum()),
        "oov_biological_columns_removed": int(len(oov)),
        "oov_biological_symbols": sorted(set(oov.tolist())),
        "oov_loss_percent_of_biological_columns": float(100 * len(oov) / biological.sum()),
        "retained_biological_columns": len(kept_names),
        "retained_unique_biological_symbols": int(len(gene_counts)),
        "duplicate_biological_columns_preserved": duplicate_excess,
        "duplicated_biological_symbol_counts": {str(k): int(v) for k, v in duplicated.items()},
        "timepoint_tokens": list(RT_CONDITIONS),
        "output_features": len(genes),
    }
    return X, obs, genes, biological_mask, report


def split_rows(obs, unit="cell", seed=1, sample_key="Sample"):
    """Return disjoint row positions, stratified by RT condition.

    Cell mode uses 80/10/10 and permits mice in multiple subsets.  Sample mode
    requires four biological samples per condition and assigns 2/1/1 samples;
    its cell fractions depend on the number of cells in each mouse.
    """
    obs = _canonical_conditions(obs)
    rows = np.arange(len(obs), dtype=np.int64)
    if unit == "cell":
        train, remaining = train_test_split(
            rows, test_size=0.20, random_state=seed, stratify=obs["condition"]
        )
        val, test = train_test_split(
            remaining, test_size=0.50, random_state=seed,
            stratify=obs.iloc[remaining]["condition"],
        )
        splits = {"train": train, "val": val, "test": test}
    elif unit == "sample":
        if sample_key not in obs or obs[sample_key].isna().any():
            raise ValueError(f"Sample split requires complete metadata in {sample_key!r}.")
        sample_names = obs[sample_key].astype(str)
        sample_conditions = pd.DataFrame({
            "sample": sample_names.to_numpy(), "condition": obs["condition"].to_numpy()
        }).groupby("sample")["condition"].nunique()
        if (sample_conditions != 1).any():
            raise ValueError("Each sample must belong to exactly one RT condition.")
        rng = np.random.default_rng(seed)
        chosen = {"train": [], "val": [], "test": []}
        for condition in ("ctrl", *RT_CONDITIONS):
            samples = sorted(sample_names[obs["condition"].eq(condition)].unique())
            if len(samples) != 4:
                raise ValueError(
                    f"Sample split expects four mice per condition; {condition} has {len(samples)}."
                )
            samples = rng.permutation(samples)
            chosen["train"].extend(samples[:2])
            chosen["val"].append(samples[2])
            chosen["test"].append(samples[3])
        splits = {
            key: rows[sample_names.isin(samples).to_numpy()]
            for key, samples in chosen.items()
        }
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            if set(chosen[left]) & set(chosen[right]):
                raise AssertionError("Biological samples overlap between splits.")
    else:
        raise ValueError("Split unit must be 'cell' or 'sample'.")
    splits = {key: np.sort(np.asarray(value, dtype=np.int64)) for key, value in splits.items()}
    combined = np.concatenate(list(splits.values()))
    if len(combined) != len(rows) or not np.array_equal(np.sort(combined), rows):
        raise AssertionError("Splits must contain each dataset row exactly once.")
    for name, indices in splits.items():
        if set(obs.iloc[indices]["condition"]) != {"ctrl", *RT_CONDITIONS}:
            raise ValueError(f"The {name} split does not contain all three conditions.")
    return splits


class RTCellDataset(Dataset):
    """GEARS-compatible cells with deterministic, within-split control pairing.

    Every target row occurs once.  RT targets are randomly paired to control
    inputs from the same split, with replacement.  Control targets use their
    own expression.  These are unpaired population observations, not measured
    pre/post-treatment trajectories.
    """

    def __init__(self, X, obs, indices, seed):
        self.X = np.asarray(X, dtype=np.float32)
        self.obs = _canonical_conditions(obs)
        self.indices = np.asarray(indices, dtype=np.int64)
        if self.X.ndim != 2 or len(self.X) != len(self.obs) or self.X.shape[1] < 3:
            raise ValueError("X must match obs and end with the two RT flag columns.")
        if self.indices.ndim != 1 or not len(self.indices):
            raise ValueError("Dataset indices must be a nonempty one-dimensional array.")
        if len(np.unique(self.indices)) != len(self.indices):
            raise ValueError("Target row indices must be unique.")
        if self.indices.min() < 0 or self.indices.max() >= len(self.X):
            raise ValueError("Dataset row indices are out of bounds.")
        self.conditions = self.obs["condition"].to_numpy()
        expected_flags = np.column_stack([
            self.conditions == condition for condition in RT_CONDITIONS
        ]).astype(np.float32)
        if not np.array_equal(self.X[:, -2:], expected_flags):
            raise ValueError("The final two X columns must be IR-24h and IR-1week indicators.")
        controls = self.indices[self.conditions[self.indices] == "ctrl"]
        if not len(controls):
            raise ValueError("Every dataset split needs its own control cells.")
        rng = np.random.default_rng(seed)
        self.source_rows = self.indices.copy()
        irradiated = self.conditions[self.indices] != "ctrl"
        self.source_rows[irradiated] = rng.choice(controls, size=int(irradiated.sum()), replace=True)
        if not np.isin(self.source_rows, self.indices).all():
            raise AssertionError("Input control rows must belong to the target split.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = int(self.indices[index])
        source = int(self.source_rows[index])
        condition = str(self.conditions[row])
        x = np.zeros((self.X.shape[1], 2), dtype=np.float32)
        x[:, 0] = self.X[source]
        x[-2:, 0] = 0.0
        if condition in RT_CONDITIONS:
            x[-2 + RT_CONDITIONS.index(condition), 1] = 1.0
        return Data(
            x=torch.from_numpy(x),
            y=torch.from_numpy(self.X[row:row + 1].copy()),
            pert=condition,
            row_id=row,
            source_row_id=source,
        )


"""Conditional expression-distribution MMD helpers for scGPT v13.

No correspondence between individual predicted and observed cells is assumed.
The selected gene coordinates must be identical, in the same order, for all
cells. Never zero the coordinates using independent cell-specific masks.
"""
from contextlib import nullcontext

import numpy as np
import torch


MMD_CONDITIONS = ("IR-24h", "IR-1week")


def _mmd_float32_context(device):
    # CPU/CUDA autocast can otherwise cast the distance calculation back to
    # lower precision despite explicit float() inputs.
    if device.type in ("cpu", "cuda"):
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _mmd_sqdist(x, y):
    """Squared Euclidean distance divided by the number of gene coordinates."""
    # The direct cdist implementation avoids cancellation in x^2+y^2-2xy.
    return torch.cdist(x, y, p=2, compute_mode="donot_use_mm_for_euclid_dist").square() / x.shape[1]


def _mmd_target_bandwidth(target):
    """Detached median target squared distance; constant targets use scale 1."""
    with torch.no_grad(), _mmd_float32_context(target.device):
        target = target.detach().float()
        if target.shape[0] < 2:
            return target.new_tensor(1.0)
        distances = _mmd_sqdist(target, target)
        rows, cols = torch.triu_indices(len(target), len(target), offset=1, device=target.device)
        pairwise = distances[rows, cols]
        median = pairwise.median()
        # Repeated target rows may make the median zero; use the median of
        # positive distances before falling back for wholly constant targets.
        if median <= 0:
            positive = pairwise[pairwise > 0]
            median = positive.median() if positive.numel() else target.new_tensor(1.0)
        return median.clamp_min(1e-6).detach()


def rbf_mmd2(pred, target, bandwidth_scales=(0.5, 1.0, 2.0, 4.0), bandwidth=None):
    """Return biased, nonnegative multiscale RBF MMD squared in float32.

    pred and target are [cells, genes] matrices and may have different cell
    counts. Targets and bandwidth estimates are detached, predictions are not.
    Kernel = mean_s exp(-distance_squared / (2 * bandwidth * s**2)).
    bandwidth is a squared-distance scale (not sigma). If omitted, it is the
    detached median TARGET pairwise squared distance, normalised by gene count.
    For stable validation comparisons pass a bandwidth fitted on training data.
    With an adaptive target-only bandwidth, reversing pred/target also changes
    the kernel; symmetry holds for any single fixed bandwidth.
    """
    if not isinstance(pred, torch.Tensor):
        pred = torch.as_tensor(pred)
    target = torch.as_tensor(target, device=pred.device)
    if pred.ndim != 2 or target.ndim != 2:
        raise ValueError("MMD expects [cells, genes] matrices.")
    if pred.shape[1] != target.shape[1] or pred.shape[1] == 0:
        raise ValueError("MMD populations must share at least one gene coordinate.")
    if pred.shape[0] == 0 or target.shape[0] == 0:
        raise ValueError("MMD populations cannot be empty.")
    scales = tuple(float(s) for s in bandwidth_scales)
    if not scales or not all(np.isfinite(s) and s > 0 for s in scales):
        raise ValueError("bandwidth_scales must contain positive finite values.")
    with _mmd_float32_context(pred.device):
        x = pred.float()
        y = target.detach().float()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("MMD inputs contain non-finite values.")
        if bandwidth is None:
            bw = _mmd_target_bandwidth(y)
        else:
            bw = torch.as_tensor(bandwidth, dtype=torch.float32, device=x.device).detach()
            if bw.numel() != 1 or not torch.isfinite(bw).all() or bw.item() <= 0:
                raise ValueError("bandwidth must be a positive finite scalar.")
            bw = bw.reshape(()).clamp_min(1e-6)
        dxx, dyy, dxy = _mmd_sqdist(x, x), _mmd_sqdist(y, y), _mmd_sqdist(x, y)
        terms = []
        for scale in scales:
            denominator = 2.0 * bw * scale * scale
            terms.append(
                torch.exp(-dxx / denominator).mean()
                + torch.exp(-dyy / denominator).mean()
                - 2.0 * torch.exp(-dxy / denominator).mean()
            )
        # V-statistic is nonnegative analytically; clip only roundoff negatives.
        return torch.stack(terms).mean().clamp_min(0.0)


def conditional_mmd_loss(pred, target, conditions, biological_mask, min_cells=4,
                         max_cells=128, bandwidth_scales=(0.5, 1.0, 2.0, 4.0),
                         bandwidths=None):
    """Average MMD equally across eligible RT conditions; exclude controls.

    Returns (differentiable scalar loss, JSON-compatible diagnostics). The bool
    biological_mask addresses raw columns, not vocabulary IDs. Each condition
    needs min_cells; overlarge groups are independently subsampled for the two
    populations using the existing torch RNG. This helper is for TRAINING; use
    fixed cell subsets and rbf_mmd2 with training bandwidths for validation.
    """
    if pred.ndim != 2 or target.ndim != 2 or pred.shape != target.shape:
        raise ValueError("Conditional MMD needs same-shaped [cells, genes] matrices.")
    if min_cells < 2 or (max_cells is not None and max_cells < min_cells):
        raise ValueError("Require min_cells >= 2 and max_cells >= min_cells (or None).")
    labels = np.asarray([str(c).replace("_", "-") for c in conditions])
    if labels.ndim != 1 or len(labels) != len(pred):
        raise ValueError("conditions must have one label per matrix row.")
    mask = torch.as_tensor(biological_mask, dtype=torch.bool, device=pred.device)
    if mask.ndim != 1 or len(mask) != pred.shape[1] or not mask.any():
        raise ValueError("biological_mask must select at least one raw gene column.")
    target = target.to(pred.device)
    terms = []
    diagnostics = {"eligible_conditions": 0, "skipped_conditions": [], "conditions": {}}
    for condition in MMD_CONDITIONS:
        indices = torch.as_tensor(np.flatnonzero(labels == condition), device=pred.device)
        count = len(indices)
        if count < min_cells:
            diagnostics["skipped_conditions"].append(condition)
            diagnostics["conditions"][condition] = {"n_available": count, "n_used": 0, "mmd2": None}
            continue
        n_used = count if max_cells is None else min(count, max_cells)
        pred_indices = target_indices = indices
        if count > n_used:
            pred_indices = indices[torch.randperm(count, device=pred.device)[:n_used]]
            target_indices = indices[torch.randperm(count, device=pred.device)[:n_used]]
        if bandwidths is not None and condition not in bandwidths:
            raise ValueError(f"Missing fixed MMD bandwidth for {condition}.")
        bw = None if bandwidths is None else bandwidths[condition]
        value = rbf_mmd2(pred[pred_indices][:, mask], target[target_indices][:, mask],
                         bandwidth_scales=bandwidth_scales, bandwidth=bw)
        terms.append(value)
        diagnostics["conditions"][condition] = {
            "n_available": count, "n_used": n_used, "mmd2": float(value.detach().cpu())
        }
    diagnostics["eligible_conditions"] = len(terms)
    if terms:
        return torch.stack(terms).mean(), diagnostics
    # Maintain a valid prediction gradient even when the whole batch is skipped.
    return pred.float().sum() * 0.0, diagnostics


def warmup_mmd_weight(epoch, max_weight, warmup_epochs=5):
    """Linear ramp with one-based epochs; warmup_epochs=0 enables full weight."""
    if epoch < 1 or warmup_epochs < 0 or not np.isfinite(max_weight) or max_weight < 0:
        raise ValueError("Require epoch >= 1, warmup_epochs >= 0 and finite max_weight >= 0.")
    fraction = 1.0 if warmup_epochs == 0 else min(float(epoch) / warmup_epochs, 1.0)
    return float(max_weight) * fraction


def fit_mmd_bandwidths(training_expression, training_conditions, bio_mask,
                       max_cells=256, seed=42):
    """Fit fixed per-timepoint validation bandwidths using TRAINING cells only.

    All biological columns are used. A deterministic seeded subset caps cost.
    Missing conditions or conditions with fewer than two cells are omitted;
    consumers must reject missing bandwidths rather than fitting on validation.
    Accepts a torch tensor, NumPy matrix, or sparse object with .toarray().
    """
    if max_cells < 2:
        raise ValueError("max_cells must be at least two.")
    labels = np.asarray([str(c).replace("_", "-") for c in training_conditions])
    if len(training_expression.shape) != 2 or len(labels) != training_expression.shape[0]:
        raise ValueError("training_conditions must match expression rows.")
    mask = np.asarray(bio_mask, dtype=bool)
    if mask.ndim != 1 or len(mask) != training_expression.shape[1] or not mask.any():
        raise ValueError("bio_mask must select at least one raw gene column.")
    rng = np.random.default_rng(seed)
    bandwidths = {}
    for condition in MMD_CONDITIONS:
        rows = np.flatnonzero(labels == condition)
        if len(rows) < 2:
            continue
        if len(rows) > max_cells:
            rows = rng.choice(rows, max_cells, replace=False)
        if isinstance(training_expression, torch.Tensor):
            row_tensor = torch.as_tensor(rows, device=training_expression.device)
            mask_tensor = torch.as_tensor(mask, device=training_expression.device)
            values = training_expression[row_tensor][:, mask_tensor].detach().float()
        else:
            values = training_expression[rows][:, mask]
            values = values.toarray() if hasattr(values, "toarray") else values
            values = torch.as_tensor(np.asarray(values), dtype=torch.float32)
        if not torch.isfinite(values).all():
            raise ValueError("Training expression contains non-finite biological values.")
        bandwidths[condition] = float(_mmd_target_bandwidth(values).cpu())
    return bandwidths


def _mean_k_smallest(distances, k):
    """Row-wise mean of the k smallest distances, including zero self-distance."""
    distances = np.asarray(distances, dtype=np.float64)
    if distances.ndim != 2:
        raise ValueError("distances must be a 2-D matrix")
    if k < 1 or k > distances.shape[1]:
        raise ValueError(f"Invalid k={k} for matrix with {distances.shape[1]} columns")
    nearest = np.partition(distances, kth=k - 1, axis=1)[:, :k]
    return nearest.mean(axis=1)


def compute_local_energy_distance(pred, truth, k_neighbors=30, n_sample=400, seed=42):
    """
    Local k-nearest-neighbour distance statistic described in the dissertation.

    P = predicted cells and Q = observed cells. Up to ``n_sample`` cells are
    sampled independently from P and Q without replacement. Distances are
    Euclidean in the full biological-gene expression space; no PCA or further
    standardisation is applied.

    For every predicted cell x_i, the contribution is
        mean distance to Q neighbours - mean distance to P neighbours.
    For every observed cell y_j, the contribution is
        mean distance to P neighbours - mean distance to Q neighbours.

    The queried cell is retained in its own-population neighbour set, so its
    zero self-distance is included. The final statistic is averaged over all
    sampled predicted and observed cells. Lower values indicate greater local
    similarity.
    """
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)

    if pred.ndim != 2 or truth.ndim != 2:
        raise ValueError("Local Energy distance expects two 2-D arrays.")
    if pred.shape[1] != truth.shape[1]:
        raise ValueError(
            f"Local Energy feature mismatch: {pred.shape[1]} versus {truth.shape[1]}."
        )
    if pred.shape[0] < 2 or truth.shape[0] < 2:
        return 0.0

    rng = np.random.default_rng(seed)

    if pred.shape[0] > n_sample:
        pred_idx = rng.choice(pred.shape[0], size=n_sample, replace=False)
        pred_sub = pred[pred_idx]
    else:
        pred_sub = pred

    if truth.shape[0] > n_sample:
        truth_idx = rng.choice(truth.shape[0], size=n_sample, replace=False)
        truth_sub = truth[truth_idx]
    else:
        truth_sub = truth

    n_pred = pred_sub.shape[0]
    n_truth = truth_sub.shape[0]
    k = min(k_neighbors, n_pred - 1, n_truth - 1)
    if k < 1:
        return 0.0

    # Pairwise Euclidean distances in all biological genes.
    d_pp = cdist(pred_sub, pred_sub, metric='euclidean')
    d_pq = cdist(pred_sub, truth_sub, metric='euclidean')
    d_qq = cdist(truth_sub, truth_sub, metric='euclidean')

    # Predicted anchors x_i in P. The P-neighbour calculation includes x_i.
    mean_d_p_for_pred = _mean_k_smallest(d_pp, k)
    mean_d_q_for_pred = _mean_k_smallest(d_pq, k)
    pred_terms = mean_d_q_for_pred - mean_d_p_for_pred

    # Observed anchors y_j in Q. The Q-neighbour calculation includes y_j.
    mean_d_p_for_truth = _mean_k_smallest(d_pq.T, k)
    mean_d_q_for_truth = _mean_k_smallest(d_qq, k)
    truth_terms = mean_d_p_for_truth - mean_d_q_for_truth

    local_e_distance = (
        pred_terms.sum() + truth_terms.sum()
    ) / float(n_pred + n_truth)

    return float(local_e_distance)


def compute_metrics_no_auprc(pred, truth, ctrl_mean, top_k=100, k_neighbors=30, n_sample=400, seed=42):
    """Compute all distribution metrics except AUPRC for one RT condition."""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    ctrl_mean = np.asarray(ctrl_mean, dtype=np.float64)

    if pred.ndim != 2 or truth.ndim != 2:
        raise ValueError("pred and truth must be 2-D arrays")
    if pred.shape != truth.shape:
        raise ValueError(f"Prediction/truth shape mismatch: {pred.shape} versus {truth.shape}")
    if pred.shape[1] != ctrl_mean.shape[0]:
        raise ValueError(
            f"Control mean has {ctrl_mean.shape[0]} genes, expected {pred.shape[1]}."
        )

    n_genes = pred.shape[1]
    pred_mean = pred.mean(axis=0)
    truth_mean = truth.mean(axis=0)
    mse = mean_squared_error(truth_mean, pred_mean)

    pred_delta = pred_mean - ctrl_mean
    truth_delta = truth_mean - ctrl_mean
    if np.std(pred_delta) > 1e-6 and np.std(truth_delta) > 1e-6:
        pcc_delta, _ = pearsonr(pred_delta, truth_delta)
    else:
        pcc_delta = 0.0

    # Standard global energy-distance formula, using at most 1000 aligned cells.
    max_samples = 1000
    rng_global = np.random.default_rng(seed)
    n_cells = pred.shape[0]
    if n_cells > max_samples:
        sample_idx = rng_global.choice(n_cells, size=max_samples, replace=False)
        pred_sample = pred[sample_idx]
        truth_sample = truth[sample_idx]
    else:
        pred_sample = pred
        truth_sample = truth

    cross_dist = cdist(pred_sample, truth_sample, metric='euclidean').mean()
    within_pred = cdist(pred_sample, pred_sample, metric='euclidean').mean()
    within_truth = cdist(truth_sample, truth_sample, metric='euclidean').mean()
    global_e_distance = 2.0 * cross_dist - within_pred - within_truth

    wasser_per_gene = []
    kl_per_gene = []
    bins = 50
    for g in range(n_genes):
        p_g = pred[:, g]
        t_g = truth[:, g]
        wasser_per_gene.append(wasserstein_distance(p_g, t_g))

        min_val = min(p_g.min(), t_g.min())
        max_val = max(p_g.max(), t_g.max())
        if max_val - min_val < 1e-6:
            kl_per_gene.append(0.0)
            continue

        edges = np.linspace(min_val, max_val, bins + 1)
        p_hist, _ = np.histogram(p_g, bins=edges, density=True)
        q_hist, _ = np.histogram(t_g, bins=edges, density=True)
        p_hist = p_hist + 1e-10
        q_hist = q_hist + 1e-10
        p_hist = p_hist / p_hist.sum()
        q_hist = q_hist / q_hist.sum()
        kl_per_gene.append(entropy(p_hist, q_hist))

    wasserstein = np.mean(wasser_per_gene)
    kl_divergence = np.mean(kl_per_gene)

    effective_top_k = min(top_k, n_genes)
    top_true_idx = np.argsort(np.abs(truth_delta))[-effective_top_k:]
    top_pred_idx = np.argsort(np.abs(pred_delta))[-effective_top_k:]
    common = len(set(top_true_idx) & set(top_pred_idx))
    common_deg = common / float(effective_top_k)

    local_e_distance = compute_local_energy_distance(
        pred,
        truth,
        k_neighbors=k_neighbors,
        n_sample=n_sample,
        seed=seed,
    )

    return {
        "MSE": float(mse),
        "PCC-delta": float(pcc_delta),
        "E-distance": float(global_e_distance),
        "Wasserstein": float(wasserstein),
        "KL-divergence": float(kl_divergence),
        "Common-DEGs": float(common_deg),
        "Local-E-distance": float(local_e_distance),
    }


def compute_auprc_trapezoidal(pred_cond, truth_cond, eval_ctrl_expr, train_ctrl_mean):
    """
    Gene-level AUPRC using the exact requested formulation.

    Labels are defined by an uncorrected Welch two-sample t-test comparing
    observed irradiated cells against observed control cells in the same
    evaluation split (p < 0.05). Ranking scores are the absolute predicted
    perturbation deltas relative to the training-control mean. The precision-
    recall area is calculated by trapezoidal integration, not by
    ``average_precision_score``.
    """
    pred_cond = np.asarray(pred_cond, dtype=np.float64)
    truth_cond = np.asarray(truth_cond, dtype=np.float64)
    eval_ctrl_expr = np.asarray(eval_ctrl_expr, dtype=np.float64)
    train_ctrl_mean = np.asarray(train_ctrl_mean, dtype=np.float64)

    if pred_cond.ndim != 2 or truth_cond.ndim != 2 or eval_ctrl_expr.ndim != 2:
        raise ValueError("AUPRC inputs must be 2-D arrays.")
    n_genes = pred_cond.shape[1]
    if truth_cond.shape[1] != n_genes or eval_ctrl_expr.shape[1] != n_genes:
        raise ValueError("AUPRC inputs must contain the same genes in the same order.")
    if train_ctrl_mean.shape[0] != n_genes:
        raise ValueError("Training-control mean length does not match the gene dimension.")
    if eval_ctrl_expr.shape[0] == 0:
        raise ValueError("No observed control cells are present in this evaluation split.")

    # Vectorised Welch tests across genes; no multiple-testing correction.
    _, p_values = ttest_ind(
        truth_cond,
        eval_ctrl_expr,
        axis=0,
        equal_var=False,
        nan_policy='omit',
    )
    p_values = np.asarray(p_values, dtype=np.float64)
    p_values[~np.isfinite(p_values)] = 1.0
    labels = (p_values < 0.05).astype(np.int8)

    pred_delta = pred_cond.mean(axis=0) - train_ctrl_mean
    scores = np.abs(pred_delta)

    if np.unique(labels).size < 2:
        logger.warning(
            "AUPRC is undefined because the Welch-test labels contain only one class; "
            "returning NaN (serialised as null)."
        )
        return float('nan'), int(labels.sum()), int(n_genes)

    precision, recall, _ = precision_recall_curve(labels, scores)
    # sklearn.metrics.auc applies trapezoidal integration and handles the
    # decreasing recall order returned by precision_recall_curve.
    auprc_value = auc(recall, precision)
    return float(auprc_value), int(labels.sum()), int(n_genes)




if __name__ == '__main__':
    main()
