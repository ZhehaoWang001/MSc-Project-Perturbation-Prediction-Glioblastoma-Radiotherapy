# Matched-input attention analysis

`run_attention.py` changes the irradiation flag on the same held-out control nuclei for scGPT and scGenePT with MMD weight 0.1. It reports 24 hours versus control, one week versus control and one week versus 24 hours. Attention contrasts give each control mouse equal weight.

## Checkpoints and inputs

Place the two archived run folders under the directory passed to `--runs-root`. Keep their original names or create local symlinks with the names below.

| Model | Run folder | `--checkpoint-metric mmd` | `--checkpoint-metric exported` (default) |
| --- | --- | --- | --- |
| scGPT | `v13_regularise_34037` | Epoch 14, `best_model.pt` | Epoch 14, `best_model.pt` |
| scGenePT | `scGenePT_MMD_adamson_Nov02-051548_34000` | Epoch 57, `best_mmd_model.pt` | Epoch 28, `best_model.pt` |

Use `--checkpoint-metric mmd` to reproduce the current attention comparison and the reference inputs for the [epoch 57 population analysis](../analysis/README.md). The `exported` setting reproduces the historical scGenePT epoch 28 comparison. `--checkpoint-metric pearson_delta` selects the Pearson Delta checkpoint in each run, including the corresponding alternate checkpoint for scGPT.

The archived run inputs include `run_args.json`, `checkpoint_selection.json`, `gene_names.json`, `gene_ids.npy`, `biological_gene_mask.npy`, `test_metadata.csv` and `test_expression.npy`, plus the chosen checkpoint. scGPT also requires `args.json` and `vocab.json`. scGenePT needs `distribution_gene_mask.npy`. When the selected checkpoint has a native prediction export, the driver checks sample predictions against `test_results.npz`. The scGenePT epoch-28 check also reads `train_metadata.csv` and `val_metadata.csv` to replay the recorded control draws. Epoch 57 is checked against its own uninstrumented forward pass because the native prediction archive belongs to epoch 28.

The included `common_feature_map.csv` contains position indices, gene symbols and token IDs for the 2,498 shared biological positions. The script checks the map against the native run axes and compares observed expression on the mapped positions. Inference uses each checkpoint's complete native input sequence. Pathway and expression comparisons at gene-symbol level collapse duplicated symbols where specified by the downstream analysis.

## Environment and launch

The verified Python 3.10 environment used PyTorch 2.1.2, scGPT 0.2.4, torchtext 0.16.2, NumPy 1.26.4, pandas 2.3.3, Matplotlib 3.10.7 and Scanpy 1.11.5. The Grid Engine wrapper uses the historical Myriad GCC 10.2.0, CUDA 11.8 and Miniconda module stack, and activates `scgenept_env` by default. Set `SCGENEPT_ENV` for a different Conda environment. Set `PYTHON_BIN` to use an already prepared environment. The two checkpoints use standard PyTorch attention. FlashAttention is optional.

From the `attention` directory, set `RUNS_ROOT` to your run location and use a new output directory. Submit a pilot first.

```bash
RUNS_ROOT="$HOME/Scratch/grn_scgpt"  # Set this to your run folder's parent.
qsub submit_myriad_sge.sh \
  --runs-root "$RUNS_ROOT" \
  --output "$RUNS_ROOT/results/attention-mmd-pilot" \
  --checkpoint-metric mmd --cells-per-mouse 2 --layers 0 11
```

Read the job log and `manifest.json` for checkpoint hashes, resource use and validation results. The full comparison used 32 control nuclei per mouse, layers 0, 5 and 11, and the default seed 42.

```bash
qsub submit_myriad_sge.sh \
  --runs-root "$RUNS_ROOT" \
  --output "$RUNS_ROOT/results/attention-mmd-full" \
  --checkpoint-metric mmd --cells-per-mouse 32 --layers 0 5 11
```

Use `qsub -v SCGENEPT_ENV=other_env submit_myriad_sge.sh` with the same arguments to use a differently named Conda environment. For a preactivated environment, set `PYTHON_BIN` and pass `-v PYTHON_BIN,LD_LIBRARY_PATH,PATH` to `qsub`. On a Slurm cluster with a configured CUDA environment, use `sbatch submit_myriad_slurm.sh` with the same arguments. For a CPU pilot use `python run_attention.py` with the same arguments and `--device cpu`. `--runs` selects a subset of the two models.

## Outputs and interpretation

- `focus_attention.pdf` shows signed changes for interferon and PD-L1, proliferation, and selected MES/AP-1 and NPC gene pairs. `focus_gene_coverage.csv` records the feature support. `focus_expression.pdf` compares the independently sampled observed groups with predictions on the same control inputs under different flags.
- `focus_edge_comparison.csv` and per-checkpoint `focus_edges.csv` contain attention changes, mouse sign agreement, leave-one-mouse-out sign agreement and co-expression. Optional `--tf-evidence` accepts a local CSV with `tf,target` and source columns to annotate candidate edges.
- Per-checkpoint `top_edges.csv`, `gene_attention.csv`, `mouse_modules.csv` and `attention_mass.csv` show the strongest edge changes, mean attention received, module-pair summaries and distribution of attention across key types. Head indices are checkpoint-specific. The layer-0 condition-token share can change the attention assigned to biological genes through the softmax denominator.
- The full run writes study-specific per-nucleus predictions and selections, per-mouse outputs and manifests with local paths. Keep these run outputs with the original study data. The GitHub follow-up contains selected figures and aggregate results.

An edge denotes that a query attends to a key. FP32 row softmax is computed over the complete key sequence before restricting summaries to shared biological positions. These comparisons describe variation in model attention with the supplied condition flag. Independent assays would be needed to establish regulation or radioresistance. The all-zero scGenePT control flag was outside its directly supervised training configurations. The source nuclei are held out at nucleus level, from mice represented in training.

From the parent `myriad-mmd` directory, run the attention unit tests with `python -m unittest attention.test_attention`.
