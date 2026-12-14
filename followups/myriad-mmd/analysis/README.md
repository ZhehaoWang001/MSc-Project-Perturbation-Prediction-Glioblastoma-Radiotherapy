# Reproduce the Myriad MMD analyses

Use Python 3.10 with the versions in [requirements.txt](requirements.txt). Commands below run from this directory. The outputs in the repository are aggregate tables and figures. The study inputs required for reruns are available separately to authorised users. Point each command to the corresponding local files and write new outputs to a working directory outside the checkout.

## Inputs

- The four uncompressed Myriad run exports, in their original run subdirectories under one parent. Evaluating saved predictions uses the expression matrices, split metadata, biological feature masks, token IDs, checkpoint selection metadata and prediction archives associated with those exports.
- The MSigDB 2026.1 human-symbol Hallmark and Reactome GMTs from the [MSigDB downloads](https://www.gsea-msigdb.org/gsea/downloads.jsp). Place h.all.v2026.1.Hs.symbols.gmt and c2.cp.reactome.v2026.1.Hs.symbols.gmt in the directory supplied to --gmt-dir.
- For static graph extraction, supply each run's best_model.pt and the scGPT vocabulary. Supply scGenePT's separate best_mmd_model.pt for the epoch 57 analysis.
- To regenerate the scGenePT population predictions, also use the [attention environment](../attention/README.md#environment-and-launch) and the original scGenePT run assets. The replay uses the same model loader as the attention analysis.
- For matched analyses, generate two attention exports as described in the [attention README](../attention/README.md). Use the same seed, layers, sampling and inference settings for both. The older export selects scGenePT by Pearson Delta (epoch 28) and the newer export selects it by MMD (epoch 57). Both use scGPT epoch 14. The comparison checks the cohort and checkpoint provenance before scoring.

## Population and pathway evaluation

The primary benchmark uses scGPT epoch 14 and scGenePT epoch 57 for the MMD arms. Both minimise validation MMD. The two weight-zero runs use their original checkpoints. Keep the four run directories under `$RUNS` with their original names. Set `$ATTENTION_57` to the completed MMD-selected 128-input export and `$WORK` to a private directory outside the repository and the run directories.

    python export_population_mmd.py --runs-root "$RUNS" --attention "$ATTENTION_57" \
      --output "$WORK/export57" --device cuda --batch-size 2
    python run_evaluation.py --input "$RUNS" --scgenept-mmd-export "$WORK/export57" \
      --output "$WORK/population"
    python analyse_pathways.py --input-dir "$RUNS" --gmt-dir "$GMT" \
      --scgenept-mmd-export "$WORK/export57" --out "$WORK/pathways"

The export step loads the saved weights without retraining. It reconstructs the original control sampling with seed 42, checks the target expression and order, predicts once per distinct control and condition, then restores the original five draws per target. It checks overlapping predictions against the Myriad attention export. Use `--device mps` to reproduce the local FP32 run or `--device cpu` without a GPU. The [replay record](../results/population/population_replay.json) gives the checkpoint hash and validation errors.

The evaluation aligns splits and 2,498 shared feature positions. It retains all 3,200 draws for population scoring and computes equal-count sensitivity analyses separately. Pathway ranking averages the five predictions for each treated nucleus. For the historical Pearson Delta-selected scGenePT epoch 28 analysis, replace `--scgenept-mmd-export "$WORK/export57"` with `--original-exports` in both scoring commands and write to separate output directories.

## Static embeddings and timepoint overlays

Extract the four saved checkpoint representations, then compute fixed-setting comparisons. The optional full command runs the original 400-partition adaptive Louvain search for one run key. Keep outputs in a fresh directory when changing an input or configuration because the graph functions can reuse saved partitions.

    python analyse_embeddings.py extract --runs-root "$RUNS" --out "$WORK/embedding"
    python analyse_embeddings.py compare --gmt-dir "$GMT" --out "$WORK/embedding"
    python analyse_embeddings.py full scGPT_MMD --gmt-dir "$GMT" --out "$WORK/embedding"
    python analyse_epoch57.py --previous "$WORK/embedding" \
      --checkpoint "$SCGENEPT_57" --gmt-dir "$GMT" --out "$WORK/embedding57"

Build the key embedding figures and their source tables. The pathway source table maps programme IDs to display themes for the descriptive matched expression overlay.

    python plots/plot_embedding_keyfigures.py --previous "$WORK/embedding" \
      --epoch57 "$WORK/embedding57" --out "$WORK/embedding_figures"
    python score_timepoint_overlays.py --attention "$ATTENTION_57" \
      --scgpt-export "$SCGPT_EXPORT" --previous-embedding "$WORK/embedding" \
      --epoch57-embedding "$WORK/embedding57" \
      --theme-map "$WORK/embedding_figures/embedding_pathway_source_data.csv" \
      --out "$WORK/timepoint_overlays"

The static calculation excludes expression and condition flags. The overlay summarises separate observed mouse groups and matched predictions at 24 hours and one week on these programmes.

## Matched checkpoint comparison and attention figures

SCGPT_EXPORT is the v13 scGPT MMD run directory containing test_metadata.csv, test_expression.npy, gene_names.json and gene_ids.npy. ATTENTION_28 and ATTENTION_57 are the older and newer attention output directories respectively.

    python compare_checkpoints.py "$ATTENTION_28" "$ATTENTION_57" \
      "$SCGPT_EXPORT" "$GMT" "$WORK/checkpoint_comparison"
    python audit_results.py "$ATTENTION_57" "$SCGPT_EXPORT" "$WORK/attention_audit"
    python plots/plot_attention_findings.py "$ATTENTION_57" \
      "$WORK/checkpoint_comparison/expression_agreement.csv" "$WORK/plots"
    python plots/plot_attention_timepoints.py "$ATTENTION_57" \
      "$WORK/checkpoint_comparison/expression_agreement.csv" "$WORK/plots"

The attention probe applies different flags to the same 128 held-out control nuclei. Four source mice contributed 32 nuclei each. The 24-hour and one-week effects and the between-timepoint contrast are separate rows. The all-zero scGenePT flag was outside its directly supervised training configurations.

## Other figures

These scripts accept the aggregate table paths as inputs. The optional --supplement directory for plot_pathways.py contains the separate 32-input probe's aggregate pathway_recovery_metrics.csv and focus_pathways.csv.

    python plots/plot_common_evaluation.py --metrics "$WORK/population/population_metrics_common.csv" --out "$WORK/plots"
    python plots/plot_pathways.py --population "$WORK/pathways" --out "$WORK/plots"
    python plots/plot_hvg.py \
      --feature-counts ../results/preprocessing/source_feature_counts.csv \
      --gene-availability ../results/preprocessing/source_gene_availability.csv \
      --output "$WORK/plots"

The figure scripts export one PNG per plot. Source originals used additional vector and raster exports.
