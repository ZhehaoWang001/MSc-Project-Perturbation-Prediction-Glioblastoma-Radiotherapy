# Saved MMD follow-up results

The table links each figure to its aggregate source data. Keep the four-run
population benchmark, older 32-input comparison, and newer 128-input
comparison separate when comparing scores. Each uses a different comparison
design or checkpoint selection.

| Figure | Source tables and interpretation |
| --- | --- |
| [Feature selection](figures/feature_selection_audit.png) | [Feature counts](preprocessing/source_feature_counts.csv) and [gene availability](preprocessing/source_gene_availability.csv), including the inherited HVG flag. |
| [Population evaluation](figures/common_model_evaluation.png) | [Plotted values](population/common_model_evaluation_source_data.csv) and [full metrics](population/population_metrics_common.csv). This uses the saved scGenePT epochs 54 (weight zero) and 28 (weight 0.1). |
| [Population pathways and matched scGPT response](figures/comparative_pathways.png) | [Pathway agreement](four_run_pathways/pathway_recovery_metrics.csv) and [focal pathways](four_run_pathways/focus_pathways.csv) from the four-run population analysis and scGPT matched comparisons. |
| [Four-run 32-input pathway comparison](figures/common_input_pathways.png) | [Pathway agreement](matched_32_pathways/pathway_recovery_metrics.csv) and [focal pathways](matched_32_pathways/focus_pathways.csv). The scGenePT MMD arm uses epoch 28. |
| [Static gene programmes](figures/embedding_biological_programmes.png) | [Enrichment and overlaps](embedding/embedding_pathway_source_data.csv) with model-specific node and ORA tables under [embedding](embedding/). [Expression overlays](embedding/timepoint_programme_overlays.csv) give the timepoint-specific programme responses. |
| [Embedding neighbourhood preservation](figures/embedding_neighbourhood_preservation.png) | [Plotted overlap values](embedding/embedding_preservation_source_data.csv) and [scGenePT checkpoint comparisons](embedding/representation_comparisons.csv). |
| [Attention by timepoint](figures/attention_timepoint_comparison.png) | [Plotted values](attention/attention_timepoint_source_data.csv) and [module summaries](attention/focus_module_summary.csv) from 128 matched source nuclei. Both checkpoints were selected by validation MMD. |
| [Attention key concentration and RNA agreement](figures/attention_key_findings.png) | [Plotted values](attention/attention_key_findings_source_data.csv) and the [scGPT](attention/scgpt_mmd_top_edges.csv) and [scGenePT](attention/scgenept_mmd_top_edges.csv) aggregate edge tables. |

The [128-input comparison](matched_128/) gives the RNA, distribution and
pathway results for scGPT epoch 14 and scGenePT epochs 28 and 57. Compare
24 hours and one week against control as separate contrasts. For the direct
one-week-versus-24-hour contrast, check the sign and magnitude against the
measured RNA results before interpreting the pathway ranks. These probes
compare held-out nuclei from familiar mice, and the observed groups are
cross-sectional.

Figure source CSVs that show mouse-level points use aliases for the four
reference animals. Edge tables give the equal-mouse summaries and omit the
individual mouse columns. The static embedding figure's source-path column
uses relative paths to the included ORA tables.
