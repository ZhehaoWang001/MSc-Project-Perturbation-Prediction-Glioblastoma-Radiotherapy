# Saved MMD follow-up results

The [seven selected figures and their source tables](selected_figures.md)
cover the matched [RNA responses](matched_128/figures/), [static embeddings](embedding/figures/)
and [attention](attention/figures/). The table below lists the other eight figures.

## Population benchmark

We selected scGPT epoch 14 and scGenePT epoch 57 by minimum validation MMD
for the regularised models. The [replay checks](population/population_replay.json)
record the scGenePT checkpoint and prediction hashes, sample counts and
agreement with Myriad. The original [epoch 28 population results](https://github.com/ZhehaoWang001/MSc-Project-Perturbation-Prediction-Glioblastoma-Radiotherapy/tree/a51e5c258d6b7e8c51630e59cf1fdf08899e0f94/followups/myriad-mmd/results/)
remain available in the repository history.

The [checkpoint table](population/run_axis_audit.csv) covers all four runs.
There were 453 held-out treated nuclei at 24 hours and 187 at one week. The
five scGenePT draws per nucleus reuse the same target. They contribute to the
predicted distribution but provide no additional biological replicates.

| Regularised model | Time | Pearson Delta | Mean expression MSE | Variance retained | Negative values | Variance retained after clipping at zero |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| scGPT, epoch 14 | 24 h | 0.888 | 0.00356 | 81.6% | 8.2% | 30.1% |
| scGPT, epoch 14 | One week | 0.896 | 0.00555 | 74.0% | 6.1% | 29.1% |
| scGenePT, epoch 57 | 24 h | 0.950 | 0.00133 | 2.4% | 0.0% | 2.4% |
| scGenePT, epoch 57 | One week | 0.830 | 0.01721 | 84.7% | 32.6% | 80.2% |

We calculated variance retention by dividing the sum of predicted gene
variances by the observed sum across 2,498 shared feature positions. The
[clipping analysis](population/variance_sensitivity.csv) repeats this calculation
after setting negative values to zero. A similar total variance can still
mask differences in which genes or cell states vary. For example, at one week
scGenePT retained 84.7% of the total gene variance but produced 237% of the
observed variance along the first 20 principal components fitted on training data.

Changing the scGenePT checkpoint from epoch 28 to 57 increased one-week
variance retention from 1.4% to 84.7%, while Pearson Delta fell from 0.952
to 0.830. Both checkpoints came from the same training run. Selection used
the mean validation MMD across both timepoints.

**Why can the 24-hour results differ between analyses?** Population Pearson
Delta compares predicted and measured changes from the same observed
training-control mean. The population pathway analysis also uses training
controls, gives each mouse equal weight and averages duplicate features into
2,471 symbols. Both predicted interferon pathways passed FDR correction
at 24 hours in this scGenePT population comparison. In [Figure 15](matched_128/figures/15_scgenept_hallmark.png),
we instead changed only the condition flag for each input and subtracted
scGenePT's own control prediction. The resulting 24-hour changes were close to
zero. The all-zero control flag was outside scGenePT's supervised training
conditions. A high population correlation alone cannot establish that the
model distinguished the acute condition.

The [native scGenePT check](population/scgenept_native_repeated_target_variance.csv)
uses all 2,516 biological features and repeats each target five times. The
main comparison above uses the shared features and counts each observed
nucleus once. The two variance estimates therefore differ slightly.

## Additional figures

| Figure | Source tables and interpretation |
| --- | --- |
| [Feature selection](figures/feature_selection_audit.png) | [Feature counts](preprocessing/source_feature_counts.csv) and [gene availability](preprocessing/source_gene_availability.csv), including the inherited HVG flag. |
| [Population evaluation](figures/common_model_evaluation.png) | [Plotted values](population/common_model_evaluation_source_data.csv) and [full metrics](population/population_metrics_common.csv). scGenePT uses epoch 54 (weight zero) and epoch 57 (weight 0.1). |
| [Population pathways and matched scGPT response](figures/comparative_pathways.png) | [Pathway agreement](four_run_pathways/pathway_recovery_metrics.csv) and [focal pathways](four_run_pathways/focus_pathways.csv) from the four-run population analysis and scGPT matched comparisons. |
| [Historical 32-input pathway comparison](figures/common_input_pathways.png) | [Pathway agreement](matched_32_pathways/pathway_recovery_metrics.csv) and [focal pathways](matched_32_pathways/focus_pathways.csv). This separate comparison retains scGenePT epoch 28. |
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
