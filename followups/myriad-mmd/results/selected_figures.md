# Gene expression, embeddings and attention after irradiation

Both models grouped the same 19 mitotic genes. Their predictions differed most clearly in the timing and extent of the response. At 24 hours, scGPT captured part of the measured interferon response and scGenePT predicted little expression change. At one week, both models ranked interferon genes higher and proliferation genes lower.

We used scGPT epoch 14 and scGenePT epoch 57. Both models used a maximum mean discrepancy (MMD) weight of 0.1. We selected the epoch with the lowest average validation MMD across the two timepoints. The RNA and attention comparisons reuse the same 128 held-out control nuclei, 32 from each of four mice, under three condition flags. Measured contrasts compare independent groups of four mice. Each mouse has equal weight. The input mice were represented in training, and scGenePT's all-zero control flag was outside its supervised training conditions.

## Which RNA responses did the models recover?

| Figure | Reading the result |
| --- | --- |
| [14. scGPT Hallmark enrichment](matched_128/figures/14_scgpt_hallmark.png) | At 24 hours, interferon alpha and gamma ranked positively in scGPT, but neither passed the false discovery rate (FDR) threshold. At one week both passed (q = 0.002). E2F and G2/M ranked negatively but missed the threshold. |
| [15. scGenePT Hallmark enrichment](matched_128/figures/15_scgenept_hallmark.png) | Acute predicted expression changes were close to zero. At one week E2F and G2/M showed significant negative enrichment (both q = 0.002). Both interferon sets ranked positively but missed the threshold. |

Each plot shows the ten Hallmark sets selected from the observed ranking at each time point. Filled symbols mark GSEA q < 0.05 across 366 Hallmark and Reactome sets within a ranking. A normalised enrichment score describes where pathway genes fall in the ranked list. For example, measured CXCL10 rose by 0.562 processed expression units at 24 hours, compared with 0.497 in scGPT and less than 0.00005 in absolute value in scGenePT. The negative acute scGenePT enrichment scores offer little evidence of transcriptional suppression.

[Hallmark scores and q-values](matched_128/hallmark_scores.csv) · [RNA effects for the 19 attention genes](matched_128/focus_expression.csv)

## Which genes did the embeddings group together?

| Figure | Representation | Louvain programmes | Displayed pairs passing global FDR |
| --- | --- | ---: | ---: |
| [12. scGPT](embedding/figures/12_scgpt_programmes.png) | Gene-token vectors | 263 | 35 of 52 |
| [13. scGenePT](embedding/figures/13_scgenept_programmes.png) | Static fusion of gene-token and projected Gene Ontology text vectors | 251 | 31 of 41 |

The graphs use 2,471 common symbols, 15 cosine neighbours and Louvain resolution 20. This follows the MSc submission settings. The [earlier analysis](embedding/fixed_setting_summary.csv) used 30 neighbours and resolution 1.5. Programme IDs are specific to their partition. Dot size indicates the fraction of programme genes in a pathway. Colour reflects the within-programme FDR. Global correction covers every programme–pathway pair per model.

**scGPT P010 and scGenePT P011 have identical membership.** Of their 19 mitotic genes, 15 overlap the G2/M checkpoint and 11 overlap E2F targets. At one week, the measured programme fell by 0.121 control-standardised units. scGPT predicted a fall of 0.192 and scGenePT 0.218. Neither predicted programme change passed FDR correction. Testing these 19 genes asks a different question from ranking the entire transcriptome. The attention panel below uses a separate set of 19 genes.

[Pathway overlaps](embedding/displayed_programme_pathways.csv) · [Programme membership and expression effects](embedding/programme_membership_and_effects.csv)

## How did the attention weights change?

[Figure 5. Layer 11 panel comparison](attention/figures/05_panel_attention.png) shows how much weight each query group assigns to each key group. Filled markers indicate the same direction in all four mice. At 24 hours, the mean change in scGPT attention from cell-cycle queries to interferon/PD-L1 keys was positive. Omitting IFIT2 from the average reversed its sign. At one week, that average remained positive after removing any single key. The largest late increase involved SOX11 and DCX queries attending to interferon/PD-L1 keys.

[Panel means](attention/attention_panels.csv) · [Sensitivity to individual keys](attention/attention_key_sensitivity.csv)

The matrices cover 342 directed pairs, excluding self-attention. Rows represent queries and columns represent keys. Each figure shares a scale across models. Limits differ between layers. The table gives the mean absolute change across pairs after averaging each pair's signed change across mice.

| Figure | scGPT at 24 h | scGenePT at 24 h | scGPT at one week | scGenePT at one week |
| --- | ---: | ---: | ---: | ---: |
| [23. Layer 5](attention/figures/23_layer05_common_scale.png) | 1.67 × 10⁻⁶ | 5.87 × 10⁻⁸ | 9.35 × 10⁻⁷ | 3.47 × 10⁻⁴ |
| [8. Layer 11](attention/figures/08_layer11_common_scale.png) | 1.46 × 10⁻⁴ | 8.52 × 10⁻¹¹ | 1.58 × 10⁻⁴ | 1.53 × 10⁻⁶ |

At one week, scGenePT reduced attention for 324 pairs at layer 5. All 18 increases targeted UBE2C. Its predicted RNA decreased. The smaller scGenePT changes at layer 11 are specific to the displayed panel. Across all 2,498 shared feature positions, mean attention received by TENM3 fell from 0.586 to 0.016.

Each source mouse showed larger one-week changes for scGenePT at layer 5 and for scGPT at layer 11. The exploratory two-sided paired sign test for the change in this model difference between layers gave p = 0.125. Four mice limit statistical resolution. The 342 pairs share inputs and genes. These associations alone cannot establish regulatory mechanisms, radioresistance or a causal role for MMD.

[Directed pairs](attention/attention_pairs.csv) · [Layer means and counts](attention/attention_layer_summary.csv) · [Mouse summaries](attention/attention_layer_by_source.csv) · [Paired sign tests](attention/attention_sign_checks.csv) · [Top attention keys across all positions](attention/attention_top_keys_all_features.csv)
