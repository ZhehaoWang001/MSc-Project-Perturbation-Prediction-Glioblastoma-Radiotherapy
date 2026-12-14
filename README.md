# MSc Project Perturbation Prediction Glioblastoma Radiotherapy

Research code for predicting radiotherapy-associated transcriptional responses
in glioblastoma. The repository contains four workflows: **scGPT training**,
**scGenePT training**, **attention extraction** and **embedding analysis**.

The project scripts were run on the **UCL Myriad cluster**. The supplied batch
jobs use Sun Grid Engine (`qsub`), UCL software modules and the recorded Python
environments. Start with the [Myriad setup guide](docs/SETUP.md).

## Myriad MMD follow-up

The [MMD follow-up](followups/myriad-mmd/README.md) contains the revised
scGPT and scGenePT code, separate 24-hour and one-week results, and
the analysis instructions. [View the seven selected figures](#selected-mmd-results)
or [browse all results and source tables](followups/myriad-mmd/results/README.md).
The original MSc workflows are listed below.

## Project structure

| Folder | Contents |
|---|---|
| [scgpt](scgpt/) | scGPT training code, Myriad job, requirements and June 28 checkpoint metadata |
| [scgenept](scgenept/) | scGenePT training, configurable gene-language embeddings, Myriad job and July 11 checkpoint metadata |
| [attention_extraction](attention_extraction/) | One launcher for scGPT/scGenePT attention extraction and a Myriad submission script |
| [embedding_analysis](embedding_analysis/) | scGPT checkpoint embedding analysis, gene programs, pathway enrichment, Reactome-only analysis and saved outputs |

Supporting files are in [environments](environments/) (the compact Myriad
environment guide and exact package records) and [docs](docs/) (setup,
checkpoint downloads and provenance).

## Getting started

1. Follow [Myriad setup](docs/SETUP.md) to place the code in the expected working
   directories and select the corresponding [environment](environments/README.md).
2. Obtain the official scGPT/scGenePT software and model assets described there.
3. For checkpoint analyses, restore the weights from the
   [checkpoint release](docs/CHECKPOINTS.md) and supply the required study inputs.
4. Submit the selected training or attention job with `qsub`. The embedding
   guides explain the analysis run order and path settings for Myriad.


## Research highlights

This project was undertaken as part of my MSc in Physics and Engineering in Medicine (Radiation Physics) at University College London, followed by independent post-submission research.

- Evaluated scGPT and scGenePT for predicting glioblastoma transcriptional responses following fractionated radiotherapy.
- Developed HPC-based training and benchmarking workflows, including population-average, distributional and pathway-level evaluation.
- Investigated limitations in cellular heterogeneity recovery and implemented condition-specific Maximum Mean Discrepancy (MMD) regularisation.
- Improved scGPT's retention of observed gene-expression variance in the raw predictions from 4.6% to 81.6% at 24 hours and from 6.4% to 74.0% at one week.

These findings reflect within-dataset evaluation. Simpler statistical baselines remained competitive, and unconstrained expression predictions and incomplete biological-response recovery remain limitations.

## Selected MMD results

We selected **scGPT epoch 14** and **scGenePT epoch 57** by minimum validation
MMD for the [population benchmark](followups/myriad-mmd/results/figures/common_model_evaluation.png),
embeddings and attention. Both models used an MMD weight of 0.1.
The [source tables and figure notes](followups/myriad-mmd/results/selected_figures.md)
give the scores and explain the statistical tests.

### Population predictions

| Model | Time after irradiation | Pearson Delta | Variance retained | Variance retained after setting negative values to zero |
| --- | --- | ---: | ---: | ---: |
| scGPT | 24 hours | 0.888 | 81.6% | 30.1% |
| scGPT | One week | 0.896 | 74.0% | 29.1% |
| scGenePT | 24 hours | 0.950 | 2.4% | 2.4% |
| scGenePT | One week | 0.830 | 84.7% | 80.2% |

At 24 hours, scGenePT reproduced the population mean change closely but
retained little variation between nuclei. At one week, it retained more
variance, although 32.6% of the predicted values were negative. Setting
negative values to zero reduced variance retention most in scGPT.
The [population results](followups/myriad-mmd/results/README.md#population-benchmark)
explain how the choice of control affects the interpretation.

### RNA pathway responses at 24 hours and one week

We compared both models with the same observed RNA responses. For each of 128 held-out control nuclei from four mice, we changed the irradiation timepoint and subtracted the model’s control prediction. The observed contrasts compare separate groups of mice. Filled symbols indicate a false discovery rate (FDR) below 0.05.

**scGPT.** At 24 hours, the observed interferon-alpha and interferon-gamma responses showed significant positive enrichment. scGPT predicted the same direction, although neither response passed the FDR threshold until one week. At one week, scGPT also predicted negative enrichment of E2F targets and the G2/M checkpoint, but neither reached significance.

![Observed and scGPT-predicted Hallmark pathway enrichment at 24 hours and one week](followups/myriad-mmd/results/matched_128/figures/14_scgpt_hallmark.png)

**scGenePT.** At 24 hours, changing the condition flag had little effect on predicted expression. At one week, scGenePT recovered the significant negative enrichment of E2F targets and the G2/M checkpoint. Both interferon responses showed positive enrichment but fell short of the FDR threshold.

![Observed and scGenePT-predicted Hallmark pathway enrichment at 24 hours and one week](followups/myriad-mmd/results/matched_128/figures/15_scgenept_hallmark.png)

### Gene programmes from static embeddings

The dot plots show which Hallmark and Reactome pathways were enriched in each group of genes identified from the embeddings. Dot size represents the proportion of genes in the programme that overlap the pathway. Colour indicates the strength of the enrichment evidence after FDR correction within each programme.

**scGPT gene embeddings.** Interferon response genes clustered separately from genes involved in mitosis. Of the 19 genes in the mitotic programme, 15 belonged to the G2/M checkpoint gene set and 11 to the E2F target gene set.

![Hallmark and Reactome enrichment in gene programmes derived from scGPT embeddings](followups/myriad-mmd/results/embedding/figures/12_scgpt_programmes.png)

**scGenePT gene and text embeddings.** scGenePT grouped the same 19 mitotic genes together. The interferon-related programmes differed in gene membership between models. These overlaps describe how the models grouped genes. They do not establish whether expression increased or decreased after irradiation.

![Hallmark and Reactome enrichment in gene programmes derived from scGenePT static fusion embeddings](followups/myriad-mmd/results/embedding/figures/13_scgenept_programmes.png)

### Attention across gene groups and layers

**Attention between gene groups at layer 11.** At 24 hours, scGPT assigned more attention from cell-cycle genes to interferon and PD-L1 genes. Removing IFIT2 from the calculation reversed this average change. At one week, the increase persisted when we omitted each gene in turn.

![Changes in attention between groups of query and key genes at layer 11](followups/myriad-mmd/results/attention/figures/05_panel_attention.png)

The heatmaps show changes in attention across 342 directed gene pairs. Rows represent query genes and columns represent key genes. Both models share a colour scale within each layer. The scale differs between layers.

**Layer 5.** At one week, the mean absolute change in attention was larger in scGenePT than in scGPT. In scGenePT, attention decreased for 324 of the 342 gene pairs. All 18 increases were directed towards UBE2C.

![Changes in attention between individual genes at layer 5 in scGPT and scGenePT](followups/myriad-mmd/results/attention/figures/23_layer05_common_scale.png)

**Layer 11.** At one week, the mean absolute change was larger in scGPT. The largest increase between gene groups was in the attention that neural progenitor cell markers SOX11 and DCX assigned to interferon and PD-L1 genes.

![Changes in attention between individual genes at layer 11 in scGPT and scGenePT](followups/myriad-mmd/results/attention/figures/08_layer11_common_scale.png)

All four source mice showed this one-week pattern. The exploratory paired sign test gave **p = 0.125**. The gene pairs share inputs and cannot be counted as independent replicates. These changes in attention alone cannot establish gene regulation or a mechanism of radioresistance.

## Original MSc figures

### Observed and model pathway responses

![Observed versus model pathway responses](embedding_analysis/outputs/pathway_observed_vs_model.png)

### Embedding-derived gene programs

![Gene-program response atlas](embedding_analysis/outputs/all_program_response_atlas.png)

These two figures come from the original MSc analysis. The follow-up retains
the original workflows and stores the revised outputs separately.

## Data and reproducibility

Raw and formatted study datasets, cell metadata and prediction arrays are
excluded. Notebook execution outputs are cleared. See [data availability](DATA_AVAILABILITY.md).
The package records describe the inspected Myriad model environments. The
[environment guide](environments/README.md) explains their scope and the
additional embedding-analysis requirements.

Training and model-specific analysis implementations are preserved from the
selected source files. The common attention launcher only selects an implementation.
See [provenance](docs/PROVENANCE.md) for checkpoint and software-version context.

## Credits and upstream dependencies

Computational work used the [UCL Myriad research computing service](https://www.rc.ucl.ac.uk/docs/Clusters/Myriad/).

This repository contains project-specific training and analysis scripts that use
the official [scGPT](https://github.com/bowang-lab/scGPT) and
[scGenePT](https://github.com/czi-ai/scGenePT) projects. Clone those repositories
separately and follow their installation instructions.

The upstream scGPT and scGenePT software is MIT-licensed. Preserve the relevant
copyright and license notices when redistributing upstream code. Model weights,
gene embeddings and datasets may have additional terms specified by their
providers. This notice does not license the original code in this repository.
