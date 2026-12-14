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

Figures 14 and 15 compare both models with the same measured RNA responses.
Here we changed the condition flag on the same 128 held-out control nuclei
from four mice and subtracted each model's control prediction. The population
benchmark above uses observed training controls. The measured contrasts in
these figures compare separate groups of mice. The filled
symbols mark pathways with a false discovery rate (FDR) below 0.05.

**Figure 14 · scGPT.** Both interferon programmes ranked positively at 24 hours.
They reached significance in the predictions at one week.

![Figure 14. Observed and scGPT-predicted Hallmark pathway enrichment at both timepoints](followups/myriad-mmd/results/matched_128/figures/14_scgpt_hallmark.png)

**Figure 15 · scGenePT.** Predicted expression changed very little at 24 hours.
At one week, E2F targets and the G2/M checkpoint showed significant negative
enrichment. Neither interferon programme passed the FDR threshold in scGenePT.

![Figure 15. Observed and scGenePT-predicted Hallmark pathway enrichment at both timepoints](followups/myriad-mmd/results/matched_128/figures/15_scgenept_hallmark.png)

### Gene programmes from static embeddings

**Figures 12 and 13.** Both models grouped the same 19 mitotic genes
in scGPT programme P010 and scGenePT programme P011. Other programmes can
contain different genes across models, even when their pathway labels agree.
Enrichment here measures overlap with a gene set. It gives no direction of
expression change after irradiation.

![Figure 12. Pathway enrichment in scGPT gene programmes](followups/myriad-mmd/results/embedding/figures/12_scgpt_programmes.png)

![Figure 13. Pathway enrichment in scGenePT gene programmes](followups/myriad-mmd/results/embedding/figures/13_scgenept_programmes.png)

### Attention across gene groups and layers

**Figure 5 · Gene groups at layer 11.** At 24 hours, the increase in scGPT
attention from cell-cycle genes to interferon/PD-L1 genes depended on IFIT2.
At one week, the increase remained after omitting any one key gene.

![Figure 5. Changes in attention between groups of query and key genes at layer 11](followups/myriad-mmd/results/attention/figures/05_panel_attention.png)

**Figures 23 and 8 · Layers 5 and 11.** At one week, the average absolute
change across 342 directed gene pairs was larger in scGenePT at layer 5
and in scGPT at layer 11. Each figure uses a common colour scale across
models. The limits differ between layers.

![Figure 23. Layer 5 attention changes on a shared scale for both models](followups/myriad-mmd/results/attention/figures/23_layer05_common_scale.png)

![Figure 8. Layer 11 attention changes on a shared scale for both models](followups/myriad-mmd/results/attention/figures/08_layer11_common_scale.png)

The four source mice agreed on this one-week pattern. The exploratory paired
sign test gave **p = 0.125**. The gene pairs share inputs and cannot be counted
as independent replicates. Attention alone cannot establish gene regulation
or a mechanism of radioresistance.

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
The package records describe the inspected Myriad model environments. A fresh
installation has not been tested during repository preparation; the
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
