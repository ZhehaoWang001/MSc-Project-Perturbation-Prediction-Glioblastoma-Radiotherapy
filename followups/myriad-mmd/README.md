# Myriad MMD follow-up

This follow-up contains the revised mouse-to-human preprocessing, the scGPT
and scGenePT maximum mean discrepancy (MMD) experiments, and the evaluation,
embedding, and attention workflows for the 24-hour and one-week irradiation
responses. The [original MSc workflows](../../README.md) remain available at
their existing paths.

## Code

- [Preprocessing](preprocessing/) queries Ensembl orthologues and prepares the
  mapped expression matrix and condition features. The saved results use the
  inherited highly variable gene (HVG) flag.
- [Training](training/) contains the scGPT v13 and scGenePT trainers, run
  settings, and example Myriad launchers.
- [Attention](attention/) extracts model attention and RNA effects after
  changing the condition flag on a fixed set of control inputs.
- [Analysis](analysis/) contains the evaluation, pathway, and embedding code.
  See its input requirements and the recorded scope of the checks.

## Checkpoints used in the results

| Result | scGPT | scGenePT |
| --- | --- | --- |
| Saved MMD population predictions | Epoch 14, minimum validation MMD | Epoch 57, minimum validation MMD |
| MMD-selected static embeddings and attention | Epoch 14, minimum validation MMD | Epoch 57, minimum validation MMD |

Both regularised models used MMD weight 0.1. For the population benchmark,
we ran scGenePT again at epoch 57 on the original 3,200 test draws for 640
treated nuclei. We kept the original weight-zero checkpoints, including
scGenePT epoch 54 selected by Pearson Delta. The scGenePT comparison therefore
varies both the training loss and checkpoint selection. See the
[reproduction instructions](analysis/README.md) and [validation checks](results/population/population_replay.json).

The separate 128-input analysis used 32 held-out
control nuclei per mouse from four mice represented in training. Each input
was reused under the control, 24-hour, and one-week flags. scGenePT's all-zero
control flag was outside its directly supervised training configurations.
Attention is a model weight and its direction describes query and key
positions. Static embeddings are annotated from gene membership. Their
timepoint overlays use RNA effects with programme membership held fixed.

## Results

[Seven selected figures](results/selected_figures.md) compare RNA pathway
responses, static gene programmes and attention at layers 5 and 11.
The [full results index](results/README.md) also covers population scores,
feature selection and the earlier checkpoint comparisons. For access to study inputs, see
the repository's [data availability statement](../../DATA_AVAILABILITY.md).

Study matrices, cell metadata, split assignments, predictions and checkpoint
weights are required locally for a full rerun. They are outside this folder.
See the workflow READMEs for input names and environments.
