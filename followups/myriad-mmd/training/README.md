# Training scGPT and scGenePT with MMD

The two trainers are byte-for-byte copies of the scripts saved by the Myriad
runs. Within each family, the weight-zero and weight-0.1 runs saved identical
trainer files. The four JSON files under [configs](configs/) are their recorded
arguments. They describe the original training and evaluation, including the
split design, batch sizes, MMD bandwidth scales and checkpoint selection.

| Model | Myriad jobs, weight 0 and 0.1 | Export selection | Selected epoch, weight 0 and 0.1 |
|---|---|---|---|
| scGPT v13 | 34036, 34037 | Minimum validation MMD² | 55, 14 |
| scGenePT GO-all | 33999, 34000 | Maximum validation Pearson delta | 54, 28 |

These are the original export settings. Job 34000 also saved
`best_mmd_model.pt` at epoch 57. The [population analysis](../analysis/README.md)
replays the original test draws with that checkpoint. The current population,
embedding and attention results all use scGPT epoch 14 and scGenePT epoch 57
for the regularised models. The archived epoch 28 export remains unchanged.
The same-cohort cell split was used for the reported runs. scGenePT uses
the prepared DE rankings for forced masking and does not supervise the
all-zero control flag directly.

## Local assets

- Both trainers take the authorised processed H5AD from [preprocessing](../preprocessing/).
  The archived `adamson` argument is a legacy directory label for this input.
- scGPT takes a model asset directory containing `args.json`, `vocab.json` and
  `best_model.pt`.
- scGenePT needs the upstream scGenePT source checkout and a model asset
  directory containing `pretrained/scgpt/` and `gene_embeddings/`, including
  the model-zoo assets for the GO-all configuration.
- See the existing [Myriad environment notes](../../../environments/README.md)
  for the two runtime stacks. They are environment records. This package was
  checked without rerunning training on Myriad.

## Run a recorded setup

The Python launcher loads the matching JSON and substitutes the supplied
data, model and output paths. It lets scGPT create a new run directory name.
Run it in the appropriate activated model environment. For example:

```bash
python run_training.py scgpt --mmd-weight 0.1 \
  --data "$DATA_H5AD" --model-assets "$MODEL_ASSETS" --output "$RUNS_DIR"

python run_training.py scgenept --mmd-weight 0.1 \
  --data "$DATA_H5AD" --model-assets "$MODEL_ASSETS" --output "$RUNS_DIR" \
  --scgenept-source "$SCGENEPT_SOURCE"
```

Use `--mmd-weight 0` for the corresponding control run. Add
`--print-command` to inspect the generated trainer invocation without
starting a job. Pass `--data-dir` to set the GEARS cache location explicitly.

## Myriad submission example

The new Sun Grid Engine wrapper is based on the saved run arguments and
the earlier module setup. Submit from this directory. Exported variables
should point to local assets and an output path writable by the job.

```bash
# scGPT requires DATA_H5AD, MODEL_ASSETS, RUNS_DIR and SCGPT_VENV.
qsub -v MODEL=scgpt,MMD_WEIGHT=0.1,DATA_H5AD,MODEL_ASSETS,RUNS_DIR,SCGPT_VENV submit_myriad_training.sh

# For scGenePT, set MODEL_ASSETS to its models root and provide SCGENEPT_SOURCE.
qsub -v MODEL=scgenept,MMD_WEIGHT=0.1,DATA_H5AD,MODEL_ASSETS,RUNS_DIR,SCGENEPT_SOURCE submit_myriad_training.sh
```

The scGenePT wrapper defaults to the `scgenept_env` Conda environment. Pass
an exported `SCGENEPT_ENV` to override it. Use the same environment and
inputs in both runs of each comparison. The launcher and training scripts
write local run artifacts, including restricted per-cell exports, to
`RUNS_DIR`.
