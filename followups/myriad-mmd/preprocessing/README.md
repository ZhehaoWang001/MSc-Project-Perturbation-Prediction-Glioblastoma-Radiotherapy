# Mouse-to-human orthologue preprocessing

[Data_reformating_online_orthologues.ipynb](Data_reformating_online_orthologues.ipynb)
is the revised workflow used to prepare the Myriad input. It queries Ensembl
BioMart, prioritises a mouse Ensembl ID match and ranks candidate human
orthologues by the documented selection rule. It retains the original HVG
labels, log-normalisation, binary timepoint columns and the DE rankings
expected by downstream code. It preserves duplicate mapped feature columns
and audits their counts. Splits are assigned later by the model trainers.
Only public reference queries go to Ensembl.

Use authorised raw counts with the metadata and feature annotations checked
by the notebook. Run it in the scGPT project environment with a Python Jupyter
kernel and the listed Scanpy, pandas, NumPy, SciPy and requests dependencies.
Set the paths before starting the kernel, for example:

```bash
export RTGB_INPUT_H5AD=/path/to/rna_malignant_counts.h5ad
export RTGB_OUTPUT_DIR=/path/to/local/prepared_data
# Optional scGPT vocabulary, used only for the coverage audit.
export RTGB_SCGPT_VOCAB=/path/to/scGPT_human/vocab.json
jupyter lab Data_reformating_online_orthologues.ipynb
```

The notebook writes `perturb_processed.h5ad` to the specified output
directory, along with local reference snapshots and audit files.
`RTGB_PROJECT_DIR` can set the root for the default input and output paths.

## Reference data version

The reported experiment used Ensembl Genes 116. The
[reference manifest](ensembl_116_reference.json) records the release,
query fingerprint and public annotation table fingerprint. By default the
notebook queries the live endpoint, so a later run can obtain a different
annotation release. To use the same snapshot, place the archived manifest
at `RTGB_OUTPUT_DIR/orthology_reference/latest_snapshot.json` and its table
at the relative path recorded in that manifest. Set
`RTGB_REFRESH_ORTHOLOGS=0` before starting the kernel to reuse the snapshot.
The table hash is checked before use. `RTGB_BIOMART_URL` can select an
alternative BioMart endpoint.

This publication copy has cleared execution outputs and configurable paths.
The study matrices, downloaded annotations and generated audit files remain
local. The local preparation did not rerun live BioMart or the notebook.
