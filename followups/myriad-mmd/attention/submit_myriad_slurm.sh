#!/bin/bash
#SBATCH --job-name=myriad-attention
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00

set -euo pipefail
submit_dir=${SLURM_SUBMIT_DIR:-"$PWD"}
entry=${MYRIAD_ATTENTION_ENTRY:-"$submit_dir/run_attention.py"}
python_bin=${PYTHON_BIN:-python}
if [[ ! -f "$entry" ]]; then
    echo "Run sbatch from the attention directory or set MYRIAD_ATTENTION_ENTRY to run_attention.py." >&2
    exit 2
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
cd "$submit_dir"
exec "$python_bin" -u "$entry" "$@"
