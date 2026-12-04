#!/bin/bash -l
#$ -N myriad-attention
#$ -cwd
#$ -j y
#$ -l h_rt=04:00:00
#$ -l mem=16G
#$ -l gpu=1

set -eo pipefail
submit_dir=${SGE_O_WORKDIR:-"$PWD"}
entry=${MYRIAD_ATTENTION_ENTRY:-"$submit_dir/run_attention.py"}
if [[ ! -f "$entry" ]]; then
    echo "Run qsub from the attention directory or set MYRIAD_ATTENTION_ENTRY to run_attention.py." >&2
    exit 2
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
    module purge
    module load compilers/gnu/10.2.0
    module load cuda/11.8.0/gnu-10.2.0
    module load python/miniconda3/24.3.0-0
    source "${UCL_CONDA_PATH:?The Myriad Miniconda module did not set UCL_CONDA_PATH}/etc/profile.d/conda.sh"
    conda activate "${SCGENEPT_ENV:-scgenept_env}"
fi
python_bin=${PYTHON_BIN:-$(command -v python)}

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${NSLOTS:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
cd "$submit_dir"
echo "Python executable: $python_bin"
exec "$python_bin" -u "$entry" "$@"
