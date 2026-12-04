#!/bin/bash -l
#$ -S /bin/bash
#$ -l h_rt=18:00:00
#$ -l mem=16G
#$ -l gpu=2
#$ -l tmpfs=15G
#$ -N RTGB_MMD
#$ -cwd
#$ -j y

# Submit from the training directory. Select one model and MMD weight per job.
if ! shopt -q login_shell; then
    exec /bin/bash -l "$0" "$@"
fi
set -euo pipefail

: "${MODEL:?Set MODEL=scgpt or MODEL=scgenept}"
: "${DATA_H5AD:?Set DATA_H5AD to the prepared H5AD}"
: "${MODEL_ASSETS:?Set MODEL_ASSETS to the model asset directory}"
: "${RUNS_DIR:?Set RUNS_DIR to a local output directory}"

module purge
case "$MODEL" in
    scgpt)
        : "${SCGPT_VENV:?Set SCGPT_VENV to the scGPT virtual environment directory}"
        module load compilers/gnu/4.9.2
        module load python/3.9.10
        module load cuda/11.8.0/gnu-10.2.0
        source "$SCGPT_VENV/bin/activate"
        export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
        model_args=()
        ;;
    scgenept)
        : "${SCGENEPT_SOURCE:?Set SCGENEPT_SOURCE to the upstream scGenePT checkout}"
        module load compilers/gnu/10.2.0
        module load cuda/11.8.0/gnu-10.2.0
        module load python/miniconda3/24.3.0-0
        : "${UCL_CONDA_PATH:?Miniconda module did not set UCL_CONDA_PATH}"
        source "$UCL_CONDA_PATH/etc/profile.d/conda.sh"
        conda activate "${SCGENEPT_ENV:-scgenept_env}"
        export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
        model_args=(--scgenept-source "$SCGENEPT_SOURCE")
        ;;
    *)
        echo "MODEL must be scgpt or scgenept" >&2
        exit 2
        ;;
esac
if [ -n "${GEARS_DATA_DIR:-}" ]; then
    model_args+=(--data-dir "$GEARS_DATA_DIR")
fi

python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise RuntimeError("The recorded training runs used two visible GPUs.")
print(f"PyTorch {torch.__version__}; {torch.cuda.device_count()} CUDA GPUs visible.")
PY

exec python run_training.py "$MODEL" --mmd-weight "${MMD_WEIGHT:-0.1}" \
    --data "$DATA_H5AD" --model-assets "$MODEL_ASSETS" --output "$RUNS_DIR" \
    "${model_args[@]}"
