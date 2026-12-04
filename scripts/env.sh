#!/bin/bash
# (Written with help from Claude, an LLM.)
# Shared environment for every DCC session and job. Use with:  source scripts/env.sh
# Everything big (conda env, dataset, model cache, checkpoints) lives in /work,
# not your home directory, which has a small quota.

export WORK_DIR="/work/${USER}"
export PROJECT_WORK="${WORK_DIR}/food-lens"          # data, embeddings, checkpoints
export HF_HOME="${WORK_DIR}/hf_cache"                # Hugging Face datasets + models cache
export TORCH_HOME="${WORK_DIR}/torch_cache"          # torchvision weights cache
export CONDA_ROOT="${WORK_DIR}/miniforge3"
export ENV_NAME="foodlens"

mkdir -p "${PROJECT_WORK}"/{embeddings,checkpoints,results} "${HF_HOME}" "${TORCH_HOME}"

if [ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
  source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  conda activate "${ENV_NAME}" 2>/dev/null || echo "[env.sh] conda env '${ENV_NAME}' not found; run scripts/dcc_setup.sh first"
else
  echo "[env.sh] Miniforge not installed yet; run scripts/dcc_setup.sh first"
fi
