#!/bin/bash
# (Written with help from Claude, an LLM.)
# One-time environment setup on the Duke Compute Cluster.
# Run from the repo root on a login node:   bash scripts/dcc_setup.sh
# Takes ~10-15 minutes. Safe to re-run: it skips steps that are already done.
set -euo pipefail

WORK_DIR="/work/${USER}"
CONDA_ROOT="${WORK_DIR}/miniforge3"
ENV_NAME="foodlens"

mkdir -p "${WORK_DIR}"

# 1. Miniforge (conda) installed in /work so it doesn't fill your home quota.
if [ ! -d "${CONDA_ROOT}" ]; then
  echo ">>> Installing Miniforge into ${CONDA_ROOT}"
  curl -fsSL -o /tmp/miniforge_${USER}.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash /tmp/miniforge_${USER}.sh -b -p "${CONDA_ROOT}"
  rm -f /tmp/miniforge_${USER}.sh
fi
source "${CONDA_ROOT}/etc/profile.d/conda.sh"

# 2. Python environment.
if ! conda env list | grep -q "^${ENV_NAME} "; then
  echo ">>> Creating conda env ${ENV_NAME}"
  conda create -y -n "${ENV_NAME}" python=3.11
fi
conda activate "${ENV_NAME}"

# 3. Packages. The default PyTorch wheels include CUDA, so no module loads are needed.
echo ">>> Installing Python packages"
pip install --upgrade pip
pip install -r requirements.txt

# 4. Sanity check (no GPU on login nodes, so CUDA=False here is expected).
python - <<'EOF'
import torch, torchvision, transformers, datasets, sklearn
print("torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| transformers", transformers.__version__, "| datasets", datasets.__version__)
print("CUDA available on this node:", torch.cuda.is_available(), "(False is normal on a login node)")
EOF

echo ">>> Done. In every new session run:  source scripts/env.sh"
