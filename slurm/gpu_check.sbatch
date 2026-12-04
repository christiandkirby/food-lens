#!/bin/bash
# (Written with help from Claude, an LLM.)
# 2-minute test that you can get a GPU and PyTorch sees it.
# Submit from the repo root:   sbatch slurm/gpu_check.sbatch
#SBATCH --job-name=foodlens-gpucheck
#SBATCH --partition=gpu-common
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

source scripts/env.sh
nvidia-smi
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
