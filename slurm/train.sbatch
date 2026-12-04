#!/bin/bash
# (Written with help from Claude, an LLM.)
# Template for GPU jobs. Pass the Python command after the script name, e.g.:
#   sbatch slurm/train.sbatch python src/clip_probe.py
#   sbatch slurm/train.sbatch python src/train.py --epochs 4
#SBATCH --job-name=foodlens-train
#SBATCH --partition=gpu-common
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8          # feeds the DataLoader (num_workers=8)
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

source scripts/env.sh
export HF_DATASETS_OFFLINE=1       # everything was cached by download.sbatch
export TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "Running: $@"
"$@"
