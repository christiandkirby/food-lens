#!/bin/bash
# (Written with help from Claude, an LLM.)
# Run any project command on a GPU node of the Duke CS cluster. Submit from the repo root:
#   sbatch slurm/train.sbatch python src/train.py --epochs 4
# Output goes to logs/<job name>-<job id>.out. It keeps running if you disconnect.
#SBATCH --job-name=foodlens
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

source /usr/xtmp/$USER/venv/bin/activate
export HF_HOME=/usr/xtmp/$USER/hf_cache
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "Running: $*"
"$@"
