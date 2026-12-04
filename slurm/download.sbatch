#!/bin/bash
# (Written with help from Claude, an LLM.)
# Downloads Food-101 + pretrained weights into /work. No GPU needed.
# Submit from the repo root:   sbatch slurm/download.sbatch
#SBATCH --job-name=foodlens-download
#SBATCH --partition=common
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

source scripts/env.sh
python scripts/download.py
