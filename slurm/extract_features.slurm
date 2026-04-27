#!/bin/bash
# Submit a single feature-extraction job for one (dataset, encoder) combination.
#
# Usage:
#   sbatch slurm/extract_features.slurm <dataset> <encoder> [cases]
#
# Examples:
#   sbatch slurm/extract_features.slurm nlst dinov2
#   sbatch slurm/extract_features.slurm l2r_task1 medsam2 0001,0002
#
# Tune the #SBATCH headers below for your cluster's partition names and
# resource policies — these are sensible defaults, not guaranteed to match
# every site.

#SBATCH --job-name=fm_extract
#SBATCH --output=slurm-logs/extract-%j.out
#SBATCH --error=slurm-logs/extract-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail

DATASET="${1:?usage: sbatch extract_features.slurm <dataset> <encoder> [cases]}"
ENCODER="${2:?usage: sbatch extract_features.slurm <dataset> <encoder> [cases]}"
CASES="${3:-all}"

mkdir -p slurm-logs

# Activate the project environment. Replace with your cluster's equivalent
# (e.g., `module load python/3.10` + `source venv/bin/activate`).
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ma_foundationreg

echo "Node:        $(hostname)"
echo "GPU:         $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Dataset:     ${DATASET}"
echo "Encoder:     ${ENCODER}"
echo "Cases:       ${CASES}"

make extract DATASET="${DATASET}" ENCODER="${ENCODER}" CASES="${CASES}"
