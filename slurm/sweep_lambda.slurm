#!/bin/bash
# SLURM array job: sweep the ConvexAdam regularization weight (lambda) for a
# single (dataset, encoder, metric) combination in parallel.
#
# Each array task registers at one lambda value. Five tasks run in parallel
# (one per lambda in the grid below).
#
# Usage:
#   sbatch slurm/sweep_lambda.slurm <dataset> <encoder> <metric>
#
# Examples:
#   sbatch slurm/sweep_lambda.slurm nlst dinov2 lcc
#   sbatch slurm/sweep_lambda.slurm l2r_task1 dinov3 lcc
#
# To change the lambda grid, edit LAMBDAS below and update --array accordingly.

#SBATCH --job-name=fm_sweep
#SBATCH --output=slurm-logs/sweep-%A_%a.out
#SBATCH --error=slurm-logs/sweep-%A_%a.err
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00

set -euo pipefail

DATASET="${1:?usage: sbatch sweep_lambda.slurm <dataset> <encoder> <metric>}"
ENCODER="${2:?usage: sbatch sweep_lambda.slurm <dataset> <encoder> <metric>}"
METRIC="${3:?usage: sbatch sweep_lambda.slurm <dataset> <encoder> <metric>}"

# Lambda grid — index 0..4 maps to one of these values via SLURM_ARRAY_TASK_ID.
# Size of this array must match --array (0-4 means 5 values).
LAMBDAS=(0.05 0.10 0.25 0.50 1.00)
LAMBDA="${LAMBDAS[${SLURM_ARRAY_TASK_ID}]}"

mkdir -p slurm-logs

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ma_foundationreg

echo "Task ${SLURM_ARRAY_TASK_ID}: dataset=${DATASET} encoder=${ENCODER} metric=${METRIC} lambda=${LAMBDA}"

make register \
    DATASET="${DATASET}" \
    ENCODER="${ENCODER}" \
    METRIC="${METRIC}" \
    LAMBDA="${LAMBDA}"
