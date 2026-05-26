#!/bin/bash
#SBATCH --job-name=tcn_behavior
#SBATCH --account=bezq-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --gpus-per-node=1
#SBATCH --output=/u/ttan5/Projects/IBLChronic/src/rrr/logs/%x_%j.log
#SBATCH --error=/u/ttan5/Projects/IBLChronic/src/rrr/errs/%x_%j.err

# Per-session TCN under the 70/15/15 + lr-grid harness.
# Hand-designed BEHAVIOR features (22, body-ME included).
# Apples-to-apples vs the per-session RRR encoder (same split, same features, same metric).
module purge
module load miniforge3-python
source $(conda info --base)/etc/profile.d/conda.sh
conda activate beast || { echo "ERROR: failed to activate beast env"; exit 1; }

cd /u/ttan5/Projects/IBLChronic/src/rrr
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

OUT_DIR=/projects/bezq/ttan5/IBL_Chronic_Data/results/tcn_behavior_v1
mkdir -p "$OUT_DIR"

echo "--- TCN per-session encoder, BEHAVIOR features ---"
python run_tcn_chronic.py \
    --input       behavior \
    --output_dir  "$OUT_DIR" \
    --num_lr      5 \
    --epochs      100

echo "=== Done. Results in $OUT_DIR ==="
