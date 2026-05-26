#!/bin/bash
#SBATCH --job-name=tcn_global_behavior
#SBATCH --account=bezq-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=20:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --gpus-per-node=1
#SBATCH --output=/u/ttan5/Projects/IBLChronic/src/rrr/logs/%x_%j.log
#SBATCH --error=/u/ttan5/Projects/IBLChronic/src/rrr/errs/%x_%j.err

# Global TCN (joint shared core + per-session linear heads) under the
# 70/15/15 + lr-grid harness.  BEHAVIOR features (22, including body ME).
module purge
module load miniforge3-python
source $(conda info --base)/etc/profile.d/conda.sh
conda activate beast || { echo "ERROR: failed to activate beast env"; exit 1; }

cd /u/ttan5/Projects/IBLChronic/src/rrr
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

OUT_DIR=/projects/bezq/ttan5/IBL_Chronic_Data/results/tcn_global_behavior_v1
mkdir -p "$OUT_DIR"

echo "--- Global TCN (joint, shared core + per-session heads), BEHAVIOR ---"
python run_tcn_global_chronic.py \
    --input       behavior \
    --output_dir  "$OUT_DIR" \
    --num_lr      5 \
    --epochs      150

echo "=== Done. Results in $OUT_DIR ==="
