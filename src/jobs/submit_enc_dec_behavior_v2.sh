#!/bin/bash
#SBATCH --job-name=enc_dec_behavior_v2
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

# Per-session LBFGS/Poisson RRR encoder on HAND-DESIGNED behavioral features.
# 22 features (body-camera ROIMotionEnergy included via load_session_data).
module purge
module load miniforge3-python
source $(conda info --base)/etc/profile.d/conda.sh
conda activate beast || { echo "ERROR: failed to activate beast env"; exit 1; }

cd /u/ttan5/Projects/IBLChronic/src/rrr

echo "--- environment ---"
which python
python --version
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

OUT_DIR=/projects/bezq/ttan5/IBL_Chronic_Data/results/enc_dec_behavior_v2
mkdir -p "$OUT_DIR"

echo "--- running LBFGS RRR with HAND-DESIGNED BEHAVIORAL features (22, incl. body ME) ---"
python run_enc_dec_behavior.py \
    --task         encoding \
    --output_dir   "$OUT_DIR" \
    --num_lr       10 \
    --n_components 50

echo "=== Done. Results in $OUT_DIR ==="
