#!/bin/bash
#SBATCH --job-name=rrr_global_latents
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

# Global RRR (shared V across sessions) under the same 70/15/15 + lr-grid
# harness as the per-session encoder. Shared-full video LATENTS.
module purge
module load miniforge3-python
source $(conda info --base)/etc/profile.d/conda.sh
conda activate beast || { echo "ERROR: failed to activate beast env"; exit 1; }

cd /u/ttan5/Projects/IBLChronic/src/rrr
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

OUT_DIR=/projects/bezq/ttan5/IBL_Chronic_Data/results/rrr_global_chronic_latents_v1
LATENT_DIR=/u/ttan5/Projects/IBLChronic/data/video_latents_shared_full
mkdir -p "$OUT_DIR"

echo "--- Global RRR encoder, chronic harness, shared-full LATENTS ---"
python run_rrr_global_chronic.py \
    --input       latents \
    --latent_dir  "$LATENT_DIR" \
    --output_dir  "$OUT_DIR" \
    --n_comp      3 \
    --l2          100 \
    --lr_grid     "0.5,1.0" \
    --max_iter    200 \
    --n_outer_steps 3 \
    --select_by   bps

echo "=== Done. Results in $OUT_DIR ==="
