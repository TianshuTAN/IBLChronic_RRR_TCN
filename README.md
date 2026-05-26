# MM008 chronic RRR vs TCN encoding comparison

Apples-to-apples comparison of four encoding-model variants on the chronic
IBL recording (Mouse MM008, ~42 sessions, March–June 2023). All four scripts
share the **same 70/15/15 train/val/test split (seed=42), the same LR grid
on val, refit on train, eval on test, the same raw-spike-count BPS metric**.

|                     | Per-session                                  | Global (shared params across sessions)        |
|---------------------|----------------------------------------------|-----------------------------------------------|
| **RRR (LBFGS)**     | `run_enc_dec_behavior.py` (behavior input)   | `run_rrr_global_chronic.py`                   |
|                     | `run_enc_dec_chronic.py`  (latent input)     |                                               |
| **TCN (Keypoints)** | `run_tcn_chronic.py` (`--input {behavior,latents}`) | `run_tcn_global_chronic.py` (`--input {behavior,latents}`) |

## Layout

```
src/
├── fit_rrr_chronic.py          # base data loader (load_session_data, bad_sessions)
├── fit_resnet_ae_chronic.py    # video-latent loader
├── bad_sessions.json           # 12 sessions excluded from every run
├── run_enc_dec_chronic.py      # per-session RRR + video latents (LBFGS, RRRGD)
├── run_enc_dec_behavior.py     # per-session RRR + hand-designed behavior features
├── run_rrr_global_chronic.py   # global RRR  (shared V, per-session U + b)
├── run_tcn_chronic.py          # per-session TCN
├── run_tcn_global_chronic.py   # global TCN  (shared core + per-session linear heads)
└── jobs/                       # SLURM submit scripts (one per cell)

encoding_decoding_code/         # RRRGD / LBFGS Poisson encoder library (3rd-party)
└── analyses/{models,utils}/    # do not edit
```

## Reproduce

```bash
conda activate beast      # or your env with torch + facemap + sklearn + ibllib
cd src

# Per-session
sbatch jobs/submit_enc_dec_behavior_v2.sh        # RRR + behavior
sbatch jobs/submit_enc_dec_shared_full.sh        # RRR + video latents
sbatch jobs/submit_tcn_behavior.sh               # TCN + behavior
sbatch jobs/submit_tcn_latents.sh                # TCN + latents

# Global
sbatch jobs/submit_rrr_global_behavior.sh
sbatch jobs/submit_rrr_global_latents.sh
sbatch jobs/submit_tcn_global_behavior.sh
sbatch jobs/submit_tcn_global_latents.sh
```

Each script writes `encoding_summary.json` (per-session + aggregate test R² & BPS)
into its output dir.

## Headline results (test set, n=42 behavior / n=40 latents)

| Model | Input | Mean R² | Mean BPS |
|---|---|---|---|
| RRR per-session | behavior | +0.059 | +0.170 |
| RRR per-session | latents  | +0.055 | +0.153 |
| **TCN per-session** | **behavior** | **+0.088** | **+0.327** |
| **TCN per-session** | **latents**  | **+0.121** | **+0.417** |
| RRR global | behavior | +0.007 | +0.056 |
| RRR global | latents  | +0.010 | +0.030 |
| TCN global | behavior | −0.005 | −0.027 |
| **TCN global** | **latents**  | **+0.102** | **+0.293** |

**BPS** is computed on raw spike counts via Poisson log-likelihood in both
families, so it is comparable across all eight cells.  **R²** is on z-scored
smoothed rates for RRR and on raw spike counts for TCN — comparable within a
family but not across families; rely on BPS for cross-family comparison.

## Data dependencies

Scripts expect:
- `<DATA_ROOT>/churchlandlab_ucla/Subjects/MM008/<date>/<session>/alf/` —
  spike-sorted neural + trial table + behavior signals (paths in `fit_rrr_chronic.py`).
- For latent runs: directory of `MM008_<date>_<session>.h5` shared-full
  video latents from a ResNet-AE trained jointly on all sessions.

Set `DATA_ROOT`, `SUBJECT_DIR`, and `LATENT_DIR` for your environment at the
top of `src/fit_rrr_chronic.py` and `src/fit_resnet_ae_chronic.py`.
