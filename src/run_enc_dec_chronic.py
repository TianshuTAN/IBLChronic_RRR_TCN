"""
Run RRR encoding (latents→neural) and decoding (neural→latents) across
all chronic MM008 sessions, reusing train_rrr_encoder / train_rrr_decoder
from encoding_decoding_code but replacing Ray Tune with a simple lr grid search.

Usage:
    python run_enc_dec_chronic.py [--task encoding|decoding|both]
    python run_enc_dec_chronic.py --task both --num_lr 10 --output_dir /path/to/out
"""

import argparse
import copy
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score as r2_score_sklearn

# ── Path setup ────────────────────────────────────────────────────────────────
_SCRIPT_DIR  = Path(__file__).resolve().parent
_REPO_ROOT   = _SCRIPT_DIR.parent.parent           # IBLChronic/
_ENC_DEC_DIR = _REPO_ROOT / "encoding_decoding_code"
if str(_ENC_DEC_DIR) not in sys.path:
    sys.path.insert(0, str(_ENC_DEC_DIR))

from analyses.utils.encoder import train_rrr_encoder
from analyses.utils.decoder import train_rrr_decoder
from analyses.utils.utils   import set_seed

from fit_rrr_chronic import (
    SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL, DEFAULT_ALIGN, TRIAL_WINDOW,
    filter_bad_sessions, _BAD_SESSIONS, _make_serializable,
)
from fit_resnet_ae_chronic import (
    LATENT_DIR, _trial_valid_mask, load_latents, _parse_latent_filename,
)
from fit_rrr_chronic import load_spikes, bin_spikes_trial_aligned

# ── Output dir ────────────────────────────────────────────────────────────────
OUTPUT_DIR = _SCRIPT_DIR / "results" / "enc_dec_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15   # remaining 0.15 → test


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

def load_session(alf_dir: Path, latent_path: Path,
                 bin_size: float = DEFAULT_BIN_SIZE,
                 min_label: float = DEFAULT_MIN_LABEL,
                 align_event: str = DEFAULT_ALIGN,
                 n_components: int = 50,
                 seed: int = 42):
    """
    Load and split one session into train/val/test.

    Returns
    -------
    neural_raw_splits : tuple of (train, val, test) — raw spike counts (K, T, N)
                        Used as encoding target (y); BPS requires real spike counts.
    neural_pca_splits : tuple of (train, val, test) — PCA-reduced neural (K, T, n_comp)
                        Used as decoding input (X); makes LBFGS well-conditioned.
    latent_splits     : tuple of (train, val, test) — PCA-reduced latents (K, T, D)
    or (None, None, None) on failure.
    """
    from sklearn.decomposition import PCA

    # ── Trial filter + alignment times ───────────────────────────────────
    trials, valid_idx, h5_valid_idx = _trial_valid_mask(alf_dir, align_event)
    if trials is None or len(trials) < 50:
        return None, None, None

    align_times = trials[align_event].values
    n_trials    = len(trials)
    n_bins      = int(round((TRIAL_WINDOW[1] - TRIAL_WINDOW[0]) / bin_size))

    # ── Latents ──────────────────────────────────────────────────────────
    latents_raw = load_latents(latent_path, valid_idx, n_trials, h5_valid_idx)
    if latents_raw is None or latents_raw.shape[1] != n_bins:
        return None, None, None

    D     = latents_raw.shape[2]
    n_comp = min(n_components, D, n_trials - 1)
    pca   = PCA(n_components=n_comp, random_state=42)
    latents = pca.fit_transform(
        latents_raw.reshape(-1, D)
    ).reshape(n_trials, n_bins, n_comp).astype(np.float32)

    # ── Spikes ───────────────────────────────────────────────────────────
    all_st, all_sc, offset = [], [], 0
    for probe_dir in sorted(alf_dir.glob("probe*")):
        st, sc, n_c = load_spikes(alf_dir, probe_dir.name, min_label)
        if st is None or n_c == 0:
            continue
        all_st.append(st)
        all_sc.append(sc + offset)
        offset += n_c
    if not all_st:
        return None, None, None

    spike_times    = np.concatenate(all_st)
    spike_clusters = np.concatenate(all_sc)
    idx = np.argsort(spike_times)
    spike_times    = spike_times[idx]
    spike_clusters = spike_clusters[idx]

    neural_raw = bin_spikes_trial_aligned(
        spike_times, spike_clusters, offset,
        align_times, bin_size, TRIAL_WINDOW,
    ).astype(np.float32)   # (K, T, N)

    if neural_raw.shape[2] < 10:
        return None, None, None

    # ── PCA-reduce neural for decoding input only ─────────────────────────
    # Encoding uses raw spike counts as target (BPS requires non-negative).
    # Decoding uses PCA neural as input so LBFGS is well-conditioned (~350→50).
    N = neural_raw.shape[2]
    n_neural_comp = min(n_components, N, n_trials - 1)
    pca_neural = PCA(n_components=n_neural_comp, random_state=42)
    neural_pca = pca_neural.fit_transform(
        neural_raw.reshape(-1, N)
    ).reshape(n_trials, n_bins, n_neural_comp).astype(np.float32)

    # ── Train / val / test split ──────────────────────────────────────────
    rng  = np.random.default_rng(seed)
    perm = rng.permutation(n_trials)
    n_train = int(n_trials * TRAIN_RATIO)
    n_val   = int(n_trials * VAL_RATIO)

    tr_idx   = perm[:n_train]
    val_idx  = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]

    def _split(arr):
        return arr[tr_idx], arr[val_idx], arr[test_idx]

    return _split(neural_raw), _split(neural_pca), _split(latents)


def make_data_dict(eid, X_splits, y_splits):
    """Pack splits into the {eid: {X, y, setup}} format the RRR functions expect."""
    return {
        eid: {
            "X": list(X_splits),
            "y": list(y_splits),
            "setup": {},
        }
    }


# ═══════════════════════════════════════════════════════════════════════════
# LR grid search (Ray Tune replacement)
# ═══════════════════════════════════════════════════════════════════════════

def _lr_grid(num_lr: int = 10):
    return np.logspace(np.log10(5e-2), np.log10(2), num_lr).tolist()


def tune_and_eval_encoder(neural_raw_splits, latent_splits, eid, num_lr=10):
    """Grid-search lr on train+val, refit on train+test, eval on test.
    Uses raw spike counts as y so BPS is valid."""
    train_n, val_n, test_n = neural_raw_splits
    train_l, val_l, test_l = latent_splits

    best_bps, best_lr = -np.inf, None
    for lr in _lr_grid(num_lr):
        d = make_data_dict(eid, (train_l, val_l), (train_n, val_n))
        try:
            res = train_rrr_encoder({"lr": lr}, copy.deepcopy(d), report_to_tune=False)
            bps = res[eid]["bps"]
            if np.isfinite(bps) and bps > best_bps:
                best_bps, best_lr = bps, lr
        except Exception as e:
            print(f"  [enc lr={lr:.4f}] {e}")

    if best_lr is None:
        return None
    print(f"  [enc] best lr={best_lr:.4f}  val BPS={best_bps:.4f}")

    d_final = make_data_dict(eid, (train_l, test_l), (train_n, test_n))
    return train_rrr_encoder({"lr": best_lr}, copy.deepcopy(d_final), report_to_tune=False)


def tune_and_eval_decoder(neural_pca_splits, latent_splits, eid, num_lr=10):
    """Grid-search lr on train+val, refit on train+test, eval on test.
    Uses PCA-reduced neural as X so LBFGS is well-conditioned."""
    train_n, val_n, test_n = neural_pca_splits
    train_l, val_l, test_l = latent_splits

    best_r2, best_lr = -np.inf, None
    for lr in _lr_grid(num_lr):
        d = make_data_dict(eid, (train_n, val_n), (train_l, val_l))
        try:
            res = train_rrr_decoder({"lr": lr}, copy.deepcopy(d), report_to_tune=False)
            r2 = res[eid]["r2"]
            if np.isfinite(r2) and r2 > best_r2:
                best_r2, best_lr = r2, lr
        except Exception as e:
            print(f"  [dec lr={lr:.4f}] {e}")

    if best_lr is None:
        return None
    print(f"  [dec] best lr={best_lr:.4f}  val R²={best_r2:.4f}")

    d_final = make_data_dict(eid, (train_n, test_n), (train_l, test_l))
    return train_rrr_decoder({"lr": best_lr}, copy.deepcopy(d_final), report_to_tune=False)


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════

def _ckpt_path(task):
    return OUTPUT_DIR / f"{task}_summary.json"

def _load_summary(task):
    p = _ckpt_path(task)
    return json.load(open(p)) if p.exists() else []

def _save_summary(records, task):
    with open(_ckpt_path(task), "w") as f:
        json.dump([_make_serializable(r) for r in records], f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════════════════════

def run(task="both", num_lr=10, n_components=50, seed=42,
        bin_size=DEFAULT_BIN_SIZE, min_label=DEFAULT_MIN_LABEL,
        latent_dir=None):

    tasks = ["encoding", "decoding"] if task == "both" else [task]
    summaries = {t: _load_summary(t) for t in tasks}
    done      = {t: {(r["date"], r["session"]) for r in summaries[t]} for t in tasks}

    _latent_dir = Path(latent_dir) if latent_dir else LATENT_DIR
    latent_files = sorted(_latent_dir.glob("MM008_*.h5"))
    if not latent_files:
        print(f"No latent files in {_latent_dir}")
        return

    for lf in latent_files:
        date, session = _parse_latent_filename(lf)

        if (date, session) in _BAD_SESSIONS:
            print(f"  SKIP (bad session): {date}/{session}")
            continue

        # skip if all requested tasks already done
        if all((date, session) in done[t] for t in tasks):
            print(f"  SKIP (done):        {date}/{session}")
            continue

        alf_dir = SUBJECT_DIR / date / session / "alf"
        if not alf_dir.exists():
            print(f"  SKIP (no alf dir):  {date}/{session}")
            continue

        print(f"\n{'='*60}\nSession: {date}/{session}\n{'='*60}")

        neural_raw_splits, neural_pca_splits, latent_splits = load_session(
            alf_dir, lf, bin_size=bin_size, min_label=min_label,
            n_components=n_components, seed=seed,
        )
        if neural_raw_splits is None:
            print("  SKIPPED (data load failed)")
            continue

        n_trials  = sum(s.shape[0] for s in neural_raw_splits)
        n_neurons = neural_raw_splits[0].shape[2]
        n_latents = latent_splits[0].shape[2]
        print(f"  trials={n_trials}  neurons={n_neurons}  latents={n_latents}")
        eid = f"{date}_{session}"

        for t in tasks:
            if (date, session) in done[t]:
                continue

            print(f"\n  -- {t.upper()} --")
            if t == "encoding":
                result = tune_and_eval_encoder(neural_raw_splits, latent_splits, eid, num_lr)
            else:
                result = tune_and_eval_decoder(neural_pca_splits, latent_splits, eid, num_lr)

            if result is None:
                print(f"  FAILED ({t})")
                continue

            r = result[eid]
            # Save full predictions per session
            sess_dir = OUTPUT_DIR / date / session
            sess_dir.mkdir(parents=True, exist_ok=True)
            np.save(sess_dir / f"{t}_result.npy", result)

            record = {
                "date": date, "session": session,
                "r2":   float(r["r2"]),
                "bps":  float(r.get("bps", np.nan)),
                "n_neurons": n_neurons,
                "n_latents": n_latents,
                "n_trials":  n_trials,
            }
            metric_str = f"R²={r['r2']:.4f}"
            if t == "encoding":
                metric_str += f"  BPS={r.get('bps', float('nan')):.4f}"
            print(f"  {t} test: {metric_str}")

            summaries[t].append(record)
            _save_summary(summaries[t], t)
            done[t].add((date, session))


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_summaries():
    for task in ["encoding", "decoding"]:
        p = _ckpt_path(task)
        if not p.exists():
            continue
        records = filter_bad_sessions(json.load(open(p)))
        if not records:
            continue

        dates = [r["date"] for r in records]
        r2s   = [r["r2"]   for r in records]
        x     = range(len(records))

        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(x, r2s, "o-", color="#1565C0" if task == "encoding" else "#2E7D32",
                lw=2, ms=5)
        ax.set_ylabel("R² (test)", fontsize=11)
        ax.set_title(
            f"RRR {'Encoding (latents→neural)' if task == 'encoding' else 'Decoding (neural→latents)'} "
            f"— Mouse MM008  (mean R²={np.mean(r2s):.4f})",
            fontsize=13, fontweight="bold",
        )
        ax.set_xticks(list(x))
        ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
        ax.set_xlabel("Session date", fontsize=11)
        ax.grid(True, alpha=0.3)

        if task == "encoding":
            bps_vals = [r["bps"] for r in records if np.isfinite(r.get("bps", np.nan))]
            if bps_vals:
                ax2 = ax.twinx()
                ax2.plot(x, [r.get("bps", np.nan) for r in records],
                         "s--", color="#E65100", lw=1.5, ms=4, alpha=0.7, label="BPS")
                ax2.set_ylabel("BPS (test)", fontsize=11, color="#E65100")
                ax2.tick_params(axis="y", labelcolor="#E65100")

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{task}_quality.png", dpi=150, bbox_inches="tight")
        print(f"Saved: {task}_quality.png")
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",        type=str, default="both",
                        choices=["encoding", "decoding", "both"])
    parser.add_argument("--num_lr",      type=int,   default=10,
                        help="Number of lr candidates in grid search")
    parser.add_argument("--n_components", type=int,  default=50)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--bin_size",    type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label",   type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--plot_only",   action="store_true")
    parser.add_argument("--output_dir",  type=str,   default=None)
    parser.add_argument("--latent_dir",  type=str,   default=None,
                        help="Override default latent dir (e.g. data/video_latents_shared)")
    args = parser.parse_args()

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    LOG_DIR = _SCRIPT_DIR / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_DIR / f"enc_dec_{ts}.log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    set_seed(args.seed)

    if args.plot_only:
        plot_summaries()
    else:
        run(
            task=args.task, num_lr=args.num_lr,
            n_components=args.n_components, seed=args.seed,
            bin_size=args.bin_size, min_label=args.min_label,
            latent_dir=args.latent_dir,
        )
        plot_summaries()

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
