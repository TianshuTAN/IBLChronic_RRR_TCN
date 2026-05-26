"""
Run LBFGS-RRR encoding/decoding with HAND-DESIGNED BEHAVIORAL features (the
~17 features used by fit_rrr_chronic / fit_rrr_temporal) instead of video
latents. Same LBFGS optimizer as encoding_decoding_code (PDF Posani et al.
implementation), but with the same inputs as fit_rrr_temporal.

This isolates the model/optimizer effect: it lets us see whether the LBFGS
RRR with behavioral features produces shaped temporal bases (like the PDF
and fit_rrr_temporal), or stays flat as it does with video latents.

Usage:
    python run_enc_dec_behavior.py [--task encoding|decoding|both]
"""

import argparse
import copy
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ── Path setup ────────────────────────────────────────────────────────────────
_SCRIPT_DIR  = Path(__file__).resolve().parent
_REPO_ROOT   = _SCRIPT_DIR.parent.parent
_ENC_DEC_DIR = _REPO_ROOT / "encoding_decoding_code"
if str(_ENC_DEC_DIR) not in sys.path:
    sys.path.insert(0, str(_ENC_DEC_DIR))

from analyses.utils.encoder import train_rrr_encoder
from analyses.utils.decoder import train_rrr_decoder
from analyses.utils.utils   import set_seed

from fit_rrr_chronic import (
    SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_MIN_LABEL, DEFAULT_ALIGN,
    TRIAL_WINDOW, filter_bad_sessions, _BAD_SESSIONS, _make_serializable,
    load_session_data,
)

# Reuse the helpers from run_enc_dec_chronic to keep behavior identical
from run_enc_dec_chronic import (
    TRAIN_RATIO, VAL_RATIO,
    make_data_dict, _lr_grid,
    tune_and_eval_encoder, tune_and_eval_decoder,
)

OUTPUT_DIR = _SCRIPT_DIR / "results" / "enc_dec_behavior_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Data loading — behavioral features (not video latents)
# ═══════════════════════════════════════════════════════════════════════════

def load_session_behavior(alf_dir: Path,
                          bin_size: float = DEFAULT_BIN_SIZE,
                          min_label: float = DEFAULT_MIN_LABEL,
                          align_event: str = DEFAULT_ALIGN,
                          n_components: int = 50,
                          seed: int = 42,
                          drop_features=None):
    """
    Same split logic as run_enc_dec_chronic.load_session, but X comes from
    hand-designed behavioral features (load_session_data) instead of video
    latents. y is raw spike counts; neural_pca is PCA-reduced for decoding.
    """
    from sklearn.decomposition import PCA

    X, y, feat_names, _ = load_session_data(
        alf_dir, bin_size, TRIAL_WINDOW, min_label, align_event=align_event,
        drop_features=drop_features,
    )
    if X is None:
        return None, None, None, None

    n_trials, n_bins, n_feat = X.shape
    n_neurons = y.shape[2]
    if n_neurons < 10 or n_trials < 50:
        return None, None, None, None

    X = X.astype(np.float32)
    y = y.astype(np.float32)

    # PCA-reduce neural for decoding input (same as run_enc_dec_chronic)
    n_neural_comp = min(n_components, n_neurons, n_trials - 1)
    pca_neural = PCA(n_components=n_neural_comp, random_state=42)
    neural_pca = pca_neural.fit_transform(
        y.reshape(-1, n_neurons)
    ).reshape(n_trials, n_bins, n_neural_comp).astype(np.float32)

    # Split (same as run_enc_dec_chronic)
    rng  = np.random.default_rng(seed)
    perm = rng.permutation(n_trials)
    n_train = int(n_trials * TRAIN_RATIO)
    n_val   = int(n_trials * VAL_RATIO)

    tr_idx   = perm[:n_train]
    val_idx  = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]

    def _split(arr):
        return arr[tr_idx], arr[val_idx], arr[test_idx]

    return _split(y), _split(neural_pca), _split(X), feat_names


# ═══════════════════════════════════════════════════════════════════════════
# Run
# ═══════════════════════════════════════════════════════════════════════════

def _ckpt_path(task):
    return OUTPUT_DIR / f"{task}_summary.json"

def _load_summary(task):
    p = _ckpt_path(task)
    return json.load(open(p)) if p.exists() else []

def _save_summary(records, task):
    with open(_ckpt_path(task), "w") as f:
        json.dump([_make_serializable(r) for r in records], f, indent=2)


def run(task="both", num_lr=10, n_components=50, seed=42,
        bin_size=DEFAULT_BIN_SIZE, min_label=DEFAULT_MIN_LABEL,
        drop_features=None):

    tasks = ["encoding", "decoding"] if task == "both" else [task]
    summaries = {t: _load_summary(t) for t in tasks}
    done      = {t: {(r["date"], r["session"]) for r in summaries[t]} for t in tasks}

    # Iterate over all session dirs in SUBJECT_DIR
    for date_dir in sorted(SUBJECT_DIR.iterdir()):
        if not date_dir.is_dir():
            continue
        try:
            datetime.strptime(date_dir.name, "%Y-%m-%d")
        except ValueError:
            continue
        for session_dir in sorted(date_dir.iterdir()):
            date, session = date_dir.name, session_dir.name
            alf_dir = session_dir / "alf"
            if not alf_dir.exists():
                continue
            if (date, session) in _BAD_SESSIONS:
                print(f"  SKIP (bad session): {date}/{session}")
                continue
            if all((date, session) in done[t] for t in tasks):
                print(f"  SKIP (done):        {date}/{session}")
                continue

            print(f"\n{'='*60}\nSession: {date}/{session}\n{'='*60}")

            neural_raw_splits, neural_pca_splits, X_splits, feat_names = \
                load_session_behavior(alf_dir, bin_size=bin_size,
                                      min_label=min_label,
                                      n_components=n_components, seed=seed,
                                      drop_features=drop_features)
            if neural_raw_splits is None:
                print("  SKIPPED (data load failed)")
                continue

            n_trials  = sum(s.shape[0] for s in neural_raw_splits)
            n_neurons = neural_raw_splits[0].shape[2]
            n_feat    = X_splits[0].shape[2]
            print(f"  trials={n_trials}  neurons={n_neurons}  features={n_feat}")
            eid = f"{date}_{session}"

            for t in tasks:
                if (date, session) in done[t]:
                    continue
                print(f"\n  -- {t.upper()} --")
                if t == "encoding":
                    result = tune_and_eval_encoder(
                        neural_raw_splits, X_splits, eid, num_lr,
                    )
                else:
                    result = tune_and_eval_decoder(
                        neural_pca_splits, X_splits, eid, num_lr,
                    )

                if result is None:
                    print(f"  FAILED ({t})")
                    continue

                r = result[eid]
                sess_dir = OUTPUT_DIR / date / session
                sess_dir.mkdir(parents=True, exist_ok=True)
                np.save(sess_dir / f"{t}_result.npy", result)

                record = {
                    "date": date, "session": session,
                    "r2":   float(r["r2"]),
                    "bps":  float(r.get("bps", np.nan)),
                    "n_neurons": n_neurons,
                    "n_features": n_feat,
                    "n_trials":  n_trials,
                    "feature_names": feat_names,
                }
                metric_str = f"R²={r['r2']:.4f}"
                if t == "encoding":
                    metric_str += f"  BPS={r.get('bps', float('nan')):.4f}"
                print(f"  {t} test: {metric_str}")

                summaries[t].append(record)
                _save_summary(summaries[t], t)
                done[t].add((date, session))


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
        ax.set_ylabel("R² (test)")
        ax.set_title(
            f"LBFGS RRR + Behavioral Features — {task} "
            f"(mean R²={np.mean(r2s):.4f})", fontsize=13, fontweight="bold")
        ax.set_xticks(list(x)); ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{task}_quality.png", dpi=150, bbox_inches="tight")
        print(f"Saved: {task}_quality.png")
        plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="both",
                        choices=["encoding", "decoding", "both"])
    parser.add_argument("--num_lr", type=int, default=10)
    parser.add_argument("--n_components", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bin_size", type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label", type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--drop_features", type=str, default=None,
                        help="comma-separated feature names to drop "
                             "(e.g. motion_energy_body)")
    args = parser.parse_args()

    drop_features = ([f.strip() for f in args.drop_features.split(",")]
                     if args.drop_features else None)

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    LOG_DIR = _SCRIPT_DIR / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[logging.FileHandler(LOG_DIR / f"enc_dec_behavior_{ts}.log"),
                  logging.StreamHandler(sys.stdout)],
    )

    set_seed(args.seed)

    if args.plot_only:
        plot_summaries()
    else:
        run(task=args.task, num_lr=args.num_lr,
            n_components=args.n_components, seed=args.seed,
            bin_size=args.bin_size, min_label=args.min_label,
            drop_features=drop_features)
        plot_summaries()

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
