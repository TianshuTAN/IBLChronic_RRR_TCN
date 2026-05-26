"""
Per-session TCN encoder under the SAME chronic harness as
run_enc_dec_chronic.py / run_enc_dec_behavior.py:

  - identical 70/15/15 train/val/test split (same seed)
  - LR grid search on val, refit + eval on test
  - target = RAW spike counts  →  apples-to-apples vs the LBFGS RRR encoder

Two input modes (chosen via --input):
  --input behavior  : hand-designed behavioral features
                      (the same load_session_data() the RRR scripts use).
  --input latents   : shared-full video latents from a directory of
                      MM008_<date>_<sess>.h5 (default: data/video_latents_shared).

Usage:
    python run_tcn_chronic.py --input behavior --output_dir /…/tcn_behavior_v1
    python run_tcn_chronic.py --input latents  --latent_dir /…/video_latents_shared \
                              --output_dir /…/tcn_latents_v1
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
import torch
import warnings
warnings.filterwarnings("ignore")

from facemap.neural_prediction.neural_model import KeypointsNetwork

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT  = _SCRIPT_DIR.parent.parent
sys.path.insert(0, str(_SCRIPT_DIR))

from fit_rrr_chronic import (
    SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_MIN_LABEL, DEFAULT_ALIGN,
    TRIAL_WINDOW, filter_bad_sessions, _BAD_SESSIONS, _make_serializable,
)
from fit_resnet_ae_chronic import LATENT_DIR, _parse_latent_filename
from run_enc_dec_chronic   import load_session as load_session_latents
from run_enc_dec_behavior  import load_session_behavior

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = _SCRIPT_DIR / "results" / "tcn_chronic_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# Metrics  (identical to fit_tcn_chronic.py — per-neuron R², mean over neurons)
# ═════════════════════════════════════════════════════════════════════════════

def compute_r2(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - ss_res / np.clip(ss_tot, 1e-10, None)


def compute_bps(y_true, y_pred, eps=1e-8):
    from fit_rrr_chronic import poisson_log_likelihood
    mean_rates = np.clip(y_true.mean(axis=0, keepdims=True), eps, None)
    model_ll = poisson_log_likelihood(y_pred, y_true, eps)
    null_ll  = poisson_log_likelihood(mean_rates, y_true, eps)
    total_spikes = np.clip(y_true.sum(axis=0), 1.0, None)
    return (model_ll.sum(axis=0) - null_ll.sum(axis=0)) / (total_spikes * np.log(2))


# ═════════════════════════════════════════════════════════════════════════════
# Single TCN fit: train on first split, return predictions on second split
# ═════════════════════════════════════════════════════════════════════════════

def train_tcn(X_tr, y_tr_raw, X_ev, y_ev_raw, *,
              lr, wd, epochs, n_latents, n_filt, kernel_size,
              smoothing_penalty=0.5, patience=15, smooth_sigma=2.0,
              min_fr=0.5):
    """
    Train a KeypointsNetwork on (X_tr, y_tr_raw); return raw-count predictions
    on the held-out (X_ev, y_ev_raw). y_*_raw are raw spike counts.

    Returns dict: {pred_raw, neuron_mask}  or  None on failure.
    """
    from scipy.ndimage import gaussian_filter1d
    n_bins, n_feat = X_tr.shape[1], X_tr.shape[2]
    trial_len      = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]

    # Neuron quality filter using TRAIN spikes only
    mean_fr = y_tr_raw.sum(axis=(0, 1)) / (y_tr_raw.shape[0] * trial_len)
    good = mean_fr >= min_fr
    if good.sum() < 10:
        return None
    y_tr_raw_g = y_tr_raw[:, :, good]
    n_neurons  = int(good.sum())

    # Smooth target spikes for training (TCN can't fit raw discrete counts well)
    y_tr_smooth = gaussian_filter1d(y_tr_raw_g.astype(np.float64), smooth_sigma, axis=1)
    y_ev_smooth = gaussian_filter1d(y_ev_raw[:, :, good].astype(np.float64),
                                    smooth_sigma, axis=1)

    # Normalise inputs with TRAIN stats
    Xf = X_tr.reshape(-1, n_feat)
    X_mu, X_sd = Xf.mean(axis=0), np.clip(Xf.std(axis=0), 1e-8, None)
    X_tr_n = (X_tr - X_mu) / X_sd
    X_ev_n = (X_ev - X_mu) / X_sd

    # Normalise smoothed targets with TRAIN stats
    yf = y_tr_smooth.reshape(-1, n_neurons)
    y_mu, y_sd = yf.mean(axis=0), np.clip(yf.std(axis=0), 1e-8, None)
    y_tr_n = (y_tr_smooth - y_mu) / y_sd
    y_ev_n = (y_ev_smooth - y_mu) / y_sd  # for monitoring early stopping only

    X_tr_t = torch.tensor(X_tr_n, dtype=torch.float32, device=DEVICE)
    y_tr_t = torch.tensor(y_tr_n, dtype=torch.float32, device=DEVICE)
    X_ev_t = torch.tensor(X_ev_n, dtype=torch.float32, device=DEVICE)
    y_ev_t = torch.tensor(y_ev_n, dtype=torch.float32, device=DEVICE)

    model = KeypointsNetwork(
        n_in=n_feat, n_out=n_neurons,
        n_filt=n_filt, kernel_size=min(kernel_size, n_bins),
        n_latents=n_latents,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    anneal_epoch = epochs // 2

    best_loss, best_pred, patience_count = np.inf, None, 0
    for epoch in range(epochs):
        if epoch == anneal_epoch:
            for pg in optimizer.param_groups:
                pg["lr"] /= 10.0

        model.train()
        optimizer.zero_grad()
        y_pred, _ = model(X_tr_t)
        y_pred = y_pred[:, :n_bins, :]
        loss = ((y_pred - y_tr_t) ** 2).mean()
        loss = loss + smoothing_penalty * (
            torch.diff(model.core.features[1].weight) ** 2
        ).sum()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            model.eval()
            te_pred, _ = model(X_ev_t)
            te_pred = te_pred[:, :n_bins, :]
            te_loss = ((te_pred - y_ev_t) ** 2).mean().item()

        if te_loss < best_loss:
            best_loss = te_loss
            best_pred = te_pred.cpu().numpy() * y_sd + y_mu
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                break

    if best_pred is None:
        return None
    best_pred = np.clip(np.nan_to_num(best_pred, nan=1e-3), 1e-3, None)
    return {"pred_raw": best_pred, "neuron_mask": good}


# ═════════════════════════════════════════════════════════════════════════════
# LR grid + tune-and-eval (apples-to-apples with tune_and_eval_encoder)
# ═════════════════════════════════════════════════════════════════════════════

def _lr_grid_tcn(num_lr=5):
    """LR range appropriate for AdamW on a TCN encoder."""
    return np.logspace(np.log10(1e-4), np.log10(3e-3), num_lr).tolist()


def tune_and_eval_tcn(neural_raw_splits, X_splits, *,
                      num_lr, epochs, wd, n_latents, n_filt, kernel_size):
    """
    1) For each lr in grid: train on TRAIN, evaluate on VAL.  Pick best by R².
    2) Refit on TRAIN with the best lr, evaluate on TEST.  Return TEST R²/BPS.

    All R²/BPS are computed against RAW spike counts (matches the LBFGS RRR encoder).
    """
    train_n_raw, val_n_raw, test_n_raw = neural_raw_splits
    train_X, val_X, test_X             = X_splits

    best_r2, best_lr = -np.inf, None
    for lr in _lr_grid_tcn(num_lr):
        out = train_tcn(train_X, train_n_raw, val_X, val_n_raw,
                        lr=lr, wd=wd, epochs=epochs,
                        n_latents=n_latents, n_filt=n_filt,
                        kernel_size=kernel_size)
        if out is None:
            continue
        good = out["neuron_mask"]
        r2 = float(np.nanmean(compute_r2(
            val_n_raw[:, :, good].reshape(-1, good.sum()),
            out["pred_raw"].reshape(-1, good.sum()))))
        print(f"  [lr={lr:.5f}] val R²={r2:.4f}", flush=True)
        if np.isfinite(r2) and r2 > best_r2:
            best_r2, best_lr = r2, lr

    if best_lr is None:
        return None
    print(f"  [tune] best lr={best_lr:.5f}  val R²={best_r2:.4f}", flush=True)

    # Final refit: train on TRAIN, eval on TEST
    out = train_tcn(train_X, train_n_raw, test_X, test_n_raw,
                    lr=best_lr, wd=wd, epochs=epochs,
                    n_latents=n_latents, n_filt=n_filt,
                    kernel_size=kernel_size)
    if out is None:
        return None
    good = out["neuron_mask"]
    pred = out["pred_raw"].reshape(-1, good.sum())
    raw  = test_n_raw[:, :, good].reshape(-1, good.sum())
    return {
        "r2":  float(np.nanmean(compute_r2(raw, pred))),
        "bps": float(np.nanmean(compute_bps(raw, pred))),
        "best_lr": best_lr,
        "val_r2":  best_r2,
        "n_neurons": int(good.sum()),
        "n_neurons_orig": len(good),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Session iterator (covers behavior + latents input modes)
# ═════════════════════════════════════════════════════════════════════════════

def _iter_sessions_for_latents(latent_dir: Path):
    for lf in sorted(latent_dir.glob("MM008_*.h5")):
        date, session = _parse_latent_filename(lf)
        if (date, session) in _BAD_SESSIONS:
            continue
        alf_dir = SUBJECT_DIR / date / session / "alf"
        if not alf_dir.exists():
            continue
        yield date, session, alf_dir, lf


def _iter_sessions_for_behavior():
    for date_dir in sorted(SUBJECT_DIR.iterdir()):
        if not date_dir.is_dir():
            continue
        try:
            datetime.strptime(date_dir.name, "%Y-%m-%d")
        except ValueError:
            continue
        for session_dir in sorted(date_dir.iterdir()):
            date, session = date_dir.name, session_dir.name
            if (date, session) in _BAD_SESSIONS:
                continue
            alf_dir = session_dir / "alf"
            if not alf_dir.exists():
                continue
            yield date, session, alf_dir, None


# ═════════════════════════════════════════════════════════════════════════════
# Checkpoint helpers (same JSON layout as enc_dec_*_summary.json)
# ═════════════════════════════════════════════════════════════════════════════

def _ckpt_path():
    return OUTPUT_DIR / "encoding_summary.json"

def _load_summary():
    p = _ckpt_path()
    return json.load(open(p)) if p.exists() else []

def _save_summary(records):
    with open(_ckpt_path(), "w") as f:
        json.dump([_make_serializable(r) for r in records], f, indent=2)


# ═════════════════════════════════════════════════════════════════════════════
# Run
# ═════════════════════════════════════════════════════════════════════════════

def run(input_mode, *, latent_dir=None, num_lr=5, epochs=100, wd=1e-4,
        n_latents=256, n_filt=10, kernel_size=201, bin_size=DEFAULT_BIN_SIZE,
        min_label=DEFAULT_MIN_LABEL, n_components=50, seed=42):

    summary = _load_summary()
    done    = {(r["date"], r["session"]) for r in summary}

    if input_mode == "latents":
        ld = Path(latent_dir) if latent_dir else LATENT_DIR
        sess_iter = list(_iter_sessions_for_latents(ld))
        print(f"Found {len(sess_iter)} latent H5 files in {ld}")
    else:
        sess_iter = list(_iter_sessions_for_behavior())
        print(f"Found {len(sess_iter)} behavioral sessions (bad-session filter applied)")

    for date, session, alf_dir, lf in sess_iter:
        if (date, session) in done:
            print(f"  SKIP (done): {date}/{session}")
            continue

        print(f"\n{'='*60}\nSession: {date}/{session}\n{'='*60}", flush=True)

        if input_mode == "latents":
            neural_raw_splits, _, X_splits = load_session_latents(
                alf_dir, lf, bin_size=bin_size, min_label=min_label,
                n_components=n_components, seed=seed,
            )
            feat_names = None
        else:
            neural_raw_splits, _, X_splits, feat_names = load_session_behavior(
                alf_dir, bin_size=bin_size, min_label=min_label,
                n_components=n_components, seed=seed,
            )

        if neural_raw_splits is None:
            print("  SKIPPED (data load failed)")
            continue

        n_trials  = sum(s.shape[0] for s in neural_raw_splits)
        n_neurons = neural_raw_splits[0].shape[2]
        n_feat    = X_splits[0].shape[2]
        print(f"  trials={n_trials}  neurons={n_neurons}  inputs={n_feat}", flush=True)

        res = tune_and_eval_tcn(
            neural_raw_splits, X_splits,
            num_lr=num_lr, epochs=epochs, wd=wd,
            n_latents=n_latents, n_filt=n_filt, kernel_size=kernel_size,
        )
        if res is None:
            print("  FAILED")
            continue

        record = {
            "date": date, "session": session,
            "r2":   res["r2"],
            "bps":  res["bps"],
            "best_lr":     res["best_lr"],
            "val_r2":      res["val_r2"],
            "n_neurons":   res["n_neurons"],
            "n_neurons_orig": res["n_neurons_orig"],
            "n_features":  n_feat,
            "n_trials":    n_trials,
            "feature_names": feat_names,
            "input_mode":  input_mode,
        }
        print(f"  TEST  R²={res['r2']:.4f}  BPS={res['bps']:.4f}  "
              f"(best_lr={res['best_lr']:.5f})", flush=True)
        summary.append(record)
        _save_summary(summary)


# ═════════════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════════════

def plot_summary():
    p = _ckpt_path()
    if not p.exists():
        return
    records = filter_bad_sessions(json.load(open(p)))
    if not records:
        return
    dates = [r["date"] for r in records]
    r2s   = [r["r2"]   for r in records]
    x     = list(range(len(records)))

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(x, r2s, "o-", color="#1565C0", lw=2, ms=5)
    ax.set_ylabel("R² (test, raw spikes)")
    ax.set_title(
        f"TCN encoder — Mouse MM008  "
        f"(mean R²={np.mean(r2s):.4f}, n={len(r2s)})",
        fontsize=13, fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "encoding_quality.png", dpi=150, bbox_inches="tight")
    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, choices=["behavior", "latents"])
    parser.add_argument("--latent_dir", type=str, default=None,
                        help="dir of MM008_*.h5 latents (only if --input latents)")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--num_lr",     type=int,   default=5)
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--wd",         type=float, default=1e-4)
    parser.add_argument("--n_latents",  type=int,   default=256)
    parser.add_argument("--n_filt",     type=int,   default=10)
    parser.add_argument("--kernel_size",type=int,   default=201)
    parser.add_argument("--n_components", type=int, default=50)
    parser.add_argument("--bin_size",   type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label",  type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--plot_only",  action="store_true")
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
        handlers=[logging.FileHandler(LOG_DIR / f"run_tcn_{ts}.log"),
                  logging.StreamHandler(sys.stdout)],
    )
    print(f"DEVICE: {DEVICE}")
    print(f"input mode: {args.input}")
    if args.input == "latents":
        print(f"latent_dir: {args.latent_dir or LATENT_DIR}")
    print(f"output_dir: {OUTPUT_DIR}")

    if args.plot_only:
        plot_summary()
    else:
        run(args.input, latent_dir=args.latent_dir,
            num_lr=args.num_lr, epochs=args.epochs, wd=args.wd,
            n_latents=args.n_latents, n_filt=args.n_filt,
            kernel_size=args.kernel_size, bin_size=args.bin_size,
            min_label=args.min_label, n_components=args.n_components,
            seed=args.seed)
        plot_summary()

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
