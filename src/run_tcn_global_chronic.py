"""
Global TCN encoder under the same 70/15/15 + LR-grid harness as
run_enc_dec_chronic.py / run_tcn_chronic.py.  Architecture:

  - ONE shared TCN core (facemap KeypointsNetwork.core, n_in→n_latents)
  - one per-session linear head (n_latents → N_s neurons)
  - JOINT training: every epoch iterates over all sessions, gradients flow
    through the shared core from each session, two AdamW optimisers
    (core: lr, wd ;  heads: lr * n_sessions, wd=0).
  - LR-grid select on VAL, refit on TRAIN, eval on TEST.

This is the proper analogue of how the global RRR shares V across sessions
(RRRGD): the shared parameter is *learned* under the constraint of fitting
every session simultaneously, rather than being a post-hoc mean of per-session
fits (which is what the earlier frozen-averaged-core attempts did).

Two input modes (same as run_tcn_chronic.py):
  --input behavior  : hand-designed behavior features
  --input latents   : shared-full video latents

Usage:
    python run_tcn_global_chronic.py --input behavior --output_dir /…/tcn_global_behavior_v3
    python run_tcn_global_chronic.py --input latents  --latent_dir /…/video_latents_shared \
                                     --output_dir /…/tcn_global_latents_v1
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
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore")

from facemap.neural_prediction.neural_model import KeypointsNetwork
from scipy.ndimage import gaussian_filter1d

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from fit_rrr_chronic import (
    SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_MIN_LABEL, DEFAULT_ALIGN,
    TRIAL_WINDOW, filter_bad_sessions, _BAD_SESSIONS, _make_serializable,
)
from fit_resnet_ae_chronic import LATENT_DIR, _parse_latent_filename
from run_enc_dec_chronic   import load_session as load_session_latents
from run_enc_dec_behavior  import load_session_behavior

from run_tcn_chronic import (
    DEVICE, compute_r2, compute_bps, _lr_grid_tcn,
    _iter_sessions_for_latents, _iter_sessions_for_behavior,
)

OUTPUT_DIR = _SCRIPT_DIR / "results" / "tcn_global_chronic_v4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SMOOTHING_PENALTY = 0.5


# ═════════════════════════════════════════════════════════════════════════════
# Per-session preprocessing (z-score X & smoothed y using TRAIN stats)
# ═════════════════════════════════════════════════════════════════════════════

def preprocess_session(neural_raw_splits, X_splits, *,
                       smooth_sigma=2.0, min_fr=0.5):
    """Returns dict with normalised train/val/test plus stats, or None."""
    train_n, val_n, test_n = neural_raw_splits
    train_X, val_X, test_X = X_splits
    trial_len  = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]

    # Filter neurons on TRAIN spikes only
    mean_fr = train_n.sum(axis=(0, 1)) / (train_n.shape[0] * trial_len)
    good    = mean_fr >= min_fr
    if good.sum() < 10:
        return None

    # X: per-feature z-score using TRAIN stats
    n_feat   = train_X.shape[2]
    X_flat   = train_X.reshape(-1, n_feat)
    X_mean   = X_flat.mean(0)
    X_std    = np.clip(X_flat.std(0), 1e-8, None)
    def norm_X(arr):
        return ((arr - X_mean) / X_std).astype(np.float32)

    # y: smooth + per-neuron z-score using TRAIN stats
    y_tr_g = train_n[:, :, good]
    y_va_g = val_n  [:, :, good]
    y_te_g = test_n [:, :, good]
    y_tr_smooth = gaussian_filter1d(y_tr_g.astype(np.float64), smooth_sigma, axis=1)
    y_va_smooth = gaussian_filter1d(y_va_g.astype(np.float64), smooth_sigma, axis=1)
    y_te_smooth = gaussian_filter1d(y_te_g.astype(np.float64), smooth_sigma, axis=1)

    N         = int(good.sum())
    ytr_flat  = y_tr_smooth.reshape(-1, N)
    neuron_mu = ytr_flat.mean(0)
    neuron_sd = np.clip(ytr_flat.std(0), 1e-8, None)
    def norm_y(arr):
        return ((arr - neuron_mu) / neuron_sd).astype(np.float32)

    return {
        "X_tr": norm_X(train_X), "X_val": norm_X(val_X), "X_te": norm_X(test_X),
        "y_tr": norm_y(y_tr_smooth), "y_val": norm_y(y_va_smooth), "y_te": norm_y(y_te_smooth),
        "y_raw_te":  y_te_g.astype(np.float64),   # for BPS ground truth
        "y_raw_val": y_va_g.astype(np.float64),   # for BPS in case of val eval
        "neuron_mean": neuron_mu, "neuron_std": neuron_sd,
        "good_neurons": good,
        "n_neurons":   N,
        "n_neurons_orig": int(good.shape[0]),
        "n_trials_tr": train_X.shape[0],
        "n_trials_val": val_X.shape[0],
        "n_trials_te": test_X.shape[0],
        "n_feat":      n_feat,
    }


def load_all_sessions(input_mode, *, latent_dir, bin_size, min_label,
                      n_components, seed):
    """List of preprocessed session dicts; requires all sessions to share n_feat."""
    if input_mode == "latents":
        ld = Path(latent_dir) if latent_dir else LATENT_DIR
        iter_ = list(_iter_sessions_for_latents(ld))
    else:
        iter_ = list(_iter_sessions_for_behavior())

    sessions = []
    for date, session, alf_dir, lf in iter_:
        if input_mode == "latents":
            nraw, _npca, X = load_session_latents(
                alf_dir, lf, bin_size=bin_size, min_label=min_label,
                n_components=n_components, seed=seed)
        else:
            nraw, _npca, X, _feat = load_session_behavior(
                alf_dir, bin_size=bin_size, min_label=min_label,
                n_components=n_components, seed=seed)
        if nraw is None:
            continue
        prep = preprocess_session(nraw, X)
        if prep is None:
            continue
        prep["date"]    = date
        prep["session"] = session
        sessions.append(prep)
        print(f"  loaded {date}/{session}: n_neurons={prep['n_neurons']}  "
              f"trials tr/val/te = {prep['n_trials_tr']}/{prep['n_trials_val']}/{prep['n_trials_te']}",
              flush=True)

    # keep sessions with the modal n_feat (joint model needs one shared n_in)
    from collections import Counter
    if not sessions:
        return sessions
    counts  = Counter(s["n_feat"] for s in sessions)
    modal_v = counts.most_common(1)[0][0]
    kept    = [s for s in sessions if s["n_feat"] == modal_v]
    if len(kept) != len(sessions):
        print(f"  dropped {len(sessions) - len(kept)} non-standard-n_feat sessions; "
              f"kept n_feat={modal_v}, n_sess={len(kept)}")
    return kept


# ═════════════════════════════════════════════════════════════════════════════
# Joint training: shared TCN core + per-session linear heads
# ═════════════════════════════════════════════════════════════════════════════

def _build_model(n_feat, n_latents, n_filt, kernel_size, n_bins, session_sizes):
    """Returns (shared_core, session_heads)."""
    _net = KeypointsNetwork(
        n_in=n_feat, n_out=1,                       # dummy n_out — we only use .core
        n_filt=n_filt, kernel_size=min(kernel_size, n_bins),
        n_latents=n_latents,
    ).to(DEVICE)
    shared_core   = _net.core
    session_heads = nn.ModuleList(
        [nn.Linear(n_latents, N_s) for N_s in session_sizes]
    ).to(DEVICE)
    return shared_core, session_heads


def _forward(shared_core, session_heads, X_t, si, T):
    K          = X_t.shape[0]
    n_latents  = session_heads[si].in_features
    latents    = shared_core(X_t)
    latents    = latents.reshape(K, -1, n_latents)[:, :T, :]
    pred       = session_heads[si](
        latents.reshape(-1, n_latents)
    ).reshape(K, T, -1)
    return pred, latents


def train_joint(sessions, eval_key, *, lr, wd, epochs,
                n_latents, n_filt, kernel_size,
                smoothing_penalty=SMOOTHING_PENALTY,
                patience=15, seed=42):
    """Joint train shared core + per-session heads.

    eval_key in {'val','te'} — which split to use for the early-stopping signal.
    Returns (shared_core, session_heads) loaded with the best-val checkpoint.
    """
    T             = sessions[0]["X_tr"].shape[1]
    n_feat        = sessions[0]["X_tr"].shape[2]
    session_sizes = [s["n_neurons"] for s in sessions]
    n_sessions    = len(sessions)

    shared_core, session_heads = _build_model(
        n_feat, n_latents, n_filt, kernel_size, T, session_sizes)

    opt_core  = torch.optim.AdamW(shared_core.parameters(),   lr=lr,             weight_decay=wd)
    opt_heads = torch.optim.AdamW(session_heads.parameters(), lr=lr * n_sessions, weight_decay=0.0)

    eval_X_key = f"X_{eval_key}"
    eval_y_key = f"y_{eval_key}"

    rng           = np.random.default_rng(seed)
    anneal_epoch  = epochs // 2
    best_val      = np.inf
    best_core_sd  = None
    best_head_sd  = None
    patience_count = 0

    for epoch in range(epochs):
        if epoch == anneal_epoch:
            for pg in opt_core.param_groups:  pg["lr"] /= 10.0
            for pg in opt_heads.param_groups: pg["lr"] /= 10.0

        # ── training pass ────────────────────────────────────────────────────
        shared_core.train(); session_heads.train()
        train_loss = 0.0
        for si in rng.permutation(n_sessions):
            sess = sessions[si]
            X_t  = torch.tensor(sess["X_tr"], dtype=torch.float32, device=DEVICE)
            y_t  = torch.tensor(sess["y_tr"], dtype=torch.float32, device=DEVICE)
            opt_core.zero_grad(); opt_heads.zero_grad()
            pred, _ = _forward(shared_core, session_heads, X_t, si, T)
            loss = ((pred - y_t) ** 2).mean()
            loss = loss + smoothing_penalty * (
                torch.diff(shared_core.features[1].weight) ** 2
            ).sum()
            loss.backward()
            opt_core.step(); opt_heads.step()
            train_loss += loss.item()

        # ── eval pass (= validation) ─────────────────────────────────────────
        shared_core.eval(); session_heads.eval()
        val_loss = 0.0
        with torch.no_grad():
            for si, sess in enumerate(sessions):
                X_t = torch.tensor(sess[eval_X_key], dtype=torch.float32, device=DEVICE)
                y_t = torch.tensor(sess[eval_y_key], dtype=torch.float32, device=DEVICE)
                pred, _ = _forward(shared_core, session_heads, X_t, si, T)
                val_loss += ((pred - y_t) ** 2).mean().item()
        val_loss /= n_sessions

        if val_loss < best_val:
            best_val      = val_loss
            best_core_sd  = {k: v.cpu().clone() for k, v in shared_core.state_dict().items()}
            best_head_sd  = {k: v.cpu().clone() for k, v in session_heads.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"    early stop epoch {epoch+1}  best val_loss={best_val:.5f}", flush=True)
                break

        if (epoch + 1) % 20 == 0:
            print(f"    epoch {epoch+1:3d}/{epochs}  "
                  f"train={train_loss/n_sessions:.5f}  {eval_key}={val_loss:.5f}",
                  flush=True)

    if best_core_sd is not None:
        shared_core.load_state_dict(best_core_sd)
        session_heads.load_state_dict(best_head_sd)
    return shared_core, session_heads, best_val


def evaluate_on_test(shared_core, session_heads, sessions):
    """Per-session R² / BPS on raw spike counts (TEST split)."""
    T = sessions[0]["X_te"].shape[1]
    shared_core.eval(); session_heads.eval()
    out = {}
    with torch.no_grad():
        for si, sess in enumerate(sessions):
            X_t  = torch.tensor(sess["X_te"], dtype=torch.float32, device=DEVICE)
            pred_z, _ = _forward(shared_core, session_heads, X_t, si, T)
            pred_z = pred_z.cpu().numpy()
            pred_smooth = pred_z * sess["neuron_std"] + sess["neuron_mean"]
            pred_counts = np.clip(np.nan_to_num(pred_smooth, nan=1e-3), 1e-3, None)
            N = sess["n_neurons"]
            raw_flat  = sess["y_raw_te"].reshape(-1, N)
            pred_flat = pred_counts.reshape(-1, N)
            out[(sess["date"], sess["session"])] = {
                "r2":  float(np.nanmean(compute_r2(raw_flat, pred_flat))),
                "bps": float(np.nanmean(compute_bps(raw_flat, pred_flat))),
                "n_neurons": N,
            }
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Pipeline: LR-grid on val, refit on train, eval on test
# ═════════════════════════════════════════════════════════════════════════════

def run(input_mode, *, latent_dir=None, num_lr=5, epochs=150, wd=1e-4,
        n_latents=256, n_filt=10, kernel_size=201,
        bin_size=DEFAULT_BIN_SIZE, min_label=DEFAULT_MIN_LABEL,
        n_components=50, seed=42, fixed_lr=None):

    print("\nLoading sessions…", flush=True)
    sessions = load_all_sessions(
        input_mode, latent_dir=latent_dir, bin_size=bin_size,
        min_label=min_label, n_components=n_components, seed=seed)
    print(f"  total sessions: {len(sessions)}", flush=True)
    if len(sessions) < 2:
        raise ValueError("need ≥ 2 sessions")

    # ── LR grid: train on TRAIN, eval on VAL ────────────────────────────────
    by_lr = {}
    best_lr, best_score = None, np.inf
    grid = [fixed_lr] if fixed_lr is not None else _lr_grid_tcn(num_lr)
    print(f"\n--- LR{'(fixed)' if fixed_lr else '-grid'} search (joint train → val): {grid} ---", flush=True)
    for lr in grid:
        print(f"\n  --- lr={lr:.5f} ---", flush=True)
        try:
            core, heads, val_loss = train_joint(
                sessions, eval_key="val",
                lr=lr, wd=wd, epochs=epochs,
                n_latents=n_latents, n_filt=n_filt, kernel_size=kernel_size,
                seed=seed)
        except Exception as e:
            print(f"  ERROR at lr={lr:.5f}: {e}", flush=True)
            by_lr[lr] = {"error": str(e)}
            continue
        print(f"  lr={lr:.5f}  best val loss={val_loss:.5f}", flush=True)
        by_lr[lr] = {"val_loss": val_loss}
        if val_loss < best_score:
            best_score, best_lr = val_loss, lr

    if best_lr is None:
        print("FAILED: no lr converged.")
        return

    # ── Final refit: train on TRAIN, early-stop on TEST is invalid; we
    # use the chosen lr and just train for fixed epochs without test peek.
    # Reuse val for early-stop monitoring so we don't leak test.
    print(f"\n--- Final refit at lr={best_lr:.5f}, eval on TEST ---", flush=True)
    core, heads, _ = train_joint(
        sessions, eval_key="val",
        lr=best_lr, wd=wd, epochs=epochs,
        n_latents=n_latents, n_filt=n_filt, kernel_size=kernel_size,
        seed=seed)
    test_per = evaluate_on_test(core, heads, sessions)

    r2s = [v["r2"]  for v in test_per.values() if np.isfinite(v["r2"])]
    bps = [v["bps"] for v in test_per.values() if np.isfinite(v["bps"])]
    test_mean_r2  = float(np.mean(r2s)) if r2s else float("nan")
    test_mean_bps = float(np.mean(bps)) if bps else float("nan")
    print(f"\nTEST  mean R²={test_mean_r2:+.4f}  mean BPS={test_mean_bps:+.4f}  "
          f"(n={len(r2s)})", flush=True)

    summary = {
        "input_mode":   input_mode,
        "n_sessions":   len(sessions),
        "n_latents":    n_latents,
        "n_filt":       n_filt,
        "kernel_size":  kernel_size,
        "wd":           wd,
        "epochs":       epochs,
        "lr_grid":      _lr_grid_tcn(num_lr),
        "best_lr":      best_lr,
        "best_val_loss": best_score,
        "test_mean_r2":  test_mean_r2,
        "test_mean_bps": test_mean_bps,
        "test_per_session": [
            {"date": d, "session": s, **v}
            for (d, s), v in sorted(test_per.items())
        ],
        "by_lr_val":    {f"{k:.5f}": v for k, v in by_lr.items()},
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_path = OUTPUT_DIR / "encoding_summary.json"
    with open(out_path, "w") as f:
        json.dump(_make_serializable(summary), f, indent=2, default=float)
    print(f"\nSaved → {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════════════

def plot_summary():
    p = OUTPUT_DIR / "encoding_summary.json"
    if not p.exists():
        return
    s = json.load(open(p))
    records = filter_bad_sessions(s["test_per_session"])
    if not records:
        return
    dates = [r["date"] for r in records]
    r2s   = [r["r2"]   for r in records]
    x     = list(range(len(records)))
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(x, r2s, "o-", color="#1565C0", lw=2, ms=5)
    ax.set_ylabel("R² (test, raw spikes)")
    ax.set_title(
        f"Global TCN (shared core + per-session heads) — Mouse MM008  "
        f"(mean R²={np.mean(r2s):.4f}, n={len(r2s)})",
        fontsize=13, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "encoding_quality.png", dpi=150, bbox_inches="tight")
    plt.close()


# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",      required=True, choices=["behavior", "latents"])
    parser.add_argument("--latent_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--num_lr",     type=int,   default=5)
    parser.add_argument("--fixed_lr",   type=float, default=None,
                        help="Bypass LR grid and use this fixed lr.")
    parser.add_argument("--epochs",     type=int,   default=150)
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
        level=logging.INFO, format="%(asctime)s | %(message)s",
        handlers=[logging.FileHandler(LOG_DIR / f"run_tcn_global_{ts}.log"),
                  logging.StreamHandler(sys.stdout)])
    print(f"DEVICE: {DEVICE}")
    print(f"input mode: {args.input}")
    if args.input == "latents":
        print(f"latent_dir: {args.latent_dir or LATENT_DIR}")
    print(f"output_dir: {OUTPUT_DIR}")

    if args.plot_only:
        plot_summary()
    else:
        run(args.input,
            latent_dir=args.latent_dir,
            num_lr=args.num_lr, epochs=args.epochs, wd=args.wd,
            n_latents=args.n_latents, n_filt=args.n_filt,
            kernel_size=args.kernel_size,
            bin_size=args.bin_size, min_label=args.min_label,
            n_components=args.n_components, seed=args.seed,
            fixed_lr=args.fixed_lr)
        plot_summary()

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
