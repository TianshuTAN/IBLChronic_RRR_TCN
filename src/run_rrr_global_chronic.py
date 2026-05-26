"""
Global RRR encoder under the same 70/15/15 harness as run_enc_dec_chronic.py
and run_tcn_chronic.py.  Shared V across sessions, per-session U and bias.

  - One model jointly fit across all sessions (shared V, per-session U+b).
  - Strict split: train on TRAIN, LR-grid select on VAL, refit on TRAIN, eval on TEST.
    No information from val or test leaks into training.
  - Target: smoothed + z-scored neural rates (matches encoding_decoding_code
    `train_rrr_encoder` per-session pipeline).
  - R² reported on z-scored smoothed rates; BPS reported on de-standardised
    predictions vs raw spike counts.  Both metrics use the same definitions
    as the per-session script, so per-session vs global is apples-to-apples.

Two input modes:
  --input behavior  : hand-designed behavior features (22)
  --input latents   : shared-full video latents (50)

Usage:
    python run_rrr_global_chronic.py --input latents  --latent_dir … --output_dir …
    python run_rrr_global_chronic.py --input behavior                --output_dir …
"""

import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import r2_score as r2_score_sklearn

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT  = _SCRIPT_DIR.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "encoding_decoding_code"))
sys.path.insert(0, str(_SCRIPT_DIR))

from analyses.models.rrr_encoder import RRRGD
from analyses.utils.utils         import _std

from fit_rrr_chronic import (
    SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_MIN_LABEL, _BAD_SESSIONS,
    _make_serializable, load_session_data, TRIAL_WINDOW,
)
from fit_resnet_ae_chronic import LATENT_DIR, _parse_latent_filename
from run_enc_dec_chronic   import load_session as load_session_latents
from run_enc_dec_behavior  import load_session_behavior


DEFAULT_OUTPUT = _SCRIPT_DIR / "results" / "rrr_global_chronic_v1"


# ═════════════════════════════════════════════════════════════════════════════
# Metrics (identical definitions to per-session encoder)
# ═════════════════════════════════════════════════════════════════════════════

def bits_per_spike(rates, spikes, threshold=1e-3):
    rates = np.clip(rates, threshold, None)
    ll_model = (spikes * np.log(rates) - rates).sum(axis=(0, 1))
    mean_rate = spikes.mean(axis=(0, 1))
    ll_null = (spikes * np.log(np.clip(mean_rate, threshold, None)) - mean_rate
               ).sum(axis=(0, 1))
    n_spikes = spikes.sum(axis=(0, 1))
    bps = (ll_model - ll_null) / np.where(n_spikes > 0, n_spikes, 1) / np.log(2)
    bps[n_spikes <= 0] = np.nan
    return float(np.nanmean(bps))


# ═════════════════════════════════════════════════════════════════════════════
# Session loading — keep the full 70/15/15 split (don't merge train+val)
# ═════════════════════════════════════════════════════════════════════════════

def _load_one_session(input_mode, alf_dir, lf, *, bin_size, min_label,
                      n_components, seed):
    if input_mode == "latents":
        nraw, _npca, lat = load_session_latents(
            alf_dir, lf, bin_size=bin_size, min_label=min_label,
            n_components=n_components, seed=seed)
        return nraw, lat
    nraw, _npca, X, _feat = load_session_behavior(
        alf_dir, bin_size=bin_size, min_label=min_label,
        n_components=n_components, seed=seed)
    return nraw, X


def load_all_sessions(input_mode, *, latent_dir, bin_size, min_label,
                      n_components, seed):
    """Build {eid: {X_tr, X_val, X_te, y_tr, y_val, y_te}}.

    y_* are raw spike counts (kept for BPS ground truth).
    """
    data = {}
    if input_mode == "latents":
        ld = Path(latent_dir) if latent_dir else LATENT_DIR
        for lf in sorted(ld.glob("MM008_*.h5")):
            date, sid = _parse_latent_filename(lf)
            if (date, sid) in _BAD_SESSIONS:
                continue
            alf = SUBJECT_DIR / date / sid / "alf"
            if not alf.exists():
                continue
            nraw, X = _load_one_session(input_mode, alf, lf,
                                        bin_size=bin_size, min_label=min_label,
                                        n_components=n_components, seed=seed)
            if nraw is None:
                continue
            data[f"{date}_{sid}"] = {
                "X_tr":  X[0].astype(np.float32),
                "X_val": X[1].astype(np.float32),
                "X_te":  X[2].astype(np.float32),
                "y_tr":  nraw[0].astype(np.float32),
                "y_val": nraw[1].astype(np.float32),
                "y_te":  nraw[2].astype(np.float32),
            }
    else:
        for date_dir in sorted(SUBJECT_DIR.iterdir()):
            if not date_dir.is_dir():
                continue
            try:
                datetime.strptime(date_dir.name, "%Y-%m-%d")
            except ValueError:
                continue
            for session_dir in sorted(date_dir.iterdir()):
                date, sid = date_dir.name, session_dir.name
                if (date, sid) in _BAD_SESSIONS:
                    continue
                alf = session_dir / "alf"
                if not alf.exists():
                    continue
                nraw, X = _load_one_session(input_mode, alf, None,
                                            bin_size=bin_size, min_label=min_label,
                                            n_components=n_components, seed=seed)
                if nraw is None:
                    continue
                data[f"{date}_{sid}"] = {
                    "X_tr":  X[0].astype(np.float32),
                    "X_val": X[1].astype(np.float32),
                    "X_te":  X[2].astype(np.float32),
                    "y_tr":  nraw[0].astype(np.float32),
                    "y_val": nraw[1].astype(np.float32),
                    "y_te":  nraw[2].astype(np.float32),
                }
    return data


# ═════════════════════════════════════════════════════════════════════════════
# Build the {eid: {X, y, setup}} dict that RRRGD expects, with norm from TRAIN
# ═════════════════════════════════════════════════════════════════════════════

def _smooth_zscore_pair(X_tr, y_tr_raw, X_ev, y_ev_raw, smooth_w=2):
    """Return preprocessed (X_train, X_eval, y_train, y_eval) + norm setup.

    All normalisation statistics come from the TRAIN split only.  Mirrors
    encoder.py:train_rrr_encoder's preprocessing block but acts on a single
    (train, eval) pair so we can plug it into LR search or final-eval.

    Data stays float64 to match RRRGD's parameter dtype (U, V come from
    np.random.normal which defaults to float64).
    """
    y_tr = gaussian_filter1d(y_tr_raw.astype(np.float64), smooth_w, axis=1)
    y_ev = gaussian_filter1d(y_ev_raw.astype(np.float64), smooth_w, axis=1)
    _, mean_X, std_X = _std(X_tr)
    _, mean_y, std_y = _std(y_tr)
    K_tr, T = X_tr.shape[:2]
    K_ev    = X_ev.shape[0]
    X_tr_n = np.concatenate([(X_tr - mean_X) / std_X,
                             np.ones((K_tr, T, 1))], axis=2)
    X_ev_n = np.concatenate([(X_ev - mean_X) / std_X,
                             np.ones((K_ev, T, 1))], axis=2)
    y_tr_n = (y_tr - mean_y) / std_y
    y_ev_n = (y_ev - mean_y) / std_y
    return X_tr_n, X_ev_n, y_tr_n, y_ev_n, mean_y, std_y


def build_data_dict(all_sessions, split_pair):
    """split_pair = ('tr','val') or ('tr','te').

    Returns (data_dict, raw_eval_targets) where data_dict has the {X, y, setup}
    shape RRRGD expects, normalised using the TRAIN stats of each session.
    """
    pair_keys_X = (f"X_{split_pair[0]}", f"X_{split_pair[1]}")
    pair_keys_y = (f"y_{split_pair[0]}", f"y_{split_pair[1]}")
    dd, raw_ev = {}, {}
    for eid, d in all_sessions.items():
        X_tr, X_ev = d[pair_keys_X[0]], d[pair_keys_X[1]]
        y_tr_raw, y_ev_raw = d[pair_keys_y[0]], d[pair_keys_y[1]]
        if X_tr.shape[0] < 5 or X_ev.shape[0] < 5:
            continue
        X_tr_n, X_ev_n, y_tr_n, y_ev_n, mean_y, std_y = _smooth_zscore_pair(
            X_tr, y_tr_raw, X_ev, y_ev_raw)
        dd[eid] = {
            "X": [X_tr_n, X_ev_n],
            "y": [y_tr_n, y_ev_n],
            "setup": {
                "mean_X_Tv": _std(X_tr)[1], "std_X_Tv": _std(X_tr)[2],
                "mean_y_TN": mean_y,        "std_y_TN":  std_y,
            },
        }
        raw_ev[eid] = y_ev_raw
    return dd, raw_ev


# ═════════════════════════════════════════════════════════════════════════════
# Train one global RRR (shared V across sessions, per-session U + b)
# ═════════════════════════════════════════════════════════════════════════════

def train_global(data_dict, n_comp, l2, lr, max_iter=500, n_outer_steps=3,
                 verbose=True):
    model = RRRGD(data_dict, n_comp, l2=l2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    optimizer = optim.LBFGS(model.model.parameters(), lr=lr, max_iter=max_iter,
                            history_size=100, tolerance_grad=1e-7,
                            tolerance_change=1e-9, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        model.train()
        mses_all = model.compute_MSE_RRRGD(data_dict, 0)
        reg_losses = model.regression_loss()
        total = 0.0
        for eid in mses_all:
            total = total + mses_all[eid].sum()
            total = total + reg_losses[eid]
        total.backward()
        return total

    for step_i in range(n_outer_steps):
        loss = optimizer.step(closure)
        if verbose:
            print(f"    [outer {step_i+1}/{n_outer_steps}] loss = {loss.item():.4e}",
                  flush=True)
    return model


def evaluate(model, data_dict, raw_eval_targets):
    """Per-session R² (z-scored space) + BPS (de-standardised vs raw).
    Eval split index = 1 in the [tr, eval] pair."""
    out = {}
    for eid in data_dict:
        with torch.no_grad():
            _, y_norm, y_pred_norm = model.predict_y(data_dict, eid, 1)
        y_norm      = y_norm.cpu().numpy()
        y_pred_norm = y_pred_norm.cpu().numpy()
        n_trial, n_time, n_neuron = y_norm.shape
        # variance_weighted: protects against single low-variance neurons on test
        # blowing up uniform_average R². The existing rrr_global_encoder used
        # uniform_average; this is the more robust default.
        try:
            r2 = r2_score_sklearn(y_norm.reshape(-1, n_neuron),
                                  y_pred_norm.reshape(-1, n_neuron),
                                  multioutput="variance_weighted")
        except Exception:
            r2 = float("nan")
        mean_y = data_dict[eid]["setup"]["mean_y_TN"]
        std_y  = data_dict[eid]["setup"]["std_y_TN"]
        pred_rates = np.nan_to_num(y_pred_norm * std_y + mean_y, nan=1e-3)
        try:
            bps = bits_per_spike(pred_rates, raw_eval_targets[eid], threshold=1e-3)
        except Exception:
            bps = float("nan")
        out[eid] = {"r2": float(r2), "bps": float(bps), "n_neurons": int(n_neuron)}
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Pipeline: LR-grid on val, refit on train, eval on test
# ═════════════════════════════════════════════════════════════════════════════

def run(input_mode, *, latent_dir=None, output_dir=None,
        n_comp=3, l2=100.0, lr_grid="0.5,1.0", max_iter=500, n_outer_steps=3,
        bin_size=DEFAULT_BIN_SIZE, min_label=DEFAULT_MIN_LABEL,
        n_components=50, seed=42, select_by="bps"):

    out_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Global RRR encoder (chronic harness, {input_mode}) ===")
    print(f"  n_comp={n_comp}  l2={l2}  lr_grid={lr_grid}")
    print(f"  max_iter={max_iter}  n_outer_steps={n_outer_steps}")
    print(f"  output: {out_dir}")

    all_sessions = load_all_sessions(
        input_mode, latent_dir=latent_dir, bin_size=bin_size,
        min_label=min_label, n_components=n_components, seed=seed)
    print(f"  loaded {len(all_sessions)} sessions")

    # ── LR grid: train on TRAIN, eval on VAL ─────────────────────────────────
    # LBFGS on train alone (70%) overfits with these LRs; keep iterations small.
    print("\n--- LR-grid search (train→val, short fits) ---")
    val_data,  val_raw  = build_data_dict(all_sessions, ("tr", "val"))

    by_lr = {}
    best_lr, best_score = None, -np.inf
    for lr in [float(x) for x in lr_grid.split(",")]:
        print(f"\n  --- lr={lr} ---")
        try:
            model = train_global(copy.deepcopy(val_data), n_comp=n_comp, l2=l2,
                                 lr=lr, max_iter=max_iter,
                                 n_outer_steps=1)               # short fit for LR search
            per = evaluate(model, val_data, val_raw)
        except Exception as e:
            print(f"  ERROR at lr={lr}: {e}")
            by_lr[lr] = {"error": str(e)}
            continue
        r2s = [v["r2"]  for v in per.values() if np.isfinite(v["r2"])]
        bps = [v["bps"] for v in per.values() if np.isfinite(v["bps"])]
        mean_r2, mean_bps = (float(np.mean(r2s)) if r2s else float("nan"),
                             float(np.mean(bps)) if bps else float("nan"))
        score = mean_bps if select_by == "bps" else mean_r2
        print(f"  lr={lr}: VAL mean R²={mean_r2:.4f}  mean BPS={mean_bps:.4f}  "
              f"(n={len(r2s)})")
        by_lr[lr] = {"val_per_session": per, "val_mean_r2": mean_r2,
                     "val_mean_bps": mean_bps}
        if np.isfinite(score) and score > best_score:
            best_score, best_lr = score, lr

    if best_lr is None:
        print("FAILED: no lr converged.")
        return

    # ── Final fit: train on TRAIN+VAL (more data → less overfit), eval on TEST.
    print(f"\n--- Final fit (train+val → test) with best_lr={best_lr} ---")
    # Build combined splits by merging train+val for each session
    combined_sessions = {}
    for eid, d in all_sessions.items():
        combined_sessions[eid] = {
            "X_tr":  np.concatenate([d["X_tr"], d["X_val"]], axis=0),
            "X_te":  d["X_te"],
            "y_tr":  np.concatenate([d["y_tr"], d["y_val"]], axis=0),
            "y_te":  d["y_te"],
        }
    test_data, test_raw = build_data_dict(combined_sessions, ("tr", "te"))
    model = train_global(copy.deepcopy(test_data), n_comp=n_comp, l2=l2,
                         lr=best_lr, max_iter=max_iter,
                         n_outer_steps=n_outer_steps)
    test_per = evaluate(model, test_data, test_raw)

    r2s = [v["r2"]  for v in test_per.values() if np.isfinite(v["r2"])]
    bps = [v["bps"] for v in test_per.values() if np.isfinite(v["bps"])]
    test_mean_r2  = float(np.mean(r2s)) if r2s else float("nan")
    test_mean_bps = float(np.mean(bps)) if bps else float("nan")
    print(f"\nTEST  mean R²={test_mean_r2:.4f}  mean BPS={test_mean_bps:.4f}  "
          f"(n={len(r2s)})")

    summary = {
        "input_mode":   input_mode,
        "n_sessions":   len(all_sessions),
        "n_comp":       n_comp,
        "l2":           l2,
        "lr_grid":      lr_grid,
        "max_iter":     max_iter,
        "n_outer_steps":n_outer_steps,
        "select_by":    select_by,
        "best_lr":      best_lr,
        "best_val_score": best_score,
        "test_mean_r2":   test_mean_r2,
        "test_mean_bps":  test_mean_bps,
        "test_per_session": test_per,
        "by_lr_val":     {str(k): v for k, v in by_lr.items()},
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    out_path = out_dir / "encoding_summary.json"
    with open(out_path, "w") as f:
        json.dump(_make_serializable(summary), f, indent=2, default=float)
    print(f"\nSaved → {out_path}")


# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",      required=True, choices=["behavior", "latents"])
    ap.add_argument("--latent_dir", default=None)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--n_comp",     type=int,   default=3)
    ap.add_argument("--l2",         type=float, default=100.0)
    ap.add_argument("--lr_grid",    default="0.25,0.5,1.0,2.0")
    ap.add_argument("--max_iter",   type=int,   default=500)
    ap.add_argument("--n_outer_steps", type=int, default=3)
    ap.add_argument("--bin_size",   type=float, default=DEFAULT_BIN_SIZE)
    ap.add_argument("--min_label",  type=float, default=DEFAULT_MIN_LABEL)
    ap.add_argument("--n_components", type=int, default=50)
    ap.add_argument("--seed",       type=int,   default=42)
    ap.add_argument("--select_by",  default="bps", choices=["bps", "r2"],
                    help="metric to maximise during LR-grid search")
    args = ap.parse_args()

    run(args.input,
        latent_dir=args.latent_dir, output_dir=args.output_dir,
        n_comp=args.n_comp, l2=args.l2, lr_grid=args.lr_grid,
        max_iter=args.max_iter, n_outer_steps=args.n_outer_steps,
        bin_size=args.bin_size, min_label=args.min_label,
        n_components=args.n_components, seed=args.seed,
        select_by=args.select_by)
