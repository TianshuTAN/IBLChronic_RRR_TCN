"""
Fit RRR encoding models using ResNet-AE video latents as features.

Loads pre-extracted video latents (data/video_latents/MM008_<date>_<session>.h5)
and neural spike data from local ALF files, then evaluates encoding performance
using the same cross-validated RRR pipeline as the other chronic models.

Usage:
    python fit_resnet_ae_chronic.py [--n_components 50] [--ranks 1,2,3,5,10]
    python fit_resnet_ae_chronic.py --plot_only
    python fit_resnet_ae_chronic.py --plot_only --rrr_ckpt results/rrr_chronic/rrr_checkpoint.json --tcn_ckpt results/tcn_v1/tcn_checkpoint.json
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
import pandas as pd

from fit_rrr_chronic import (
    DATA_ROOT, SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL, DEFAULT_ALIGN, TRIAL_WINDOW,
    load_spikes, bin_spikes_trial_aligned, fit_rrr, predict_rrr,
    compute_metrics, _make_serializable, filter_bad_sessions, _BAD_SESSIONS,
)

_SCRIPT_DIR = Path(__file__).parent
LATENT_DIR  = _SCRIPT_DIR.parent.parent / "data" / "video_latents"
OUTPUT_DIR  = _SCRIPT_DIR / "results" / "resnet_ae_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_N_COMPONENTS = 50
DEFAULT_RANKS        = [1, 2, 3, 5, 10]
DEFAULT_L2_VALUES    = (0.1, 1.0, 10.0, 100.0)


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

def _trial_valid_mask(alf_dir: Path, align_event: str = DEFAULT_ALIGN):
    """Return (trials_df_filtered, valid_idx_into_raw_table, h5_valid_idx_into_raw_table)."""
    trials_path = alf_dir / "_ibl_trials.table.pqt"
    if not trials_path.exists():
        return None, None, None
    trials = pd.read_parquet(trials_path)
    # H5 was built filtering only on feedback_times.notna()
    h5_valid_idx = np.where(trials["feedback_times"].notna().values)[0]
    valid = trials["stimOn_times"].notna() & trials["feedback_times"].notna()
    if "choice" in trials.columns:
        valid &= trials["choice"] != 0
    if align_event in trials.columns:
        valid &= trials[align_event].notna()
    valid_idx = np.where(valid.values)[0]
    return trials[valid].reset_index(drop=True), valid_idx, h5_valid_idx


def load_latents(latent_path: Path, valid_idx: np.ndarray,
                 n_trials_valid: int,
                 h5_valid_idx: np.ndarray | None = None) -> np.ndarray | None:
    """
    Load (B, T, D) latents from h5 and align to valid neural trials.

    Handles three cases:
      - latents extracted for all raw trials → subset with valid_idx
      - latents pre-filtered to valid trials → use directly
      - latents pre-filtered by feedback_times.notna() (shared H5) → map via h5_valid_idx
    """
    with h5py.File(latent_path, "r") as f:
        latents = f["latents"][:]   # (n_latent_trials, T, D)

    n_latent = latents.shape[0]

    if n_latent == n_trials_valid:
        return latents
    if n_latent >= valid_idx.max() + 1:
        return latents[valid_idx]

    # Shared H5 case: H5 built with feedback_times.notna() pre-filter.
    # Map neural valid_idx (raw table positions) → positions within h5_valid_idx.
    if h5_valid_idx is not None and n_latent == len(h5_valid_idx):
        h5_pos = np.searchsorted(h5_valid_idx, valid_idx)
        if (h5_pos < len(h5_valid_idx)).all() and (h5_valid_idx[h5_pos] == valid_idx).all():
            return latents[h5_pos]

    print(f"  [latents] Trial count mismatch: latents={n_latent}, "
          f"valid neural={n_trials_valid}. Skipping.")
    return None


def load_session_spikes_and_latents(
    alf_dir: Path,
    latent_path: Path,
    bin_size: float = DEFAULT_BIN_SIZE,
    min_label: float = DEFAULT_MIN_LABEL,
    align_event: str = DEFAULT_ALIGN,
    n_components: int = DEFAULT_N_COMPONENTS,
):
    """
    Load neural spikes and video latents for one session.

    Returns
    -------
    X : (n_trials, n_bins, n_components)  — PCA-reduced latents as features
    y : (n_trials, n_bins, n_neurons)     — raw spike counts
    n_per_probe : dict
    """
    trials, valid_idx, h5_valid_idx = _trial_valid_mask(alf_dir, align_event)
    if trials is None or len(trials) < 50:
        return None, None, None

    align_times = trials[align_event].values
    n_bins = int(round((TRIAL_WINDOW[1] - TRIAL_WINDOW[0]) / bin_size))

    # ── Load and align latents ───────────────────────────────────────────
    latents = load_latents(latent_path, valid_idx, len(trials), h5_valid_idx)
    if latents is None:
        return None, None, None

    if latents.shape[1] != n_bins:
        print(f"  [latents] Bin count mismatch: latents={latents.shape[1]}, "
              f"expected={n_bins}. Skipping.")
        return None, None, None

    # PCA-reduce latent dimension
    D = latents.shape[2]
    n_comp = min(n_components, D, latents.shape[0] - 1)
    flat = latents.reshape(-1, D)
    pca = PCA(n_components=n_comp, random_state=42)
    X = pca.fit_transform(flat).reshape(len(trials), n_bins, n_comp).astype(np.float32)

    # ── Load and bin spikes ──────────────────────────────────────────────
    all_spike_times, all_spike_clusters = [], []
    cluster_offset = 0
    n_per_probe = {}

    for probe_dir in sorted(alf_dir.glob("probe*")):
        st, sc, n_c = load_spikes(alf_dir, probe_dir.name, min_label)
        if st is None or n_c == 0:
            continue
        all_spike_times.append(st)
        all_spike_clusters.append(sc + cluster_offset)
        n_per_probe[probe_dir.name] = n_c
        cluster_offset += n_c

    if not all_spike_times:
        return None, None, None

    spike_times    = np.concatenate(all_spike_times)
    spike_clusters = np.concatenate(all_spike_clusters)
    sort_idx = np.argsort(spike_times)
    spike_times    = spike_times[sort_idx]
    spike_clusters = spike_clusters[sort_idx]

    y = bin_spikes_trial_aligned(
        spike_times, spike_clusters, cluster_offset,
        align_times, bin_size, TRIAL_WINDOW,
    )  # (n_trials, n_bins, n_neurons)

    return X, y, n_per_probe


# ═══════════════════════════════════════════════════════════════════════════
# Per-session RRR fit (identical pipeline to fit_rrr_chronic.py)
# ═══════════════════════════════════════════════════════════════════════════

def fit_session(X, y, ranks, n_folds=5, l2_values=DEFAULT_L2_VALUES,
                smooth_sigma=DEFAULT_SMOOTH_SIGMA, min_fr=0.5,
                bin_size=DEFAULT_BIN_SIZE):
    n_trials, n_bins, n_feat = X.shape
    _, _, n_neurons_orig = y.shape
    trial_len = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]

    y_smooth = gaussian_filter1d(y.astype(np.float64), smooth_sigma, axis=1)
    mean_fr   = y.sum(axis=(0, 1)) / (n_trials * trial_len)
    good      = mean_fr >= min_fr
    y_smooth  = y_smooth[:, :, good]
    y_raw     = y[:, :, good].astype(np.float64)
    n_neurons = y_smooth.shape[2]
    if n_neurons < 10:
        return None

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    trials_idx = np.arange(n_trials)

    best_score, best_rank, best_l2 = -np.inf, ranks[0], l2_values[0]
    results_by_rank = {}

    for rank in ranks:
        r_best_r2, r_best_l2, r_best_std = -np.inf, l2_values[0], 0.0
        r_best_bps = r_best_r2_raw = r_best_bps_raw = np.nan

        for l2 in l2_values:
            fold_r2, fold_bps, fold_r2_raw, fold_bps_raw = [], [], [], []
            for train_idx, test_idx in kf.split(trials_idx):
                Xtr = X[train_idx].reshape(-1, n_feat)
                Xte = X[test_idx].reshape(-1, n_feat)
                ytr = y_smooth[train_idx].reshape(-1, n_neurons)
                yte = y_smooth[test_idx].reshape(-1, n_neurons)
                yte_raw = y_raw[test_idx].reshape(-1, n_neurons)

                mu = Xtr.mean(0, keepdims=True)
                sg = np.clip(Xtr.std(0, keepdims=True), 1e-8, None)
                Xtr = np.hstack([(Xtr - mu) / sg, np.ones((len(Xtr), 1))])
                Xte = np.hstack([(Xte - mu) / sg, np.ones((len(Xte), 1))])

                B, _, _, _ = fit_rrr(Xtr, ytr, rank, l2=l2)
                yp          = predict_rrr(Xte, B)
                yp_clip     = np.clip(yp, 1e-3, None)

                m     = compute_metrics(yte,     yp,      bin_size_sec=bin_size)
                m_raw = compute_metrics(yte_raw, yp_clip, bin_size_sec=bin_size)
                fold_r2.append(m["r2_mean"])
                fold_bps.append(m.get("bps_mean", np.nan))
                fold_r2_raw.append(m_raw["r2_mean"])
                fold_bps_raw.append(m_raw.get("bps_mean", np.nan))

            mean_r2 = np.mean(fold_r2)
            if mean_r2 > r_best_r2:
                r_best_r2, r_best_l2, r_best_std = mean_r2, l2, np.std(fold_r2)
                r_best_bps     = np.nanmean(fold_bps)
                r_best_r2_raw  = np.nanmean(fold_r2_raw)
                r_best_bps_raw = np.nanmean(fold_bps_raw)

        results_by_rank[rank] = {
            "r2_mean": r_best_r2, "r2_std": r_best_std,
            "bps_mean": r_best_bps, "best_l2": r_best_l2,
            "r2_mean_raw": r_best_r2_raw, "bps_mean_raw": r_best_bps_raw,
        }
        if r_best_r2 > best_score:
            best_score, best_rank, best_l2 = r_best_r2, rank, r_best_l2

    return {
        "results_by_rank": results_by_rank,
        "best_rank": best_rank, "best_l2": best_l2,
        "best_r2": best_score,
        "best_bps":      results_by_rank[best_rank]["bps_mean"],
        "best_r2_raw":   results_by_rank[best_rank]["r2_mean_raw"],
        "best_bps_raw":  results_by_rank[best_rank]["bps_mean_raw"],
        "n_neurons": n_neurons, "n_neurons_orig": n_neurons_orig,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════

def _load_checkpoint(ckpt_path=None):
    p = Path(ckpt_path) if ckpt_path else OUTPUT_DIR / "checkpoint.json"
    if not p.exists():
        return []
    with open(p) as f:
        return json.load(f)


def _save_checkpoint(results, ckpt_path=None):
    p = Path(ckpt_path) if ckpt_path else OUTPUT_DIR / "checkpoint.json"
    with open(p, "w") as f:
        json.dump([_make_serializable(r) for r in results], f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# Run across all sessions
# ═══════════════════════════════════════════════════════════════════════════

def _parse_latent_filename(path: Path):
    """MM008_2023-03-23_001.h5  →  ('2023-03-23', '001')"""
    stem = path.stem  # MM008_2023-03-23_001
    parts = stem.split("_")
    # parts: ['MM008', '2023', '03', '23', '001']  or ['MM008', '2023-03-23', '001']
    if len(parts) == 3:
        _, date, session = parts
    else:
        # handle subject with underscore in name edge case
        date    = "-".join(parts[1:4])
        session = parts[4]
    return date, session


def run_all_sessions(ranks, bin_size, min_label, smooth_sigma, l2_values,
                     n_components, align_event=DEFAULT_ALIGN):
    all_results = _load_checkpoint()
    done = {(r["date"], r["session"]) for r in all_results}

    latent_files = sorted(LATENT_DIR.glob("MM008_*.h5"))
    if not latent_files:
        print(f"No latent files found in {LATENT_DIR}")
        return all_results

    for lf in latent_files:
        date, session = _parse_latent_filename(lf)

        if (date, session) in done:
            print(f"  SKIP (already done): {date}/{session}")
            continue
        if (date, session) in _BAD_SESSIONS:
            print(f"  SKIP (bad session):  {date}/{session}")
            continue

        alf_dir = SUBJECT_DIR / date / session / "alf"
        if not alf_dir.exists():
            print(f"  SKIP (no alf dir):   {date}/{session}")
            continue

        print(f"\n{'='*60}")
        print(f"Session: {date}/{session}")
        print(f"{'='*60}")

        X, y, n_per_probe = load_session_spikes_and_latents(
            alf_dir, lf, bin_size=bin_size, min_label=min_label,
            align_event=align_event, n_components=n_components,
        )
        if X is None:
            print("  SKIPPED (data load failed)")
            continue

        n_trials, n_bins, n_feat = X.shape
        n_neurons = y.shape[2]
        print(f"  X (latents): ({n_trials}, {n_bins}, {n_feat})")
        print(f"  y (spikes):  ({n_trials}, {n_bins}, {n_neurons})")

        if n_neurons < 10:
            print(f"  SKIPPED (too few neurons: {n_neurons})")
            continue

        valid_ranks = [r for r in ranks if r <= n_feat]
        if not valid_ranks:
            valid_ranks = [min(ranks)]

        res = fit_session(X, y, valid_ranks, l2_values=l2_values,
                          smooth_sigma=smooth_sigma, min_fr=min_label,
                          bin_size=bin_size)
        if res is None:
            print("  SKIPPED (fit failed)")
            continue

        record = {
            "date": date, "session": session,
            "best_r2":      res["best_r2"],
            "best_bps":     res["best_bps"],
            "best_r2_raw":  res["best_r2_raw"],
            "best_bps_raw": res["best_bps_raw"],
            "best_rank":    res["best_rank"],
            "best_l2":      res["best_l2"],
            "n_neurons":    res["n_neurons"],
            "n_neurons_orig": res["n_neurons_orig"],
            "n_trials":     n_trials,
            "n_components": n_feat,
            "n_per_probe":  n_per_probe,
        }
        print(f"  R²={res['best_r2']:.4f}  BPS={res['best_bps']:.4f}  "
              f"rank={res['best_rank']}  neurons={res['n_neurons']}")

        all_results.append(record)
        _save_checkpoint(all_results)

    return all_results


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_results(all_results, rrr_ckpt=None, tcn_ckpt=None):
    all_results = filter_bad_sessions(all_results)
    if not all_results:
        print("No results to plot.")
        return

    dates = [r["date"] for r in all_results]
    r2    = [r["best_r2"]  for r in all_results]
    bps   = [r["best_bps"] for r in all_results]
    x     = range(len(dates))

    # ── Encoding quality ─────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

    axes[0].plot(x, r2, "o-", color="#1565C0", lw=2, ms=5)
    axes[0].set_ylabel("R² (smoothed, CV)", fontsize=11)
    axes[0].set_title("ResNet-AE Latent Encoding — R² (Mouse MM008)",
                      fontsize=14, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, bps, "o-", color="#756bb1", lw=2, ms=5)
    axes[1].set_ylabel("BPS (CV)", fontsize=11)
    axes[1].set_title("Bits Per Spike", fontsize=13, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    axes[2].bar(x, [r["n_neurons"] for r in all_results],
                color="#43A047", alpha=0.7, edgecolor="white")
    axes[2].set_ylabel("# neurons", fontsize=11)
    axes[2].set_title("Number of Neurons Per Session", fontsize=13, fontweight="bold")
    axes[2].grid(True, alpha=0.3, axis="y")
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    axes[2].set_xlabel("Session date", fontsize=11)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "encoding_quality.png", dpi=150, bbox_inches="tight")
    print(f"Saved: encoding_quality.png")
    plt.close()

    # ── Comparison plots ─────────────────────────────────────────────────
    def _load(ckpt_path, label):
        p = Path(ckpt_path)
        if not p.exists():
            print(f"[comparison] {label} checkpoint not found: {p}")
            return None
        data = json.load(open(p))
        return filter_bad_sessions(data)

    def _by_key(data):
        return {(r["date"], r["session"]): r for r in data}

    def _comparison_plot(results_a, results_b, label_a, label_b, slug):
        by_a = _by_key(results_a)
        by_b = _by_key(results_b)
        common = sorted(set(by_a) & set(by_b))
        if not common:
            print(f"[comparison] No common sessions for {label_a} vs {label_b}")
            return
        cdates = [k[0] for k in common]
        r2_a = np.array([by_a[k]["best_r2"] for k in common])
        r2_b = np.array([by_b[k]["best_r2"] for k in common])
        cx = np.arange(len(common))

        fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

        axes[0].plot(cx, r2_b, "o-",  color="#1565C0", lw=2, ms=5, label=label_b)
        axes[0].plot(cx, r2_a, "s--", color="#E65100", lw=2, ms=5, label=label_a)
        axes[0].set_ylabel("R² (CV)", fontsize=11)
        axes[0].set_title(f"{label_b} vs {label_a} — R² Comparison (Mouse MM008)",
                          fontsize=13, fontweight="bold")
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        delta = r2_a - r2_b
        axes[1].bar(cx, delta,
                    color=["#43A047" if d >= 0 else "#C62828" for d in delta],
                    alpha=0.8, edgecolor="white")
        axes[1].axhline(0, color="black", lw=0.8, linestyle="--")
        axes[1].set_ylabel(f"ΔR² ({label_a} − {label_b})", fontsize=11)
        axes[1].set_title(
            f"Gain for {label_a}  (mean Δ = {np.nanmean(delta):+.4f}; positive = {label_a} better)",
            fontsize=11)
        axes[1].set_xticks(cx)
        axes[1].set_xticklabels(cdates, rotation=45, ha="right", fontsize=7)
        axes[1].set_xlabel("Session date", fontsize=11)
        axes[1].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        out = OUTPUT_DIR / f"comparison_vs_{slug}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
        plt.close()

    ae_label = "ResNet-AE RRR"
    if rrr_ckpt:
        rrr_data = _load(rrr_ckpt, "Standard RRR")
        if rrr_data:
            _comparison_plot(all_results, rrr_data, ae_label,
                             "Standard RRR", "standard_rrr")
    if tcn_ckpt:
        tcn_data = _load(tcn_ckpt, "TCN")
        if tcn_data:
            _comparison_plot(all_results, tcn_data, ae_label, "TCN", "tcn")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ResNet-AE video latents → RRR encoding for IBL chronic sessions"
    )
    parser.add_argument("--n_components", type=int, default=DEFAULT_N_COMPONENTS,
                        help="PCA components to reduce latents to (default: 50)")
    parser.add_argument("--ranks",    type=str,  default="1,2,3,5,10")
    parser.add_argument("--l2",       type=str,  default="0.1,1.0,10.0,100.0")
    parser.add_argument("--bin_size", type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label", type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--smooth_sigma", type=float, default=DEFAULT_SMOOTH_SIGMA)
    parser.add_argument("--align",    type=str,  default=DEFAULT_ALIGN)
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--rrr_ckpt",  type=str, default=None,
                        help="Standard RRR checkpoint for comparison plot")
    parser.add_argument("--tcn_ckpt",  type=str, default=None,
                        help="TCN checkpoint for comparison plot")
    parser.add_argument("--latent_dir", type=str, default=None,
                        help="Override default latent dir (e.g. data/video_latents_shared)")
    args = parser.parse_args()

    ranks     = [int(r) for r in args.ranks.split(",")]
    l2_values = tuple(float(v) for v in args.l2.split(","))

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.latent_dir:
        LATENT_DIR = Path(args.latent_dir)

    LOG_DIR = _SCRIPT_DIR / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(LOG_DIR / f"resnet_ae_{ts}.log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    if args.plot_only:
        all_results = _load_checkpoint(args.checkpoint)
        if not all_results:
            print("No checkpoint found — nothing to plot.")
            sys.exit(1)
    else:
        all_results = run_all_sessions(
            ranks=ranks, bin_size=args.bin_size, min_label=args.min_label,
            smooth_sigma=args.smooth_sigma, l2_values=l2_values,
            n_components=args.n_components, align_event=args.align,
        )

    print(f"\nCompleted {len(all_results)} sessions")
    plot_results(all_results, rrr_ckpt=args.rrr_ckpt, tcn_ckpt=args.tcn_ckpt)
    print(f"All outputs saved to: {OUTPUT_DIR}")
