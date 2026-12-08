#!/usr/bin/env python3
# --- make repo root importable (biocpd package + config) ---
import os as _os, sys as _sys
_p = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_p, "config.py")):
    _q = _os.path.dirname(_p)
    if _q == _p:
        break
    _p = _q
_sys.path.insert(0, _p)
from config import BASE as INPUT_ROOT, RESULTS  # noqa: E402

"""True Bio-CPD window-width sensitivity on the simulated dataset.

Varies min_cells_ratio (cells per side) with step_ratio fixed at 0.02.
This is distinct from the existing r_sensitivity_summary.csv, which varied
step_ratio while holding min_cells_ratio at 0.025.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, peak_widths

os.environ.update({
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
})
# (package importable; path insert removed)
from biocpd.analysis import (  # noqa: E402
    sliding_window_scan, compute_combined_score, find_cliff_peaks,
)
from biocpd.auroc import compute_auroc  # noqa: E402

BASE = f"{INPUT_ROOT}/derived"
OUT = os.path.join(RESULTS, "rev2_resolution", "biocpd_window")
PLOT = f"{RESULTS}/plot_data/simulated"
K_VALUES = [0.010, 0.015, 0.020, 0.025, 0.035, 0.050]
STEP_RATIO = 0.02
SAFE_MARGIN = 0.02
PROMINENCE = 0.15
DISTANCE = 3

os.makedirs(OUT, exist_ok=True)

X = np.load(os.path.join(PLOT, "X_hvg.npy"))
pt = np.load(os.path.join(PLOT, "pseudotime.npy"))
span = float(pt.max() - pt.min())
delta = 0.10 * span
step_size = span * STEP_RATIO
n_total = len(pt)

summary_rows, detail_rows = [], []
for k_frac in K_VALUES:
    print(f"\n=== min_cells_ratio={k_frac} ===", flush=True)
    df = sliding_window_scan(
        X, pt, step_ratio=STEP_RATIO, safe_margin_ratio=SAFE_MARGIN,
        min_cells_ratio=k_frac, random_state=42,
    )
    df, _, _ = compute_combined_score(df)
    y = df["combined_score"].values
    peaks = find_cliff_peaks(df, prominence=PROMINENCE, distance=DISTANCE)
    n_peaks = len(peaks)
    rank1 = float(peaks.iloc[0]["t"]) if n_peaks else np.nan
    rank1_cpi = float(peaks.iloc[0]["CPI"]) if n_peaks else np.nan

    # prominence of the rank-1 peak
    all_idx, _ = find_peaks(y, prominence=0, distance=1)
    prom = peak_prominences(y, all_idx)[0]
    rank1_idx = None
    if n_peaks:
        rank1_idx = int(df.index[df["t"] == rank1][0])
        if rank1_idx in all_idx:
            rank1_prom = float(prom[list(all_idx).index(rank1_idx)])
        else:
            rank1_prom = np.nan
    else:
        rank1_prom = np.nan

    # FWHM of rank-1 peak
    fwhm_steps = np.nan
    if rank1_idx is not None:
        try:
            w = peak_widths(y, [rank1_idx], rel_height=0.5)[0][0]
            fwhm_steps = float(w * step_size)
        except Exception:
            pass

    # realized window extents at rank-1
    k_cells = max(10, int(n_total * k_frac))
    if n_peaks:
        left = np.sort(pt[pt < rank1])[-k_cells:]
        right = np.sort(pt[pt >= rank1])[:k_cells]
        left_lo, left_hi = float(left.min()), float(left.max())
        right_lo, right_hi = float(right.min()), float(right.max())
        full_width = float(right.max() - left.min())
    else:
        left_lo = left_hi = right_lo = right_hi = full_width = np.nan

    # AUROC at rank-1 (delta = 0.10 span, no null)
    auroc = np.nan
    if n_peaks:
        try:
            a = compute_auroc(X.astype(np.float64), pt, rank1, delta,
                              n_null=0, random_seed=42)
            auroc = float(a["auroc"]) if a is not None else np.nan
        except Exception as e:
            print("  auroc failed:", e, flush=True)

    summary_rows.append({
        "k_frac": k_frac, "k_cells": k_cells, "n_scan": len(df),
        "n_peaks": n_peaks, "rank1_t": rank1, "rank1_cpi": rank1_cpi,
        "rank1_prominence": rank1_prom, "rank1_fwhm_steps": fwhm_steps,
        "left_lo": left_lo, "left_hi": left_hi,
        "right_lo": right_lo, "right_hi": right_hi,
        "full_width_steps": full_width, "auroc": auroc,
    })
    for i, r in peaks.reset_index(drop=True).iterrows():
        detail_rows.append({
            "k_frac": k_frac, "k_cells": k_cells, "rank": i + 1,
            "t": float(r["t"]), "cpi": float(r["CPI"]),
        })
    print(f"n_scan={len(df)} n_peaks={n_peaks} rank1={rank1:.4f} "
          f"cpi={rank1_cpi:.4f} fwhm={fwhm_steps:.3f} width={full_width:.3f} "
          f"auroc={auroc:.4f}", flush=True)

summary = pd.DataFrame(summary_rows)
summary.to_csv(os.path.join(OUT, "window_sensitivity.csv"), index=False)
pd.DataFrame(detail_rows).to_csv(
    os.path.join(OUT, "window_sensitivity_details.csv"), index=False)

default = summary[(summary["k_frac"] - 0.025).abs() < 1e-12].iloc[0]
print("\n=== summary ===")
print(summary.to_string(index=False))
print("\ndefault 0.025 rank1 =", default["rank1_t"],
      "pass =", abs(default["rank1_t"] - 44.56) < 1e-9)
