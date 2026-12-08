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

"""Recompute Bio-CPD CPI curves from frozen plot_data arrays.

Uses the same source package and parameters that produced the manuscript
results. Verifies rank-1 and peak count against the frozen JSON references.
"""
import os
import sys
import json
import numpy as np
import pandas as pd

os.environ.update({
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
})
# (package importable; path insert removed)
from biocpd.analysis import (  # noqa: E402
    sliding_window_scan,
    compute_combined_score,
    find_cliff_peaks,
)

BASE = f"{INPUT_ROOT}/derived"
OUT = os.path.join(RESULTS, "rev2_resolution")
PLOT = f"{RESULTS}/plot_data"

DATASETS = ["simulated", "periodontitis", "dfu", "crc", "gc"]
EXPECTED = {
    "simulated": 44.56,
    "periodontitis": 6.828237560002068,
    "dfu": 12.687165902578673,
    "crc": 17.70179319603987,
    "gc": 6.961698033553824,
}

os.makedirs(os.path.join(OUT, "cpi_curves"), exist_ok=True)
os.makedirs(os.path.join(OUT, "verification"), exist_ok=True)

rows = []
for ds in DATASETS:
    print(f"\n=== {ds} ===", flush=True)
    X = np.load(os.path.join(PLOT, ds, "X_hvg.npy"))
    pt = np.load(os.path.join(PLOT, ds, "pseudotime.npy"))
    print(f"X {X.shape} pt {pt.shape} [{pt.min():.3f},{pt.max():.3f}]", flush=True)

    df = sliding_window_scan(
        X, pt, step_ratio=0.02, safe_margin_ratio=0.02,
        min_cells_ratio=0.025, random_state=42,
    )
    df, _, _ = compute_combined_score(df)
    peaks = find_cliff_peaks(df, prominence=0.15, distance=3)
    out_csv = os.path.join(OUT, "cpi_curves", f"{ds}.csv")
    df.to_csv(out_csv, index=False)
    n_peaks = len(peaks)
    rank1 = float(peaks.iloc[0]["t"]) if n_peaks else np.nan
    ref_json = os.path.join(PLOT, ds, "BioCPD_results.json")
    ref = json.load(open(ref_json)) if os.path.exists(ref_json) else {}
    ref_n = ref.get("n_cliff_points", None)
    expected = EXPECTED[ds]
    ok_t = (abs(rank1 - expected) < 1e-6) if np.isfinite(rank1) else False
    ok_n = (n_peaks == ref_n) if ref_n is not None else None
    rows.append({
        "dataset": ds,
        "n_scan": len(df),
        "n_peaks": n_peaks,
        "ref_n_peaks": ref_n,
        "rank1_t": rank1,
        "expected_rank1_t": expected,
        "abs_diff": abs(rank1 - expected) if np.isfinite(rank1) else np.nan,
        "rank1_cpi": float(peaks.iloc[0]["CPI"]) if n_peaks else np.nan,
        "pass_rank1": bool(ok_t),
        "pass_n_peaks": bool(ok_n) if ok_n is not None else "",
    })
    print(f"n_scan={len(df)} n_peaks={n_peaks} (ref {ref_n}) "
          f"rank1={rank1:.12f} expected={expected:.12f} pass={ok_t}",
          flush=True)

check = pd.DataFrame(rows)
check.to_csv(os.path.join(OUT, "verification", "recompute_check.csv"), index=False)
print("\n=== summary ===")
print(check.to_string(index=False))
print("\nall rank1 pass:", bool(check["pass_rank1"].all()))
print("all n_peaks pass:", bool(check["pass_n_peaks"].all()))
