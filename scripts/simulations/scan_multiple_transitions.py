#!/usr/bin/env python3
"""Detect and score the three abrupt transitions (Figure S1B / Table S1).

Reads the multiple-transition simulation produced by
``simulate_multiple_transitions.R`` and applies the standard Bio-CPD detection
(sliding window, entropy-weighted CPI, find_cliff_peaks with prominence=0.15,
distance=3). Detected peaks are matched one-to-one to the ground-truth centres
(17, 42, 72; tolerance 5 steps) and location errors are reported in
ground-truth order.

Outputs (under $BIOCPD_RESULTS/simulated):
  multiple_transition_scan.csv   one row per ground-truth transition
  multiple_transition_summary.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

# --- make repo root importable (biocpd package + config) ---
_p = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_p, "config.py")):
    _q = os.path.dirname(_p)
    if _q == _p:
        break
    _p = _q
sys.path.insert(0, _p)
from config import BASE, RESULTS  # noqa: E402
import biocpd  # noqa: E402

EXPR = os.path.join(BASE, "simulated", "multiple_expression.csv")
META = os.path.join(BASE, "simulated", "multiple_metadata.csv")
OUT = os.path.join(RESULTS, "simulated")
GT = [17.0, 42.0, 72.0]
TOL = 5.0
N_HVG = 2000


def main():
    os.makedirs(OUT, exist_ok=True)
    expr = pd.read_csv(EXPR, index_col=0)
    meta = pd.read_csv(META, index_col=0)
    X = expr.values.astype(np.float32)
    pt = meta["Step"].values.astype(np.float64)
    if X.shape[1] > N_HVG:
        X = X[:, np.argsort(np.var(X, axis=0))[-N_HVG:]]

    df = biocpd.sliding_window_scan(X, pt, step_ratio=0.02,
                                    safe_margin_ratio=0.02,
                                    min_cells_ratio=0.025, random_state=42)
    df, _, _ = biocpd.compute_combined_score(df)
    peaks = biocpd.find_cliff_peaks(df, prominence=0.15, distance=3)
    det = sorted(float(t) for t in peaks["t"].values)

    # greedy one-to-one match, then report errors in ground-truth order
    used = set()
    matched = {}
    for g in GT:
        cands = [(abs(t - g), t) for t in det if t not in used and abs(t - g) <= TOL]
        if cands:
            _, t = min(cands)
            used.add(t)
            matched[g] = t

    rows = []
    for g in GT:
        t = matched.get(g)
        rows.append(dict(ground_truth=g,
                         detected=t if t is not None else np.nan,
                         location_error=abs(t - g) if t is not None else np.nan))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "multiple_transition_scan.csv"), index=False)

    n_tp = int(res["detected"].notna().sum())
    n_fp = len(det) - n_tp
    summary = {
        "n_true_transitions": len(GT),
        "n_detected_peaks": len(det),
        "n_true_positive": n_tp,
        "n_false_positive": n_fp,
        "n_false_negative": len(GT) - n_tp,
        "precision": n_tp / len(det) if det else None,
        "recall": n_tp / len(GT),
        "location_error": [None if np.isnan(e) else float(e)
                           for e in res["location_error"]],
    }
    with open(os.path.join(OUT, "multiple_transition_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
