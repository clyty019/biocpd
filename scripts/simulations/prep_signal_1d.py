#!/usr/bin/env python3
"""Build the derived inputs used by the change-point baseline scripts.

Reads the simulated cells x genes matrix and its Step metadata and writes, under
``$BIOCPD_RESULTS/simulated``:

    X_hvg.npy            cells x 2000 HVG
    pseudotime_sim.npy   Step vector
    pseudotime_sim.csv    same, one value per line (R `scan`)
    bin_centers.csv       centres of 100 equal-width Step bins
    signal_1d.csv         mean HVG expression per bin (1D signal for BCP/WBS/...)
    X_pca_top50.csv       top-50 PCA scores per cell

Usage:
    python scripts/simulations/prep_signal_1d.py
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

EXPR = os.path.join(BASE, "simulated", "expression.csv")
META = os.path.join(BASE, "simulated", "metadata.csv")
OUT = os.path.join(RESULTS, "simulated")
N_HVG = 2000
N_BINS = 100


def main():
    os.makedirs(OUT, exist_ok=True)
    expr = pd.read_csv(EXPR, index_col=0)
    meta = pd.read_csv(META, index_col=0)
    X = expr.values.astype(np.float32)
    pt = meta["Step"].values.astype(np.float64)

    # top-N HVG by variance
    idx = np.argsort(np.var(X, axis=0))[-N_HVG:]
    X_hvg = X[:, idx]

    np.save(os.path.join(OUT, "X_hvg.npy"), X_hvg)
    np.save(os.path.join(OUT, "pseudotime_sim.npy"), pt)
    pd.Series(pt).to_csv(os.path.join(OUT, "pseudotime_sim.csv"),
                         index=False, header=False)

    # 100 equal-width bins
    edges = np.linspace(pt.min(), pt.max(), N_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    bin_idx = np.clip(np.digitize(pt, edges) - 1, 0, N_BINS - 1)
    signal = np.array([X_hvg[bin_idx == b].mean() for b in range(N_BINS)])
    pd.Series(centers).to_csv(os.path.join(OUT, "bin_centers.csv"),
                              index=False, header=False)
    pd.Series(signal).to_csv(os.path.join(OUT, "signal_1d.csv"),
                             index=False, header=False)

    # top-50 PCA scores for the ECP (multivariate) baseline
    from sklearn.decomposition import PCA
    pca = PCA(n_components=50, random_state=42)
    scores = pca.fit_transform(X_hvg)
    pd.DataFrame(scores).to_csv(os.path.join(OUT, "X_pca_top50.csv"),
                                index=False, header=False)

    # AUROC neighbourhood used by the simulated-data benchmark (3 Step units)
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump({"delta_sim": 3.0, "ground_truth": [40, 45]}, fh, indent=2)

    print(f"wrote derived inputs to {OUT}")
    print(f"  X_hvg {X_hvg.shape}, signal {signal.shape}, PCA {scores.shape}")


if __name__ == "__main__":
    main()
