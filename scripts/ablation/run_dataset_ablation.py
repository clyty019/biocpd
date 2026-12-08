#!/usr/bin/env python3
"""Feature / metric ablation for one dataset (Tables 1-2, Figure 1).

For a dataset with expression and pseudotime, this runs the two-dimensional
ablation used in the manuscript:

  feature: raw top-2000 HVG, PCA top-50
  metric : BD+WD entropy (default), BD+WD equal, BD only, WD only

Detection uses the standard sliding-window scan and ``find_cliff_peaks``
(prominence=0.15, distance=3); each detected cliff point is scored by AUROC on
the full HVG matrix (delta = 10% of the pseudotime span, 200 null positions).

Inputs
------
--dataset NAME      label used for the output folder
--h5ad PATH         AnnData with cells x genes in .X
  or --csv/--meta   cells x genes CSV + metadata CSV
--time-col NAME     pseudotime column (default Pseudotime)
--x-hvg PATH        optional precomputed HVG matrix (default:
                    $BIOCPD_RESULTS/plot_data/<dataset>/X_hvg.npy if present)
--out DIR           output directory (default $BIOCPD_RESULTS/<dataset>/ablation)

Outputs
-------
ablation_summary.csv                 one row per feature x metric
<feature>__<metric>.json             peaks, per-peak AUROC, mean AUROC
"""
import argparse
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
from biocpd.metrics import get_entropy_weights  # noqa: E402
from biocpd.auroc import compute_auroc  # noqa: E402

FEATURES = ["raw", "pca50"]
METRICS = ["entropy", "equal", "bd", "wd"]
N_HVG = 2000
PROMINENCE = 0.15
DISTANCE = 3
DELTA_RATIO = 0.10
N_NULL = 200


def load_data(args):
    x_path = args.x_hvg or os.path.join(RESULTS, "plot_data", args.dataset, "X_hvg.npy")
    pt_path = os.path.join(RESULTS, "plot_data", args.dataset, "pseudotime.npy")
    if args.h5ad:
        import anndata as ad
        adata = ad.read_h5ad(args.h5ad)
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        pt = adata.obs[args.time_col].values.astype(float)
    else:
        expr = pd.read_csv(args.csv, index_col=0)
        meta = pd.read_csv(args.meta, index_col=0).loc[expr.index]
        X = expr.values.astype(np.float32)
        pt = meta[args.time_col].values.astype(float)

    if os.path.exists(x_path):
        X = np.load(x_path).astype(np.float32)
        print(f"  using precomputed HVG matrix: {x_path}")
    else:
        if X.shape[1] > N_HVG:
            X = X[:, np.argsort(np.var(X, axis=0))[-N_HVG:]]
        print(f"  computed top-{N_HVG} HVG from input")
    if os.path.exists(pt_path):
        pt = np.load(pt_path).astype(float)
        print(f"  using precomputed pseudotime: {pt_path}")
    return np.asarray(X, dtype=np.float32), np.asarray(pt, dtype=float)


def combined(df, metric):
    norm, weights = get_entropy_weights(df[["bhatt", "wass"]].values)
    if metric == "entropy":
        score = norm @ weights
    elif metric == "equal":
        score = norm.mean(axis=1)
    elif metric == "bd":
        score = norm[:, 0]
    elif metric == "wd":
        score = norm[:, 1]
    else:
        raise ValueError(metric)
    out = df.copy()
    out["combined_score"] = score
    return out


def run_condition(X_hvg, X_features, pt, feature, metric, delta, seed):
    df = biocpd.sliding_window_scan(
        X_features, pt, step_ratio=0.02, safe_margin_ratio=0.02,
        min_cells_ratio=0.025, random_state=seed)
    df = combined(df, metric)
    peaks = biocpd.find_cliff_peaks(df, prominence=PROMINENCE, distance=DISTANCE)
    if peaks is None or len(peaks) == 0:
        return {"feature": feature, "metric": metric, "n_cliff_points": 0,
                "rank1_t": None, "rank1_auroc": None, "mean_auroc": None,
                "auroc_results": []}
    rows = []
    for _, r in peaks.iterrows():
        res = compute_auroc(X_hvg.astype(np.float64), pt, float(r["t"]),
                            delta, n_null=N_NULL, random_seed=seed)
        rows.append({"t": float(r["t"]), "cpi": float(r["CPI"]),
                     "auroc": None if res is None else float(res["auroc"]),
                     "p_value": None if res is None else float(res["p_value"]),
                     "grade": None if res is None else res["grade"]})
    vals = [r["auroc"] for r in rows if r["auroc"] is not None]
    return {"feature": feature, "metric": metric, "n_cliff_points": len(rows),
            "rank1_t": rows[0]["t"], "rank1_auroc": rows[0]["auroc"],
            "mean_auroc": float(np.mean(vals)) if vals else None,
            "auroc_results": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--h5ad")
    ap.add_argument("--csv")
    ap.add_argument("--meta")
    ap.add_argument("--time-col", default="Pseudotime")
    ap.add_argument("--x-hvg")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.h5ad and not (args.csv and args.meta):
        ap.error("provide --h5ad or both --csv and --meta")
    out = args.out or os.path.join(RESULTS, args.dataset, "ablation")
    os.makedirs(out, exist_ok=True)

    X_hvg, pt = load_data(args)
    delta = (pt.max() - pt.min()) * DELTA_RATIO
    print(f"[{args.dataset}] X={X_hvg.shape}, span={pt.max()-pt.min():.3f}, "
          f"delta={delta:.3f}")

    feature_mats = {"raw": X_hvg}
    from sklearn.decomposition import PCA
    feature_mats["pca50"] = PCA(n_components=50, random_state=args.seed).fit_transform(X_hvg)

    rows = []
    for feature in FEATURES:
        for metric in METRICS:
            res = run_condition(X_hvg, feature_mats[feature], pt, feature,
                                metric, delta, args.seed)
            rows.append(res)
            with open(os.path.join(out, f"{feature}__{metric}.json"), "w") as fh:
                json.dump(res, fh, indent=2)
            print(f"  {feature:5s} {metric:7s}: "
                  f"n={res['n_cliff_points']:2d} "
                  f"rank1={res['rank1_auroc']} mean={res['mean_auroc']}")

    summary = pd.DataFrame([{k: r[k] for k in
                             ("feature", "metric", "n_cliff_points", "rank1_t",
                              "rank1_auroc", "mean_auroc")} for r in rows])
    summary.to_csv(os.path.join(out, "ablation_summary.csv"), index=False)
    print(f"saved {out}/ablation_summary.csv")


if __name__ == "__main__":
    main()
