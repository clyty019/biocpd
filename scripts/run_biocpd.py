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
from config import BASE, RESULTS  # noqa: E402

"""Run the Bio-CPD pipeline on a single dataset.

This is the generic entry point used for the four real datasets (periodontitis,
DFU, CRC, GC) and the simulated dataset.  It reproduces the main analysis:
top-2000 HVG expression + pseudotime -> sliding-window BD/WD scan -> entropy
weighted CPI -> peak detection -> AUROC validation -> cliff-cell export.

Inputs
------
--h5ad PATH        AnnData (.h5ad) with cells x genes in .X (or --layer).
                   Alternatively --csv PATH with cells x genes and --meta PATH
                   containing the pseudotime column.
--time-col NAME    obs column / metadata column with pseudotime (default Pseudotime)
--layer NAME       optional AnnData layer to use instead of .X
--n-hvg N          keep the top-N most variable genes (default 2000; 0 = all)
--feature-type     raw (default) or pca
--out DIR          output directory

Outputs (in --out)
-------------------
BioCPD_results.json        peaks, CPI, AUROC, grade
cliff_point_*_barcodes.csv extracted cells around every peak
cpi_curve.pdf              CPI curve with peaks
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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

import biocpd  # noqa: E402


def top_hvg(X, n):
    if not n or n >= X.shape[1]:
        return np.arange(X.shape[1])
    return np.argsort(np.var(X, axis=0))[-n:]


def load_data(args):
    if args.h5ad:
        import anndata as ad
        adata = ad.read_h5ad(args.h5ad)
        if args.layer:
            X = adata.layers[args.layer]
            X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
            adata.X = X
        if args.n_hvg:
            X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
            idx = top_hvg(np.asarray(X, dtype=np.float32), args.n_hvg)
            adata = adata[:, idx].copy()
        return adata

    expr = pd.read_csv(args.csv, index_col=0)
    meta = pd.read_csv(args.meta, index_col=0)
    if not expr.index.equals(meta.index):
        meta = meta.loc[expr.index]
    X = expr.values.astype(np.float32)
    idx = top_hvg(X, args.n_hvg)
    import anndata as ad
    adata = ad.AnnData(X=X[:, idx], obs=meta.copy())
    return adata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad")
    ap.add_argument("--csv")
    ap.add_argument("--meta")
    ap.add_argument("--time-col", default="Pseudotime")
    ap.add_argument("--layer")
    ap.add_argument("--n-hvg", type=int, default=2000)
    ap.add_argument("--feature-type", default="raw", choices=["raw", "pca"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prominence", type=float, default=0.15)
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--step-ratio", type=float, default=0.02)
    ap.add_argument("--safe-margin", type=float, default=0.02)
    ap.add_argument("--min-cells-ratio", type=float, default=0.025)
    ap.add_argument("--auroc-delta", type=float, default=0.10)
    ap.add_argument("--auroc-null", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not (args.h5ad or (args.csv and args.meta)):
        ap.error("provide --h5ad or both --csv and --meta")

    os.makedirs(args.out, exist_ok=True)
    adata = load_data(args)

    # Save the exact feature matrix and pseudotime used (needed by the
    # permutation and downstream scripts, which expect plot_data/<ds>/<name>.npy).
    X_used = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    np.save(os.path.join(args.out, "X_hvg.npy"), np.asarray(X_used, dtype=np.float32))
    np.save(os.path.join(args.out, "pseudotime.npy"),
            np.asarray(adata.obs[args.time_col].values, dtype=np.float64))

    peaks = biocpd.bio_cpd_pipeline(
        adata,
        time_col=args.time_col,
        step_ratio=args.step_ratio,
        safe_margin_ratio=args.safe_margin,
        min_cells_ratio=args.min_cells_ratio,
        prominence=args.prominence,
        distance=args.distance,
        feature_type=args.feature_type,
        auroc_n_null=args.auroc_null,
        auroc_delta_ratio=args.auroc_delta,
        save_dir=args.out,
        random_seed=args.seed,
        do_plot=True,
        save_plot=os.path.join(args.out, "cpi_curve.pdf"),
    )

    if peaks is None:
        print("No cliff points detected.")
        return 0

    peaks.to_csv(os.path.join(args.out, "BioCPD_peaks.csv"), index=False)
    auroc_rows = []
    for _, row in peaks.iterrows():
        auroc_rows.append({
            "rank": int(row["Rank"]),
            "pseudotime": float(row["t"]),
            "cpi": float(row["CPI"]),
            "auroc": None if pd.isna(row.get("auroc")) else float(row["auroc"]),
            "p_value": None if pd.isna(row.get("p_value")) else float(row["p_value"]),
            "grade": None if pd.isna(row.get("grade")) else str(row["grade"]),
        })
    overall = float(peaks["auroc"].mean()) if "auroc" in peaks else None
    summary = {
        "method_id": "BioCPD",
        "n_cliff_points": int(len(peaks)),
        "rank1_pseudotime": float(peaks["t"].iloc[0]),
        "rank1_cpi": float(peaks["CPI"].iloc[0]),
        "overall_auroc": overall,
        "auroc_results": auroc_rows,
    }
    with open(os.path.join(args.out, "BioCPD_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
