#!/usr/bin/env python3
"""Convert change-point baseline outputs to AUROC JSON (simulated dataset).

`run_cp_methods.R` writes `<method>_cp.csv` files (one row per detected change
point).  This script scores each change point with the same logistic-regression
AUROC used for Bio-CPD and writes `<method>.json`, so all methods are directly
comparable.

Usage:
    Rscript scripts/benchmarks/run_cp_methods.R
    python  scripts/benchmarks/assemble_cp_results.py

Inputs (under $BIOCPD_RESULTS/simulated): X_hvg.npy, pseudotime_sim.npy,
meta.json, <method>_cp.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy.stats import chi2

# --- make repo root importable (biocpd package + config) ---
_p = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_p, "config.py")):
    _q = os.path.dirname(_p)
    if _q == _p:
        break
    _p = _q
sys.path.insert(0, _p)
from config import RESULTS  # noqa: E402

SEED = 42
N_NULL = 200
OUT_DIR = os.path.join(RESULTS, "simulated")

X_hvg = np.load(os.path.join(OUT_DIR, "X_hvg.npy"))
pseudotime_sim = np.load(os.path.join(OUT_DIR, "pseudotime_sim.npy"))
with open(os.path.join(OUT_DIR, "meta.json")) as fh:
    delta_sim = float(json.load(fh)["delta_sim"])


def compute_auroc(expr_matrix, pseudotime, cliff_t, delta, n_null=N_NULL):
    pre = (pseudotime >= cliff_t - delta) & (pseudotime <= cliff_t)
    post = (pseudotime > cliff_t) & (pseudotime <= cliff_t + delta)
    n_pre, n_post = int(pre.sum()), int(post.sum())
    if n_pre < 10 or n_post < 10:
        return None
    X_real = np.vstack([expr_matrix[pre], expr_matrix[post]])
    y_real = np.hstack([np.zeros(n_pre), np.ones(n_post)])
    clf = LogisticRegression(penalty="l2", C=1.0, max_iter=500,
                             random_state=SEED, solver="lbfgs")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    auroc = float(cross_val_score(clf, X_real, y_real, cv=cv,
                                  scoring="roc_auc").mean())

    rng = np.random.RandomState(SEED)
    null_aurocs = []
    vmin, vmax = pseudotime.min() + delta, pseudotime.max() - delta
    for _ in range(n_null):
        rt = rng.uniform(vmin, vmax)
        if abs(rt - cliff_t) < 4 * delta:
            continue
        m_pre = (pseudotime >= rt - delta) & (pseudotime <= rt)
        m_post = (pseudotime > rt) & (pseudotime <= rt + delta)
        if m_pre.sum() < 10 or m_post.sum() < 10:
            continue
        Xn = np.vstack([expr_matrix[m_pre], expr_matrix[m_post]])
        yn = np.hstack([np.zeros(m_pre.sum()), np.ones(m_post.sum())])
        n_tot = len(yn)
        n_train = int(n_tot * 0.8)
        if n_tot - n_train < 2:
            continue
        idx = np.arange(n_tot)
        rng.shuffle(idx)
        tr, te = idx[:n_train], idx[n_train:]
        cn = LogisticRegression(penalty="l2", C=1.0, max_iter=500,
                                random_state=SEED, solver="lbfgs")
        cn.fit(Xn[tr], yn[tr])
        from sklearn.metrics import roc_auc_score
        null_aurocs.append(float(roc_auc_score(
            yn[te], cn.predict_proba(Xn[te])[:, 1])))

    null_aurocs = np.array(null_aurocs)
    p_value = float((null_aurocs >= auroc).mean()) if len(null_aurocs) else 1.0
    grade = "noise"
    if auroc >= 0.8:
        grade = "strong"
    elif auroc >= 0.7:
        grade = "moderate"
    elif auroc >= 0.6:
        grade = "weak"
    return {
        "pseudotime": float(cliff_t), "n_pre": n_pre, "n_post": n_post,
        "auroc": auroc,
        "null_mean": float(null_aurocs.mean()) if len(null_aurocs) else 0.5,
        "null_sd": float(null_aurocs.std()) if len(null_aurocs) else 0.0,
        "p_value": p_value, "grade": grade,
    }


def fisher_combined_p(p_values):
    p_values = [p for p in p_values if p > 0]
    if not p_values:
        return 1.0
    stat = -2 * np.sum(np.log(p_values))
    return float(1 - chi2.cdf(stat, 2 * len(p_values)))


def main():
    for method_name in ["BCP", "ECP", "KCpRS", "Rbeast", "WBS"]:
        csv_path = os.path.join(OUT_DIR, f"{method_name}_cp.csv")
        if not os.path.exists(csv_path):
            print(f"  {method_name}: no {method_name}_cp.csv, skipping")
            continue
        df_cp = pd.read_csv(csv_path)
        if len(df_cp) and "confidence" in df_cp.columns:
            df_cp = df_cp.sort_values("confidence", ascending=False)
        peaks = df_cp["t"].values if len(df_cp) and "t" in df_cp.columns else []

        auroc_results = []
        for i, cp_t in enumerate(peaks):
            r = compute_auroc(X_hvg, pseudotime_sim, float(cp_t), delta_sim)
            if r is not None:
                r["rank"] = i + 1
                auroc_results.append(r)

        gt_min, gt_max = 40, 45
        if auroc_results:
            top1_t = auroc_results[0]["pseudotime"]
            top1_in_gt = gt_min <= top1_t <= gt_max
            fp_count = len([r for r in auroc_results
                            if not (gt_min <= r["pseudotime"] <= gt_max)])
            precision = 1.0 / (1 + fp_count) if top1_in_gt else 0.0
            position_error = abs(top1_t - (gt_min + gt_max) / 2)
        else:
            precision, position_error = 0.0, float("inf")

        overall = (float(np.mean([r["auroc"] for r in auroc_results]))
                   if auroc_results else 0.5)
        result = {
            "method_id": method_name, "dataset": "simulated",
            "n_cliff_points": len(auroc_results),
            "auroc_results": auroc_results,
            "overall_auroc": overall,
            "fisher_combined_p": fisher_combined_p(
                [r["p_value"] for r in auroc_results]),
            "ground_truth": {"precision": float(precision),
                             "position_error": float(position_error)},
        }
        with open(os.path.join(OUT_DIR, f"{method_name}.json"), "w") as fh:
            json.dump(result, fh, indent=2, default=str)
        print(f"  {method_name}: {len(auroc_results)} CPs, "
              f"Overall AUROC = {overall:.4f}")


if __name__ == "__main__":
    main()
