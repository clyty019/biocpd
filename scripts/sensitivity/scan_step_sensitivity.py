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

"""r sensitivity analysis (v3 config: BD+WD entropy, NO SG smoothing).
r = 0.010, 0.015, 0.020 (default), 0.025, 0.035, 0.050
5 datasets: simulated, periodontitis, dfu, gc, crc.
"""
import os, json, warnings, time, gc
import numpy as np
import pandas as pd

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

OUT_DIR = f'{RESULTS}/r_sensitivity'
os.makedirs(OUT_DIR, exist_ok=True)

R_VALUES = [0.010, 0.015, 0.020, 0.025, 0.035, 0.050]
DEFAULT_R = 0.020

PROMINENCE = 0.15
DISTANCE = 3
MIN_CELLS_RATIO = 0.025
SAFE_MARGIN_RATIO = 0.02

SIM_DELTA = 3.0
REAL_DELTA_RATIO = 0.10

import scanpy as sc
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from biocpd.analysis import sliding_window_scan, compute_combined_score, find_cliff_peaks


def load_simulated():
    X = np.load(f'{RESULTS}/simulated/X_hvg.npy')
    pt = np.load(f'{RESULTS}/simulated/pseudotime_sim.npy')
    return X, pt, SIM_DELTA


def load_real(h5ad_path, pseudo_csv):
    adata = sc.read_h5ad(h5ad_path)
    meta = pd.read_csv(pseudo_csv, index_col=0)
    common = adata.obs_names.intersection(meta.index)
    pt = meta.loc[common, 'Pseudotime'].values.astype(np.float64)
    adata = adata[common].copy()
    X_raw = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.array(adata.X)
    gene_vars = np.var(X_raw, axis=0)
    X = X_raw[:, np.argsort(gene_vars)[-2000:]]
    span = pt.max() - pt.min()
    delta = span * REAL_DELTA_RATIO
    return X, pt, delta


def compute_auroc(X, pseudotime, cliff_t, delta):
    t = np.asarray(pseudotime).flatten()
    pre_mask = (t >= cliff_t - delta) & (t <= cliff_t)
    post_mask = (t > cliff_t) & (t <= cliff_t + delta)
    n_pre, n_post = pre_mask.sum(), post_mask.sum()
    if n_pre < 10 or n_post < 10:
        return None
    X_real = np.vstack([X[pre_mask], X[post_mask]])
    y_real = np.hstack([np.zeros(n_pre), np.ones(n_post)])
    if len(np.unique(y_real)) < 2:
        return None
    clf = LogisticRegression(penalty='l2', C=1.0, max_iter=500, random_state=SEED, solver='lbfgs')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(clf, X_real, y_real, cv=cv, scoring='roc_auc')
    return float(scores.mean())


DATASETS = [
    ('simulated',     load_simulated, {}),
    ('periodontitis', load_real, {'h5ad_path': f'{BASE}/periodontitis/expression.h5ad',
                                   'pseudo_csv': f'{BASE}/periodontitis/pseudotime.csv'}),
    ('dfu',           load_real, {'h5ad_path': f'{BASE}/dfu/expression.h5ad',
                                   'pseudo_csv': f'{BASE}/dfu/pseudotime.csv'}),
    ('gc',            load_real, {'h5ad_path': f'{BASE}/gastric/expression.h5ad',
                                   'pseudo_csv': f'{BASE}/gastric/pseudotime.csv'}),
    ('crc',           load_real, {'h5ad_path': f'{BASE}/crc/expression.h5ad',
                                   'pseudo_csv': f'{BASE}/crc/pseudotime.csv'}),
]

all_rows = []

for ds_name, loader_fn, loader_kwargs in DATASETS:
    print(f"\n{'='*60}")
    print(f"Dataset: {ds_name}")
    print(f"{'='*60}")

    X, pt, delta = loader_fn(**loader_kwargs)
    print(f"  Cells: {len(pt)}, Genes: {X.shape[1]}, Delta: {delta:.3f}")
    print(f"  Pseudotime range: [{pt.min():.3f}, {pt.max():.3f}]")

    for r in R_VALUES:
        is_default = (r == DEFAULT_R)
        label = f"r={r:.3f}" + (" (default)" if is_default else "")
        print(f"\n  --- {label} ---")
        t0 = time.time()

        df_res = sliding_window_scan(
            X, pt,
            step_ratio=r,
            safe_margin_ratio=SAFE_MARGIN_RATIO,
            min_cells_ratio=MIN_CELLS_RATIO,
            random_state=SEED,
        )
        n_scan = len(df_res)
        print(f"    Scanning points: {n_scan}")

        if n_scan <= 5:
            print(f"    Too few scanning points, skipping")
            result = {
                'dataset': ds_name, 'r': round(r, 3), 'is_default': is_default,
                'n_cp': 0, 'rank1_pseudotime': None, 'mean_auroc': None,
                'cp_details': [], 'n_scan_points': n_scan, 'weights': None,
            }
        else:
            df_res, _, weights = compute_combined_score(df_res, smooth=False)
            peak_report = find_cliff_peaks(df_res, prominence=PROMINENCE, distance=DISTANCE)

            n_cp = len(peak_report) if peak_report is not None and not peak_report.empty else 0
            rank1_t = float(peak_report.iloc[0]['t']) if n_cp > 0 else None

            cp_aurocs = []
            cp_details = []
            if n_cp > 0:
                for i, (_, row) in enumerate(peak_report.iterrows()):
                    cp_t = float(row['t'])
                    auroc = compute_auroc(X, pt, cp_t, delta)
                    cp_details.append({
                        'rank': i + 1,
                        'pseudotime': cp_t,
                        'confidence': float(row['Confidence']),
                        'auroc': auroc,
                    })
                    if auroc is not None:
                        cp_aurocs.append(auroc)

            mean_auroc = float(np.mean(cp_aurocs)) if cp_aurocs else None
            elapsed = time.time() - t0

            if cp_aurocs:
                print(f"    CPs: {n_cp}, Rank-1 t={rank1_t:.4f}, Mean AUROC={mean_auroc:.4f}, Time={elapsed:.1f}s")
                print(f"    CP AUROCs: {[f'{a:.4f}' for a in cp_aurocs]}")
            else:
                status = "NO CPs" if n_cp == 0 else "NO VALID CPs (cells < 10 per window)"
                print(f"    {status}, Time={elapsed:.1f}s")

            result = {
                'dataset': ds_name, 'r': round(r, 3), 'is_default': is_default,
                'n_cp': n_cp, 'rank1_pseudotime': rank1_t, 'mean_auroc': mean_auroc,
                'cp_details': cp_details, 'n_scan_points': n_scan,
                'weights': [float(w) for w in weights] if weights is not None else None,
            }

        json_path = f'{OUT_DIR}/BioCPD_r{r:.3f}_{ds_name}.json'
        with open(json_path, 'w') as f:
            json.dump(result, f, indent=2)

        all_rows.append({k: result[k] for k in ['dataset', 'r', 'is_default', 'n_cp', 'rank1_pseudotime', 'mean_auroc', 'n_scan_points']})

    del X, pt
    gc.collect()

# Save summary
df_summary = pd.DataFrame(all_rows)
df_summary.to_csv(f'{OUT_DIR}/r_sensitivity_summary.csv', index=False)

print(f"\n{'='*60}")
print("R SENSITIVITY SUMMARY (v3 config: BD+WD, no SG)")
print(f"{'='*60}")

print(f"\n{'Dataset':<16s} {'r':>6s} {'Default':>8s} {'CPs':>5s} {'Rank-1 t':>12s} {'Mean AUROC':>12s} {'Scan pts':>8s}")
print("-" * 80)
for _, row in df_summary.iterrows():
    def_str = 'YES' if row['is_default'] else ''
    t1 = f"{row['rank1_pseudotime']:.4f}" if pd.notna(row['rank1_pseudotime']) else 'N/A'
    ma = f"{row['mean_auroc']:.4f}" if pd.notna(row['mean_auroc']) else 'N/A'
    print(f"{row['dataset']:<16s} {row['r']:.3f}  {def_str:>8s} {int(row['n_cp']):>5d} {t1:>12s} {ma:>12s} {int(row['n_scan_points']):>8d}")

print(f"\n--- Stability across r ---")
print(f"{'Dataset':<16s} {'AUROC range':>12s} {'AUROC std':>10s} {'Rank-1 t range':>14s} {'CP count range':>14s}")
print("-" * 76)
for ds_name, _, _ in DATASETS:
    sub = df_summary[df_summary['dataset'] == ds_name]
    aurocs = sub['mean_auroc'].dropna()
    rank1s = sub['rank1_pseudotime'].dropna()
    cps = sub['n_cp']
    a_range = f"{aurocs.min():.4f}-{aurocs.max():.4f}" if len(aurocs) >= 2 else 'N/A'
    a_std = f"{aurocs.std():.4f}" if len(aurocs) >= 2 else 'N/A'
    r1_range = f"{rank1s.min():.3f}-{rank1s.max():.3f}" if len(rank1s) >= 2 else 'N/A'
    cp_range = f"{int(cps.min())}-{int(cps.max())}" if len(cps) >= 2 else 'N/A'
    print(f"{ds_name:<16s} {a_range:>12s} {a_std:>10s} {r1_range:>14s} {cp_range:>14s}")

print(f"\nDone. Results saved to {OUT_DIR}")
