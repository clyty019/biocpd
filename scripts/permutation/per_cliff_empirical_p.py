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

"""Compute per-CP p_emp: single-position null + compare each CP."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import json, sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
import scanpy as sc, warnings
warnings.filterwarnings('ignore')

SEED = 42; np.random.seed(SEED); N = 1000
BASE = f'{RESULTS}'

CFG = {
    'gc': dict(h5ad=f'{INPUT_ROOT}/gastric/expression.h5ad',
               pseudo=f'{INPUT_ROOT}/gastric/pseudotime.csv'),
    'crc': dict(h5ad=f'{INPUT_ROOT}/crc/expression.h5ad',
                pseudo=f'{INPUT_ROOT}/crc/pseudotime.csv'),
    'periodontitis': dict(h5ad=f'{INPUT_ROOT}/periodontitis/expression.h5ad',
                          pseudo=f'{INPUT_ROOT}/periodontitis/pseudotime.csv'),
    'dfu': dict(h5ad=f'{INPUT_ROOT}/dfu/expression.h5ad',
                pseudo=f'{INPUT_ROOT}/dfu/pseudotime.csv'),
}

def compute_auroc(X, t_vec, cp_t, delta):
    pre = (t_vec >= cp_t - delta) & (t_vec <= cp_t)
    post = (t_vec > cp_t) & (t_vec <= cp_t + delta)
    if pre.sum() < 10 or post.sum() < 10:
        return None
    X2 = np.vstack([X[pre], X[post]])
    y2 = np.hstack([np.zeros(pre.sum()), np.ones(post.sum())])
    if len(np.unique(y2)) < 2:
        return None
    clf = LogisticRegression(penalty='l2', C=1.0, max_iter=500, solver='lbfgs', random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return float(cross_val_score(clf, X2, y2, cv=cv, scoring='roc_auc', n_jobs=1).mean())

for ds, cfg in CFG.items():
    print(f'\n=== {ds} ===', flush=True)
    out_dir = f'{BASE}/{ds}'

    # Load
    adata = sc.read_h5ad(cfg['h5ad'])
    meta = pd.read_csv(cfg['pseudo'], index_col=0)
    pseudotime = meta['Pseudotime'].loc[adata.obs_names].values.astype(np.float64)
    X_raw = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.array(adata.X)
    top_idx = np.argsort(np.var(X_raw, axis=0))[-2000:]
    X = X_raw[:, top_idx]
    delta = (pseudotime.max() - pseudotime.min()) * 0.10
    print(f'  X={X.shape} delta={delta:.3f}', flush=True)

    # Single-position null
    vmin = pseudotime.min() + delta
    vmax = pseudotime.max() - delta
    null_aurocs = []
    for i in range(N):
        rt = np.random.uniform(vmin, vmax)
        r = compute_auroc(X, pseudotime, rt, delta)
        if r is not None:
            null_aurocs.append(r)
        if (i+1) % 100 == 0:
            print(f'  null: {i+1}/{N} ({len(null_aurocs)} valid)', flush=True)
    null = np.array(null_aurocs)
    print(f'  null mean={null.mean():.4f} std={null.std():.4f}', flush=True)

    # Read BioCPD
    with open(f'{out_dir}/BioCPD_v3.json') as f:
        biocpd = json.load(f)
    cps = biocpd['auroc_results']

    # Per-CP p_emp
    per_cp = []
    for cp in cps:
        auroc = float(cp['auroc'])
        n_ge = int((null >= auroc).sum())
        p = (1 + n_ge) / (1 + len(null))
        per_cp.append(dict(rank=int(cp.get('rank', 0)), pseudotime=float(cp['pseudotime']),
                          auroc=auroc, p_emp=p, n_ge=n_ge, n_trials=len(null)))
        sig = '**' if p < 0.01 else ('*' if p < 0.05 else '')
        print(f'  CP{cp.get("rank","?")} t={cp["pseudotime"]:.4f} AUROC={auroc:.4f} p_emp={p:.4f} {sig}', flush=True)

    # Update JSON
    with open(f'{out_dir}/Random_Baseline.json') as f:
        rb = json.load(f)
    rb['per_cliff_point'] = per_cp
    with open(f'{out_dir}/Random_Baseline.json', 'w') as f:
        json.dump(rb, f, indent=2)
    print(f'  Updated {out_dir}/Random_Baseline.json', flush=True)

print('\nDone.')
