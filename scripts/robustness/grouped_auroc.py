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

"""Grouped (donor/sample-level) AUROC CV for the 4 real datasets.

For each Table-4 peak (detected with the main-pipeline parameters) we report:
  - stratified AUROC (logistic regression, 5-fold, pipeline default)
  - grouped AUROC   (GroupKFold, folds grouped by donor/sample so cells of one
                     donor never appear in both train and test)
  - per-donor AUC   (leave-this-donor-out: fit on all other donors, evaluate on
                     the held-out donor), min/median/max over donors

Grouping unit per dataset:
  periodontitis: orig.ident (21), dfu: orig.ident (14),
  crc: orig.ident (= patients, 5), gc: orig.ident (14).
"""
import os
import sys

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})

import numpy as np
import pandas as pd

# (package importable)
from biocpd.analysis import sliding_window_scan, compute_combined_score, find_cliff_peaks
from biocpd.auroc import compute_auroc, compute_auroc_grouped

OUT = f'{RESULTS}/robustness'
PLOT = f'{RESULTS}/plot_data'
SEED = 42
DELTA_RATIO = 0.10

DATASETS = {
    'periodontitis': f'{BASE}/periodontitis/pseudotime.csv',
    'dfu': f'{BASE}/dfu/pseudotime.csv',
    'crc': f'{BASE}/crc/pseudotime.csv',
    'gc': f'{BASE}/gastric/pseudotime.csv',
}


def load(ds):
    X = np.load(f'{PLOT}/{ds}/X_hvg.npy').astype(np.float32)
    pt = np.load(f'{PLOT}/{ds}/pseudotime.npy').astype(np.float64)
    meta = pd.read_csv(DATASETS[ds], index_col=0)
    donor = meta['orig.ident'].astype(str).values
    return X, pt, donor


rows = []
for ds in DATASETS:
    X, pt, donor = load(ds)
    span = pt.max() - pt.min()
    delta = DELTA_RATIO * span

    df_res = sliding_window_scan(X, pt, step_ratio=0.02, safe_margin_ratio=0.02,
                                 min_cells_ratio=0.025, random_state=SEED)
    df_res, _, _ = compute_combined_score(df_res)
    peaks = find_cliff_peaks(df_res, prominence=0.15, distance=3)

    for _, r in peaks.iterrows():
        strat = compute_auroc(X, pt, float(r['t']), delta, n_null=0, random_seed=SEED)
        grp = compute_auroc_grouped(X, pt, float(r['t']), delta, donor,
                                    n_splits=5, random_seed=SEED)
        # true distinct-sample count inside the +/-delta window (GroupKFold
        # groups), distinct from n_donors_ok (samples that pass the >=10 cells
        # on each side test and are usable for leave-this-sample-out AUC)
        tc = float(r['t'])
        pre_w = (pt >= tc - delta) & (pt <= tc)
        post_w = (pt > tc) & (pt <= tc + delta)
        n_groups_window = len(np.unique(donor[pre_w | post_w]))
        pa = grp['per_donor_auc']
        rows.append(dict(
            Dataset=ds, Rank=int(r['Rank']), t=round(tc, 3),
            n_pre=grp['n_pre'], n_post=grp['n_post'],
            Stratified_AUROC=round(strat['auroc'], 3) if strat else None,
            Grouped_AUROC=round(grp['grouped_auroc'], 3)
                          if not np.isnan(grp['grouped_auroc']) else None,
            n_valid_folds=grp['n_valid_folds'],
            n_groups_in_window=n_groups_window,
            n_donors_ok=grp['n_donors_ok'],
            per_donor_AUC_min=round(float(np.min(pa)), 3) if pa else None,
            per_donor_AUC_median=round(float(np.median(pa)), 3) if pa else None,
            per_donor_AUC_max=round(float(np.max(pa)), 3) if pa else None,
        ))
    print(f'[{ds}] {len(peaks)} peaks, delta={delta:.3f}', flush=True)

res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/grouped_auroc_comparison.csv', index=False)
print('\n=== grouped AUROC comparison ===')
print(res.to_string(index=False))
print(f'\nsaved {OUT}/grouped_auroc_comparison.csv')
