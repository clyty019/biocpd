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

"""Dimensional-settings sensitivity: run Bio-CPD scan on PCA features of
different dimensionality (20/50/100/200/500), then validate the detected
rank-1 cliff with AUROC computed on the FULL raw 2000-gene matrix (so AUROC is
comparable across dimensions)."""
import os, sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
# (package importable)
from biocpd.analysis import sliding_window_scan, compute_combined_score, find_cliff_peaks
from biocpd.auroc import compute_auroc

PLOT_DATA = f'{RESULTS}/plot_data'
OUT = f'{RESULTS}/sensitivity'
DIMS = [20, 50, 100, 200, 500]
DELTA_RATIO = {'simulated': 0.10, 'periodontitis': 0.10, 'dfu': 0.10, 'crc': 0.10, 'gc': 0.10}

rows = []
for d in ['simulated', 'periodontitis', 'dfu', 'crc', 'gc']:
    X = np.load(f'{PLOT_DATA}/{d}/X_hvg.npy').astype(np.float32)
    pt = np.load(f'{PLOT_DATA}/{d}/pseudotime.npy').astype(np.float64)
    span = pt.max() - pt.min()
    delta = span * DELTA_RATIO[d]
    print(f'[{d}] cells={X.shape[0]} genes={X.shape[1]} span={span:.2f}', flush=True)
    for dim in DIMS:
        pca = PCA(n_components=dim, random_state=42)
        feat = pca.fit_transform(X).astype(np.float32)
        df_res = sliding_window_scan(feat, pt, step_ratio=0.02, safe_margin_ratio=0.02,
                                     min_cells_ratio=0.025, random_state=42)
        df_res, _, _ = compute_combined_score(df_res)
        peaks = find_cliff_peaks(df_res, prominence=0.15, distance=3)
        if len(peaks) == 0:
            rows.append(dict(dataset=d, dim=dim, rank1_t=np.nan, auroc=np.nan, n_peaks=0))
            print(f'  dim={dim}: no peaks', flush=True)
            continue
        t1 = float(peaks['t'].iloc[0])
        aurocs = []
        for t in peaks['t'].values:
            a = compute_auroc(X.astype(np.float64), pt, float(t), delta, n_null=0, random_seed=42)
            if a is not None:
                aurocs.append(a['auroc'])
        mean_auroc = float(np.mean(aurocs)) if aurocs else np.nan
        rows.append(dict(dataset=d, dim=dim, rank1_t=t1, auroc=mean_auroc, n_peaks=len(peaks)))
        print(f'  dim={dim:3d}: rank1_t={t1:.4f} mean_auroc={mean_auroc:.4f} n_peaks={len(peaks)}', flush=True)

res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/dimension_sensitivity_details.csv', index=False)
piv = res.pivot_table(index='dataset', columns='dim', values='auroc')
piv = piv[[c for c in DIMS]]
piv.to_csv(f'{OUT}/dimension_sensitivity_heatmap.csv')
print('\n=== AUROC heatmap (rows=dataset, cols=PCA dim) ===')
print(piv.to_string())
print('\n=== rank-1 t ===')
print(res.pivot_table(index='dataset', columns='dim', values='rank1_t')[[c for c in DIMS]].to_string())
