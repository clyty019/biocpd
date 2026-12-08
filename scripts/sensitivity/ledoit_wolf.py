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

"""Bio-CPD with Ledoit-Wolf shrinkage covariance (replacing cov + eps*I) in BD.
Same default params otherwise. 5 datasets. Outputs rank-1 cliff + AUROC for
comparison with the eps=1e-4 ridge baseline."""
import os, sys
import numpy as np
import pandas as pd
import anndata as ad
from sklearn.covariance import LedoitWolf

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1'})
# (package importable)
import biocpd
import biocpd.analysis as analysis
from biocpd.metrics import calc_bhattacharyya_distance as orig_bd
from biocpd.auroc import compute_auroc

RES = f'{RESULTS}'
OUT = f'{RESULTS}/sensitivity'


def calc_bd_lw(X_a, X_b):
    """Bhattacharyya distance with Ledoit-Wolf shrinkage covariance."""
    dim = X_a.shape[1]
    mu1 = np.mean(X_a, axis=0)
    mu2 = np.mean(X_b, axis=0)
    lw = LedoitWolf(store_precision=False)
    cov1 = lw.fit(X_a).covariance_
    cov2 = lw.fit(X_b).covariance_
    sig_pool = (cov1 + cov2) / 2.0
    _, logdet1 = np.linalg.slogdet(cov1)
    _, logdet2 = np.linalg.slogdet(cov2)
    _, logdet_pool = np.linalg.slogdet(sig_pool)
    diff = mu1 - mu2
    try:
        inv_sig_pool = np.linalg.inv(sig_pool)
        term1 = 0.125 * float(np.dot(diff.T, np.dot(inv_sig_pool, diff)))
        term2 = 0.5 * logdet_pool - 0.25 * logdet1 - 0.25 * logdet2
        bd = term1 + term2
        return bd if bd > 0 else 0.0
    except Exception:
        return np.nan


def load_sim():
    expr = pd.read_csv(f'{BASE}/simulated/expression.csv', index_col=0)
    meta = pd.read_csv(f'{BASE}/simulated/metadata.csv', index_col=0)
    X = expr.values.astype(np.float32)
    top = np.argsort(np.var(X, axis=0))[-2000:]
    return X[:, top], meta['Step'].values.astype(np.float64), 0.10


def load_real(h5ad, pnpy):
    a = ad.read_h5ad(h5ad)
    X = a.X.toarray() if hasattr(a.X, 'toarray') else np.asarray(a.X)
    pt = np.load(pnpy).astype(np.float64)
    return X.astype(np.float32), pt, 0.10


DATASETS = {
    'simulated': load_sim,
    'periodontitis': lambda: load_real(f'{BASE}/periodontitis/expression.h5ad',
                                       f'{RES}/plot_data/periodontitis/pseudotime.npy'),
    'dfu': lambda: load_real(f'{BASE}/dfu/expression.h5ad',
                             f'{RES}/plot_data/dfu/pseudotime.npy'),
    'crc': lambda: load_real(f'{BASE}/crc/expression.h5ad',
                             f'{RES}/plot_data/crc/pseudotime.npy'),
    'gc': lambda: load_real(f'{BASE}/gastric/expression.h5ad',
                            f'{RES}/plot_data/gc/pseudotime.npy'),
}

rows = []
for dname, loader in DATASETS.items():
    X, pt, delta_ratio = loader()
    span = pt.max() - pt.min()
    delta = span * delta_ratio
    print(f'[{dname}] cells={X.shape[0]} span={span:.2f} delta={delta:.3f}', flush=True)
    analysis.calc_bhattacharyya_distance = calc_bd_lw
    df = analysis.sliding_window_scan(X, pt, step_ratio=0.02, safe_margin_ratio=0.02,
                                      min_cells_ratio=0.025, random_state=42)
    df, _, _ = analysis.compute_combined_score(df)
    peaks = analysis.find_cliff_peaks(df, prominence=0.15, distance=3)
    analysis.calc_bhattacharyya_distance = orig_bd
    if len(peaks) == 0:
        rows.append(dict(dataset=dname, rank1_t=np.nan, auroc=np.nan,
                         confidence=np.nan, n_peaks=0))
        print(f'  -> no peaks', flush=True)
        continue
    t1 = float(peaks['t'].iloc[0])
    conf = float(peaks['Confidence'].iloc[0])
    aurocs = []
    for t in peaks['t'].values:
        a = compute_auroc(X.astype(np.float64), pt, float(t), delta, n_null=0, random_seed=42)
        if a is not None:
            aurocs.append(a['auroc'])
    mean_auroc = float(np.mean(aurocs)) if aurocs else np.nan
    rows.append(dict(dataset=dname, rank1_t=t1, auroc=mean_auroc,
                     confidence=conf, n_peaks=len(peaks)))
    print(f'  -> rank1_t={t1:.4f} mean_auroc={mean_auroc:.4f} n_peaks={len(peaks)}', flush=True)

res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/bd_ledoitwolf_results.csv', index=False)
print('\n=== Ledoit-Wolf results ===')
print(res.to_string(index=False))
print(f'\nsaved {OUT}/bd_ledoitwolf_results.csv')
