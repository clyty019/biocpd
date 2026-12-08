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

"""BD epsilon (ridge) sensitivity: 5 datasets x 5 eps.
Varies only the eps in calc_bhattacharyya_distance (cov + eps*I); everything
else uses manuscript defaults. Reports rank-1 cliff position + its AUROC.
"""
import os, sys, functools
import numpy as np
import pandas as pd
import anndata as ad

# NOTE: allow multi-threaded BLAS here (slogdet/inv are deterministic; only the
# AUROC permutation randomness was the reason the main pipeline pinned threads).
os.environ.update({'OPENBLAS_NUM_THREADS': '16', 'OMP_NUM_THREADS': '16',
                   'MKL_NUM_THREADS': '16'})
# (package importable)
import biocpd
import biocpd.analysis as analysis
from biocpd.metrics import calc_bhattacharyya_distance as orig_bd
from biocpd.auroc import compute_auroc

EPS_VALUES = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
RES = f'{RESULTS}'
OUT = f'{RESULTS}/sensitivity'


def load_sim():
    expr = pd.read_csv(f'{BASE}/simulated/expression.csv', index_col=0)
    meta = pd.read_csv(f'{BASE}/simulated/metadata.csv', index_col=0)
    X = expr.values.astype(np.float32)
    top = np.argsort(np.var(X, axis=0))[-2000:]
    return X[:, top], meta['Step'].values.astype(np.float64), 0.05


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
    print(f'[{dname}] cells={X.shape[0]} genes={X.shape[1]} span={span:.2f} delta={delta:.3f}', flush=True)
    for eps in EPS_VALUES:
        analysis.calc_bhattacharyya_distance = functools.partial(orig_bd, eps=eps)
        try:
            df = analysis.sliding_window_scan(X, pt, step_ratio=0.02,
                                              safe_margin_ratio=0.02,
                                              min_cells_ratio=0.025, random_state=42)
            df, _, _ = analysis.compute_combined_score(df)
            peaks = analysis.find_cliff_peaks(df, prominence=0.15, distance=3)
        except Exception as e:
            print(f'  eps={eps}: ERROR {e}', flush=True)
            rows.append(dict(dataset=dname, eps=eps, rank1_t=np.nan, auroc=np.nan,
                             confidence=np.nan, n_peaks=0))
            continue
        if len(peaks) == 0:
            rows.append(dict(dataset=dname, eps=eps, rank1_t=np.nan, auroc=np.nan,
                             confidence=np.nan, n_peaks=0))
        else:
            t1 = float(peaks['t'].iloc[0])
            conf = float(peaks['Confidence'].iloc[0])
            aurocs = []
            for t in peaks['t'].values:
                a = compute_auroc(X.astype(np.float64), pt, float(t), delta, n_null=0, random_seed=42)
                if a is not None:
                    aurocs.append(a['auroc'])
            mean_auroc = float(np.mean(aurocs)) if aurocs else np.nan
            rows.append(dict(dataset=dname, eps=eps, rank1_t=t1, auroc=mean_auroc,
                             confidence=conf, n_peaks=len(peaks)))
        print(f'  eps={eps:g} -> rank1_t={rows[-1]["rank1_t"]} auroc={rows[-1]["auroc"]:.4f}', flush=True)
    analysis.calc_bhattacharyya_distance = orig_bd  # restore

res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/bd_eps_sensitivity_details.csv', index=False)
piv = res.pivot_table(index='dataset', columns='eps', values='auroc')
piv = piv[EPS_VALUES]  # order columns
piv.to_csv(f'{OUT}/bd_eps_sensitivity_heatmap.csv')
print('\n=== AUROC heatmap (rows=dataset, cols=eps) ===')
print(piv.to_string())
print('\n=== rank-1 t ===')
print(res.pivot_table(index='dataset', columns='eps', values='rank1_t')[EPS_VALUES].to_string())
print(f'\nsaved details + heatmap csv under {OUT}')
