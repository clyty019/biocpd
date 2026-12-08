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

"""Run Bio-CPD with Slingshot pseudotime on the 4 real datasets.
Default params, extract_ratio=0.04 (same as the monocle run). Saves CPI plots
and rank-1 tipping barcodes for the barcode-overlap comparison."""
import os, sys
import numpy as np
import pandas as pd
import anndata as ad

# (package importable; path insert removed)
import biocpd

OUT = f'{BASE}/derived/slingshot'
DATASETS = {
    'periodontitis': f'{BASE}/periodontitis/expression.h5ad',
    'dfu': f'{BASE}/dfu/expression.h5ad',
    'crc': f'{BASE}/crc/expression.h5ad',
    'gc': f'{BASE}/gastric/expression.h5ad',
}

summary = []
for name, hp in DATASETS.items():
    a = ad.read_h5ad(hp)
    X = a.X.toarray() if hasattr(a.X, 'toarray') else np.asarray(a.X)
    sl = pd.read_csv(f'{OUT}/{name}/slingshot_pseudotime.csv')
    sl = sl.dropna(subset=['pseudotime'])
    b2pt = dict(zip(sl['barcode'].astype(str), sl['pseudotime']))
    obs_names = [str(b) for b in a.obs_names]
    pt = np.array([b2pt.get(b, np.nan) for b in obs_names])
    mask = ~np.isnan(pt)
    X_al = X[mask].astype(np.float32)
    pt_al = pt[mask].astype(np.float64)
    bc = [obs_names[i] for i in range(len(obs_names)) if mask[i]]

    adata = ad.AnnData(X_al)
    adata.obs_names = bc
    adata.obs['Pseudotime'] = pt_al

    print(f'[{name}] n_cells={X_al.shape[0]} pseudo=[{pt_al.min():.3f},{pt_al.max():.3f}]', flush=True)
    peaks = biocpd.bio_cpd_pipeline(
        adata, time_col='Pseudotime', feature_type='raw',
        step_ratio=0.02, safe_margin_ratio=0.02, min_cells_ratio=0.025,
        prominence=0.15, distance=3,
        auroc_n_null=0, extract_ratio=0.04,
        save_dir=f'{OUT}/{name}',
        save_plot=f'{OUT}/{name}/BioCPD_slingshot_cpi.pdf',
        do_plot=True, random_seed=42,
    )
    if peaks is None or peaks.empty:
        summary.append(dict(dataset=name, rank1_t=np.nan, n_peaks=0))
        print(f'  -> no peaks', flush=True)
    else:
        summary.append(dict(dataset=name, rank1_t=float(peaks['t'].iloc[0]),
                            n_peaks=len(peaks)))
        print(f'  -> rank1_t={peaks["t"].iloc[0]:.4f} n_peaks={len(peaks)}', flush=True)

pd.DataFrame(summary).to_csv(f'{OUT}/biocpd_slingshot_summary.csv', index=False)
print('\n=== Bio-CPD (Slingshot) summary ===')
print(pd.DataFrame(summary).to_string(index=False))
