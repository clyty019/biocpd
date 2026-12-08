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

"""Bio-CPD on simulated system WITH vs WITHOUT critical transition (Comment 3).

  - abrupt  : splatter paths + manual step perturbations (existing simulated;
              strong x1.6 step at steps 40-45, plus weak x1.3/x1.4)
  - smooth  : splatter paths + smooth sinusoidal per-gene change only
              (no discontinuity / no abrupt local change)

Both go through the identical Bio-CPD pipeline; we compare the CPI peak
(presence / strength) and the detected-cliff AUROC.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1'})
# (package importable; path insert removed)
from biocpd.analysis import sliding_window_scan, compute_combined_score, find_cliff_peaks
from biocpd.auroc import compute_auroc

OUT = f'{BASE}/derived'
DELTA_RATIO = 0.10

ARMS = [
    ('abrupt (with transition)',
     f'{BASE}/simulated/expression.csv',
     f'{BASE}/simulated/metadata.csv'),
    ('smooth (no transition)',
     f'{BASE}/simulated/smooth_expression.csv',
     f'{BASE}/simulated/smooth_metadata.csv'),
]


def load_csv(expr_f, meta_f):
    expr = pd.read_csv(expr_f, index_col=0)
    meta = pd.read_csv(meta_f, index_col=0)
    X = expr.values.astype(np.float32)
    top = np.argsort(np.var(X, axis=0))[-2000:]
    return X[:, top], meta['Step'].values.astype(np.float64)


def run_biocpd(X, pt, label):
    span = pt.max() - pt.min()
    delta = span * DELTA_RATIO
    df = sliding_window_scan(X, pt, step_ratio=0.02, safe_margin_ratio=0.02,
                             min_cells_ratio=0.025, random_state=42)
    df, _, _ = compute_combined_score(df)
    peaks = find_cliff_peaks(df, prominence=0.15, distance=3)
    max_bhatt = float(df['bhatt'].max())
    max_cpi = float(df['combined_score'].max())
    if len(peaks) == 0:
        return df, dict(arm=label, n_peaks=0, rank1_t=np.nan, rank1_conf=np.nan,
                        max_bhatt=max_bhatt, max_cpi=max_cpi, mean_auroc=np.nan)
    t1 = float(peaks['t'].iloc[0])
    conf1 = float(peaks['CPI'].iloc[0])
    aurocs = []
    for t in peaks['t'].values:
        a = compute_auroc(X.astype(np.float64), pt, float(t), delta, n_null=0,
                          random_seed=42)
        if a is not None:
            aurocs.append(a['auroc'])
    mean_auroc = float(np.mean(aurocs)) if aurocs else np.nan
    return df, dict(arm=label, n_peaks=len(peaks), rank1_t=t1, rank1_conf=conf1,
                    max_bhatt=max_bhatt, max_cpi=max_cpi, mean_auroc=mean_auroc)


def main():
    rows, curves = [], {}
    for label, ef, mf in ARMS:
        X, pt = load_csv(ef, mf)
        df, info = run_biocpd(X, pt, label)
        rows.append(info)
        curves[label] = df
        print(f"[{label}] n_peaks={info['n_peaks']} rank1_t={info['rank1_t']:.4f} "
              f"rank1_conf={info['rank1_conf']:.4f} max_bhatt={info['max_bhatt']:.1f} "
              f"max_cpi={info['max_cpi']:.4f} mean_auroc={info['mean_auroc']:.4f}",
              flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(f'{OUT}/with_vs_without_transition_results.csv', index=False)

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6), sharex=True)
    colors = {'abrupt (with transition)': '#c0392b',
              'smooth (no transition)': '#2c7bb6'}
    for key, ax in zip([r['arm'] for r in rows], axes):
        d = curves[key]
        ax.plot(d['t'], d['combined_score'], color=colors[key], lw=1.8)
        info = next(r for r in rows if r['arm'] == key)
        if info['n_peaks'] > 0:
            ax.scatter(info['rank1_t'], info['rank1_conf'], color=colors[key],
                       edgecolor='black', s=70, zorder=5)
        ax.axhline(0.15, color='grey', ls='--', lw=1, alpha=0.6)
        ax.set_ylabel('CPI')
        ax.set_title(key, fontsize=11, fontweight='bold')
    axes[-1].set_xlabel('Pseudotime (Step)')
    fig.suptitle('Bio-CPD: simulated system with vs without a critical transition',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ['pdf', 'png']:
        fig.savefig(f'{OUT}/with_vs_without_transition_CPI.{ext}', dpi=300,
                    bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f'\nsaved {OUT}/with_vs_without_transition_results.csv and CPI plot')


if __name__ == '__main__':
    main()
