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

"""Absolute BD / WD curves (NOT normalized CPI) for abrupt vs smooth.

Companion to 47_biocpd_with_vs_without_transition.py.  That script only plots
the MinMax-normalized CPI (combined_score), where the smooth arm's flat noise
gets rescaled to near-1 and reads as 8 spurious peaks.  Here we plot the raw,
absolute BD (bhatt) and WD (wass) per sliding window, on a shared y-axis per
metric, so the abrupt arm's single 17x BD spike is directly visible against
the smooth arm's flat baseline.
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
from biocpd.analysis import sliding_window_scan, compute_combined_score

OUT = f'{BASE}/derived'
DELTA_RATIO = 0.10

ARMS = [
    ('abrupt (with transition)', '#c0392b',
     f'{BASE}/simulated/expression.csv',
     f'{BASE}/simulated/metadata.csv'),
    ('smooth (no transition)', '#2c7bb6',
     f'{BASE}/simulated/smooth_expression.csv',
     f'{BASE}/simulated/smooth_metadata.csv'),
]


def load_csv(expr_f, meta_f):
    expr = pd.read_csv(expr_f, index_col=0)
    meta = pd.read_csv(meta_f, index_col=0)
    X = expr.values.astype(np.float32)
    top = np.argsort(np.var(X, axis=0))[-2000:]
    return X[:, top], meta['Step'].values.astype(np.float64)


def scan(X, pt):
    span = pt.max() - pt.min()
    delta = span * DELTA_RATIO
    df = sliding_window_scan(X, pt, step_ratio=0.02, safe_margin_ratio=0.02,
                             min_cells_ratio=0.025, random_state=42)
    df, _, _ = compute_combined_score(df)
    return df


def main():
    curves = {}
    for label, color, ef, mf in ARMS:
        X, pt = load_csv(ef, mf)
        curves[label] = scan(X, pt)

    # absolute-value summary for the caption / response
    for label, _, _, _ in ARMS:
        d = curves[label]
        print(f"[{label}] BD max={d['bhatt'].max():.1f} mean={d['bhatt'].mean():.1f} | "
              f"WD max={d['wass'].max():.4f} mean={d['wass'].mean():.4f}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    metrics = [('bhatt', 'Bhattacharyya distance (BD, absolute)'),
               ('wass', 'Wasserstein distance (WD, absolute)')]
    for ax, (col, ylabel) in zip(axes, metrics):
        for label, color, _, _ in ARMS:
            d = curves[label]
            ax.plot(d['t'], d[col], color=color, lw=1.8, label=label)
            # mark the abrupt arm's global max
            if 'abrupt' in label:
                imax = int(np.argmax(d[col].values))
                ax.scatter(d['t'].iloc[imax], d[col].iloc[imax], color=color,
                           edgecolor='black', s=70, zorder=5)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Pseudotime (Step)')
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle('Absolute BD / WD distinguish an abrupt transition from a smooth drift\n'
                 '(same pipeline as the CPI figure; no normalization applied)',
                 fontsize=12, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ['pdf', 'png']:
        fig.savefig(f'{OUT}/with_vs_without_transition_absolute_BD_WD.{ext}',
                    dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"\nsaved {OUT}/with_vs_without_transition_absolute_BD_WD.[pdf,png]")


if __name__ == '__main__':
    main()
