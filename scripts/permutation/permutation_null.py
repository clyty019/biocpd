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

"""Permutation null for the 5 primary datasets (simulated + 4 real).

Two-layer design (see Methods):
  DETECTION  = original pipeline unchanged: per-curve MinMaxScaler + entropy
               weights -> CPI -> find_peaks(prominence=0.15, distance=3).
  STATISTIC  = fixed-reference CPI (real-data BD/WD min-max + real weights),
               a cross-permutation-comparable peak significance statistic.

Significance (nominal peak-level permutation p, then BH-FDR):
  For each observed peak j at position t_j with statistic S_j, and for each of
  B permutations, run the COMPLETE detection on shuffled pseudotime, then take
  the strongest SELECTED null peak whose position falls in the local window
  [t_j - d, t_j + d] (d = distance x step_size = 3 x 0.02 x span, i.e. the
  window a detected peak occupies given find_peaks distance=3); if none falls
  in the window, the null statistic is 0. Then
      p_j = (1 + #{b : T_bj^null >= S_j}) / (B + 1)
  and Benjamini-Hochberg FDR is applied across the k peaks of the dataset;
  q < 0.05 -> 'confirmed', otherwise 'exploratory candidate'.

Inputs: X_hvg.npy (n_cells x 2000 HVG) + pseudotime.npy (monocle2) per dataset.
The real-data peak count/positions reproduce Table 4 of the manuscript.
"""
import os, sys, argparse

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from multiprocessing import get_context

# (package importable; path insert removed)
from biocpd.analysis import sliding_window_scan
from biocpd.metrics import get_entropy_weights

OUT = f'{BASE}/derived'
PLOT = f'{RESULTS}/plot_data'
PROM = 0.15
DIST = 3
STEP_RATIO = 0.02

DATASETS = ['simulated', 'periodontitis', 'dfu', 'crc', 'gc']

XDICT, PTDICT = {}, {}
SCALE, W = {}, {}


def load(ds):
    XDICT[ds] = np.load(f'{PLOT}/{ds}/X_hvg.npy').astype(np.float32)
    PTDICT[ds] = np.load(f'{PLOT}/{ds}/pseudotime.npy').astype(np.float64)


def scan_curve(X, pt):
    df = sliding_window_scan(X, pt, step_ratio=STEP_RATIO, safe_margin_ratio=0.02,
                             min_cells_ratio=0.025, random_state=42)
    return df['bhatt'].values, df['wass'].values, df['t'].values


def fixed_cpi(bhatt, wass, scale, w):
    bd_min, bd_max, wd_min, wd_max = scale
    nb = (bhatt - bd_min) / (bd_max - bd_min)
    nw = (wass - wd_min) / (wd_max - wd_min)
    return w[0] * nb + w[1] * nw


def peak_idx(cpi):
    idx, _ = find_peaks(cpi, prominence=PROM, distance=DIST)
    return idx[np.argsort(cpi[idx])[::-1]]


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return p
    idx = np.argsort(p)
    q = p[idx] * n / np.arange(1, n + 1)
    for i in range(n - 2, -1, -1):
        q[i] = min(q[i], q[i + 1])
    out = np.empty(n)
    out[idx] = q
    return out


def run_null(ds, seed):
    """Complete detection on shuffled pseudotime -> null peaks (position, statistic)."""
    X, pt = XDICT[ds], PTDICT[ds]
    pt = np.random.RandomState(seed).permutation(pt.copy())
    bhatt, wass, t = scan_curve(X, pt)
    _, w_sh = get_entropy_weights(np.column_stack([bhatt, wass]))
    scale_sh = (bhatt.min(), bhatt.max(), wass.min(), wass.max())
    idx = peak_idx(fixed_cpi(bhatt, wass, scale_sh, w_sh))   # DETECTION
    S = fixed_cpi(bhatt[idx], wass[idx], SCALE[ds], W[ds])   # STATISTIC
    return t[idx], S


def main(n_null, n_proc):
    for ds in DATASETS:
        load(ds)

    real = {}
    for ds in DATASETS:
        bhatt, wass, t = scan_curve(XDICT[ds], PTDICT[ds])
        scale = (bhatt.min(), bhatt.max(), wass.min(), wass.max())
        _, w = get_entropy_weights(np.column_stack([bhatt, wass]))
        SCALE[ds], W[ds] = scale, w
        cpi = fixed_cpi(bhatt, wass, scale, w)
        idx = peak_idx(cpi)
        real[ds] = dict(t=t[idx], bhatt=bhatt[idx], cpi=cpi[idx],
                        n_peaks=len(idx), w_bd=float(w[0]))
        print(f"[{ds}] real peaks={len(idx)}  t={[round(float(x), 2) for x in t[idx]]}  "
              f"w_BD={w[0]:.3f}", flush=True)

    if n_null == 0:
        print("\nreal-only run (no permutations).", flush=True)
        return

    tasks = [(ds, i * 1000 + di) for di, ds in enumerate(DATASETS)
             for i in range(n_null)]
    print(f"\nrunning {len(tasks)} permutations on {n_proc} procs ...", flush=True)
    ctx = get_context('fork')
    with ctx.Pool(n_proc) as pool:
        res = pool.starmap(run_null, tasks, chunksize=1)

    null_peaks = {ds: [] for ds in DATASETS}
    null_npk = {ds: [] for ds in DATASETS}
    for (ds, _), (tn, Sn) in zip(tasks, res):
        null_peaks[ds].append((tn, Sn))
        null_npk[ds].append(len(tn))

    rows = []
    print("\n" + "=" * 100)
    for ds in DATASETS:
        r = real[ds]
        nk = np.array(null_npk[ds])
        B = len(null_peaks[ds])
        span = PTDICT[ds].max() - PTDICT[ds].min()
        d = DIST * STEP_RATIO * span   # local-window half-width

        print(f"\n=== {ds} ===")
        print(f"  w_BD={r['w_bd']:.3f}  null peaks/perm: mean={nk.mean():.2f} "
              f"max={nk.max()} (>=1 in {(nk >= 1).mean()*100:.0f}% of {B})  "
              f"local-window half-width d={d:.3f}")

        pvals = []
        for k in range(r['n_peaks']):
            tj, Sj = r['t'][k], r['cpi'][k]
            cnt = 0
            for tn, Sn in null_peaks[ds]:
                inwin = np.abs(tn - tj) <= d
                Tbj = float(Sn[inwin].max()) if inwin.any() else 0.0
                if Tbj >= Sj:
                    cnt += 1
            pvals.append((1 + cnt) / (B + 1))
        pvals = np.array(pvals)
        padj = bh_fdr(pvals) if len(pvals) else np.array([])
        labels = ['confirmed' if p < 0.05 else 'exploratory candidate'
                  for p in padj]

        print(f"\n  {'Rank':>4} {'t':>8} {'abs_BD':>10} {'CPI':>7} "
              f"{'p(nom)':>9} {'p_adj(BH)':>10}  label")
        print("  " + "-" * 64)
        for k in range(r['n_peaks']):
            rows.append(dict(dataset=ds, rank=k + 1, t=round(float(r['t'][k]), 3),
                             abs_BD=round(float(r['bhatt'][k]), 1),
                             CPI=round(float(r['cpi'][k]), 4),
                             p_nominal=pvals[k], p_adj_bh=padj[k], label=labels[k]))
            print(f"  {k+1:>4} {r['t'][k]:8.3f} {r['bhatt'][k]:10.1f} {r['cpi'][k]:7.4f} "
                  f"{pvals[k]:9.4f} {padj[k]:10.4f}  {labels[k]}")

    pd.DataFrame(rows).to_csv(f'{OUT}/permutation_null_5datasets.csv', index=False)
    print(f"\nsaved {OUT}/permutation_null_5datasets.csv")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--proc', type=int, default=20)
    a = ap.parse_args()
    main(a.n, a.proc)
