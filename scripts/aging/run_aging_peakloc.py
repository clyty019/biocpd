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

"""Donor-level peak-location bootstrap for the aging rebuttal.

The cell-level analysis detects change points at 49.6 and 57.6 yr. To provide
uncertainty in peak LOCATION at the donor level (reviewer: "a donor-level
bootstrap ... should provide uncertainty in peak location"), the exact same
Bio-CPD sliding-window scan is re-run on donor-level pseudobulk profiles
ordered by chronological age (each donor = one independent analytical unit),
and donors are bootstrap-resampled (B replicates) to obtain a 95% CI on the
donor-level location of each candidate change point.

A candidate is "reproduced" in a bootstrap sample if a donor-level peak is
detected within TOL years of the cell-level candidate.

Strict consistency with the cell-level scan
-------------------------------------------
The scan runs on the FULL 2000-HVG donor pseudobulk matrix, with the same
sliding-window parameters (step_ratio=0.02, safe_margin_ratio=0.02,
min_cells_ratio=0.025), the same combined-score entropy weighting
(compute_combined_score) and the same peak detection
(find_cliff_peaks, prominence=0.15, distance=5) as the
cell-level analysis (run_aging_v3.py). The only difference is that the two
per-window distance functions are replaced by numerically-equivalent fast
implementations: the Bhattacharyya distance, which otherwise requires
inverting a 2000x2000 covariance per window (O(d^3), ~50 s/scan), is computed
exactly via the Woodbury identity / Sylvester determinant lemma on the small
(2*MIN_CELLS) x (2*MIN_CELLS) Gram matrices, and the Wasserstein distance
(equal-length, equal-weight samples) via sorted-array mean absolute difference
(identical to scipy.stats.wasserstein_distance for this case).

Self-validation (run at startup): the fast scan is compared against the
original biocpd sliding_window_scan on the full 421-donor profiles window by
window; the script aborts unless the detected peak sets are identical.

Outputs (OUT):
  peakloc_cp_results.csv/.json   per-CP donor-level location + bootstrap CI
  Figure_aging_pseudobulk_peakloc.pdf/.png

Usage:  python3 run_aging_pseudobulk_peakloc.py
"""
import os
import sys
import json

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})

import numpy as np
import pandas as pd
from biocpd.analysis import sliding_window_scan, compute_combined_score, \
    find_cliff_peaks

OUT = f'{RESULTS}/aging_pseudobulk'
# cell-level candidates (from BioCPD_v3.json)
CPS = [49.64, 57.62]
TOL = 4.0                # years: donor-level peak must land within this of candidate
N_BOOT = 500
SEED = 42
# detection params identical to the cell-level analysis (run_aging_v3.py)
STEP, SAFE, MINR = 0.02, 0.02, 0.025
PROM, DIST = 0.15, 5


# ---------------------------------------------------------------------------
# Fast, numerically-equivalent distance functions (full 2000-gene space)
# ---------------------------------------------------------------------------
def bd_fast(X_a, X_b, eps=1e-4):
    """Bhattacharyya distance, exact, but O(m^2 d + m^3) instead of O(d^3).

    Matches biocpd.metrics.calc_bhattacharyya_distance numerically (verified
    to ~1e-11 relative). Uses the Woodbury identity and Sylvester determinant
    lemma on the small centered Gram matrices A A^T (m x m) and M M^T
    (2m x 2m), where m is the window size and d = 2000 is the gene count.
    """
    d = X_a.shape[1]; m = X_a.shape[0]; k = m - 1
    mu1 = X_a.mean(axis=0); mu2 = X_b.mean(axis=0)
    A = X_a - mu1; B = X_b - mu2
    G1 = A @ A.T / k; G2 = B @ B.T / k
    l1 = d * np.log(eps) + np.linalg.slogdet(np.eye(m) + G1 / eps)[1]
    l2 = d * np.log(eps) + np.linalg.slogdet(np.eye(m) + G2 / eps)[1]
    M = np.vstack([A, B]); G = M @ M.T
    lp = d * np.log(eps) + np.linalg.slogdet(np.eye(2 * m) + G / (2 * k) / eps)[1]
    diff = mu1 - mu2; Md = M @ diff
    K = (2 * k) * np.eye(2 * m) + G / eps
    term1 = 0.125 * ((1 / eps) * np.dot(diff, diff)
                     - (1 / eps ** 2) * (Md @ np.linalg.solve(K, Md)))
    term2 = 0.5 * lp - 0.25 * l1 - 0.25 * l2
    bd = term1 + term2
    return bd if bd > 0 else 0.0


def wd_fast(X_a, X_b):
    """Wasserstein distance: for equal-length equal-weight samples equals
    scipy.stats.wasserstein_distance, computed via sorted mean abs diff."""
    return np.mean(np.abs(np.sort(X_a, axis=0) - np.sort(X_b, axis=0)))


def scan_fast(features, time_vec, step_ratio=STEP, safe_margin_ratio=SAFE,
              min_cells_ratio=MINR, random_state=SEED):
    """Identical window logic to biocpd.analysis.sliding_window_scan, but with
    the fast distance functions."""
    total_cells = len(time_vec); total_span = time_vec.max() - time_vec.min()
    step_size = total_span * step_ratio
    SAFE_MARGIN = total_span * safe_margin_ratio
    MIN_CELLS = max(10, int(total_cells * min_cells_ratio))
    results = []
    for t in np.arange(time_vec.min() + SAFE_MARGIN,
                       time_vec.max() - SAFE_MARGIN, step_size):
        mask_a = time_vec < t; mask_b = time_vec >= t
        if mask_a.sum() < MIN_CELLS or mask_b.sum() < MIN_CELLS:
            continue
        idx_a = np.where(mask_a)[0][np.argsort(time_vec[mask_a])][-MIN_CELLS:]
        idx_b = np.where(mask_b)[0][np.argsort(time_vec[mask_b])][:MIN_CELLS]
        X_a, X_b = features[idx_a], features[idx_b]
        try:
            d_b = bd_fast(X_a, X_b); d_w = wd_fast(X_a, X_b)
            if not np.isnan(d_b):
                results.append({'t': t, 'bhatt': d_b, 'wass': d_w})
        except Exception:
            continue
    return pd.DataFrame(results)


def combined(df):
    """Same combined score + peak pipeline as the cell-level analysis."""
    df, _, _ = compute_combined_score(df)
    return df


def detect(X, t):
    df = combined(scan_fast(X, t))
    peaks = find_cliff_peaks(df, prominence=PROM, distance=DIST)
    if peaks is None or len(peaks) == 0:
        return np.array([])
    return np.sort(peaks['t'].values)


def match(cp_t, peaks):
    """Age of the donor-level peak nearest to cp_t, NaN if none within TOL."""
    if len(peaks) == 0:
        return np.nan
    d = np.abs(peaks - cp_t)
    if d.min() <= TOL:
        return float(peaks[d.argmin()])
    return np.nan


# ---------------------------------------------------------------------------
# Load donor pseudobulk (421 x 2000, same 2000 HVG genes as the cell level)
# ---------------------------------------------------------------------------
pseudo = np.load(f'{OUT}/pseudobulk_profiles.npy')
don = pd.read_csv(f'{OUT}/pseudobulk_donors.csv')
age = don['age'].values.astype(float)
n = len(age)
print(f'donors: {n}, age {age.min():.0f}-{age.max():.0f}, '
      f'pseudobulk {pseudo.shape} (2000 HVG genes)')

# --- self-validation: fast scan == original scan on the full data ---
print('\n[verify] fast scan vs original biocpd sliding_window_scan ...')
df_ref = sliding_window_scan(pseudo, age, step_ratio=STEP,
                             safe_margin_ratio=SAFE, min_cells_ratio=MINR,
                             random_state=SEED)
df_f = scan_fast(pseudo, age)
pk_ref = find_cliff_peaks(combined(df_ref.copy()), prominence=PROM,
                            distance=DIST)['t'].values
pk_f = find_cliff_peaks(combined(df_f.copy()), prominence=PROM,
                          distance=DIST)['t'].values
print(f'  windows: {len(df_ref)} == {len(df_f)}: '
      f'{len(df_ref) == len(df_f)}')
print(f'  max |bhatt| {np.abs(df_ref.bhatt.values - df_f.bhatt.values).max():.2e}'
      f'  max |wass| {np.abs(df_ref.wass.values - df_f.wass.values).max():.2e}')
print(f'  original peaks: {[round(t, 2) for t in np.sort(pk_ref)]}')
print(f'  fast     peaks: {[round(t, 2) for t in np.sort(pk_f)]}')
assert len(df_ref) == len(df_f) and np.allclose(np.sort(pk_ref), np.sort(pk_f)), \
    'VERIFICATION FAILED: fast scan does not reproduce the original scan'
print('  [verify] OK: fast scan numerically reproduces the original scan\n')

# --- full-data donor-level detection (point estimate) ---
peaks_full = detect(pseudo, age)
print('full-data donor-level peaks:', [round(t, 2) for t in peaks_full])

# --- bootstrap: resample donors, re-detect, match each candidate ---
rng = np.random.RandomState(SEED)
rows = []
boot_dist = {}
for cp_t in CPS:
    loc_full = match(cp_t, peaks_full)
    locs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.choice(n, size=n, replace=True)
        locs[b] = match(cp_t, detect(pseudo[idx], age[idx]))
        if (b + 1) % 100 == 0:
            print(f'  [CP {cp_t:.2f}] bootstrap {b + 1}/{N_BOOT}', flush=True)
    ok = ~np.isnan(locs)
    locs_ok = locs[ok]
    if len(locs_ok) == 0:
        lo = hi = np.nan
    else:
        lo, hi = np.percentile(locs_ok, [2.5, 97.5])
    rate = float(ok.mean())
    boot_dist[round(cp_t, 2)] = locs
    rows.append({'cp_cell': cp_t, 'cp_donor': None if np.isnan(loc_full)
                 else round(loc_full, 2),
                 'bootstrap_ci_lo': None if np.isnan(lo) else round(lo, 2),
                 'bootstrap_ci_hi': None if np.isnan(hi) else round(hi, 2),
                 'reproduced_frac': round(rate, 3),
                 'n_boot': int(len(locs_ok))})
    print(f'  CP {cp_t:.2f} yr: donor-level location '
          f'{loc_full if not np.isnan(loc_full) else "NA"}'
          f'  bootstrap 95% CI [{lo if not np.isnan(lo) else "NA"}, '
          f'{hi if not np.isnan(hi) else "NA"}]  '
          f'reproduced {rate:.0%} of {N_BOOT}')

res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/peakloc_cp_results.csv', index=False)
with open(f'{OUT}/peakloc_cp_results.json', 'w') as fj:
    json.dump(rows, fj, indent=2)

# --- figure ---
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, MAIN, MIN, ACC = '#111111', '#2E86C1', '#B3B6B7', '#85C1E9'
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# panel 1: donor-level detection signal + peaks + cell-level candidates
ax = axes[0]
df_full = combined(scan_fast(pseudo, age))
ax.plot(df_full['t'], df_full['combined_score'], color=MAIN, lw=1.4)
for t_pk in peaks_full:
    ax.axvline(t_pk, color=INK, ls=':', lw=1.0, alpha=0.7)
ax.plot(peaks_full, [ax.get_ylim()[1] * 0.96] * len(peaks_full),
        marker='v', ls='', color=INK, ms=8)
for cp_t in CPS:
    ax.axvline(cp_t, color='#C0392B', ls='--', lw=1.4)
    ax.text(cp_t, ax.get_ylim()[0] + 0.02, f'cell-level {cp_t:.1f}',
            color='#C0392B', fontsize=8, ha='center')
ax.set_xlabel('Chronological age (yr)')
ax.set_ylabel('Donor-level combined score')
ax.set_title('Donor-level change-point scan (421 donors, 2000 HVG)', fontsize=11)
ax.spines[['top', 'right']].set_visible(False)

# panels 2-3: bootstrap distribution of matched peak location per candidate
for ax, row in zip(axes[1:], rows):
    locs = boot_dist[row['cp_cell']]
    locs = locs[~np.isnan(locs)]
    ax.hist(locs, bins=24, color=MIN, alpha=0.9, edgecolor='none')
    if not np.isnan(row['cp_donor']):
        ax.axvline(row['cp_donor'], color=MAIN, lw=1.8)
    if row['bootstrap_ci_lo'] is not None:
        ax.axvspan(row['bootstrap_ci_lo'], row['bootstrap_ci_hi'],
                   color=ACC, alpha=0.35)
    lab = (f'cell-level {row["cp_cell"]:.1f} yr'
           f'\ndonor-level: {row["cp_donor"]} yr'
           f'\n95% CI [{row["bootstrap_ci_lo"]}, {row["bootstrap_ci_hi"]}]'
           f'\nreproduced {row["reproduced_frac"]:.0%} of bootstrap')
    ax.text(0.03, 0.97, lab, transform=ax.transAxes, va='top', fontsize=9,
            color=INK)
    ax.set_xlabel('Donor-level peak age (yr)')
    ax.set_title(f'Bootstrap peak location — {row["cp_cell"]:.1f} yr CP',
                 fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)

fig.tight_layout(pad=1.2)
fig.savefig(f'{OUT}/Figure_aging_pseudobulk_peakloc.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/Figure_aging_pseudobulk_peakloc.png', dpi=300,
            bbox_inches='tight')
print(f'\nsaved {OUT}/Figure_aging_pseudobulk_peakloc.pdf/.png')
print(f'saved {OUT}/peakloc_cp_results.csv/.json')
