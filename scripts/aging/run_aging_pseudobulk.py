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

"""Donor-level pseudobulk analysis for the aging rebuttal.

For each of the two age-associated candidate change points selected for
donor-level testing (49.6 and 57.6 yr, chosen for donor-level power and
cell-level support; positions taken from BioCPD_v3.json), single-cell
expression is aggregated within each donor to form a donor-level pseudobulk
profile, such that each donor is one independent analytical unit. Donors are
split into pre/post by the CP age and separated with a leave-one-donor-out
ridge logistic regression on the top PCA components of the pseudobulk
matrix. Uncertainty in the donor-level AUROC is quantified by a donor
bootstrap (95% percentile CI); no age-preserving null is computed (reviewer
offered "bootstrap OR null").

Sampling, HVG and peak positions are reused from run_aging_v3.py, so the
analysis is reproducible on the exact data of the paper.

Outputs (OUT):
  pseudobulk_donors.csv            donor, age, n_cells
  pseudobulk_profiles.npy          421 x 2000 donor-level mean expression
  pseudobulk_cp_results.csv/.json  per-CP donor AUROC + bootstrap CI
  Figure_aging_pseudobulk.pdf/.png 3-panel figure (age map + 2 CP panels)

Usage:  python3 run_aging_pseudobulk.py
"""
import os
import sys
import json
import time

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})

import numpy as np
import pandas as pd
import h5py
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
H5AD = f'{BASE}/aging/cohort.h5ad'
SRC = f'{RESULTS}/aging'
OUT = f'{RESULTS}/aging_pseudobulk'
N_PER = 1000            # cells per donor (matches run_aging_v3.py)
SEED = 42
K_FIX = 20              # PCA components for the headline classifier
K_SWEEP = [10, 15, 20, 25, 30]   # K-sensitivity (point estimate only)
N_BOOT = 500            # donor bootstrap replicates
# candidate CPs carried to the donor level (values from BioCPD_v3.json)
CP_TARGETS = [49.64, 57.62]

os.makedirs(OUT, exist_ok=True)
t0_all = time.time()

# ---------------------------------------------------------------------------
# Step 0: deterministically replay run_aging_v3 sampling -> donor per cell
# ---------------------------------------------------------------------------
print('=' * 70)
print('Step 0: replay sampling (seed 42, 1000 cells/donor) & align with saved files')
print('=' * 70)

with h5py.File(H5AD, 'r') as f:
    codes = f['obs']['sample']['codes'][:]
    cats = [c.decode() if isinstance(c, bytes) else c
            for c in f['obs']['sample']['categories'][:]]
    samples = np.array([cats[c] for c in codes])   # decoded donor ids (match run_aging_v3)
    ages = f['obs']['age'][:]

rng = np.random.RandomState(SEED)                  # fresh state, same as run_aging_v3
unique_samples = np.unique(samples)                # same iteration order as run_aging_v3
selected_lists = []
for s in unique_samples:
    idx = np.where(samples == s)[0]
    chosen = rng.choice(idx, size=min(N_PER, len(idx)), replace=False)
    selected_lists.append(chosen)
selected_indices = np.sort(np.concatenate(selected_lists))
donors_selected = samples[selected_indices]        # donor per sampled cell

# --- alignment checks against the saved paper intermediates ---
pt = np.load(f'{SRC}/pseudotime.npy')
X = np.load(f'{SRC}/X_dense.npy')
assert len(selected_indices) == pt.shape[0] == X.shape[0], 'row count mismatch'
assert np.allclose(pt, ages[selected_indices]), 'pseudotime.npy != ages[selected_indices]'
uniq_donors, inv = np.unique(donors_selected, return_inverse=True)
counts = np.bincount(inv)
n_donors = len(uniq_donors)
assert n_donors == 421, f'expected 421 donors, got {n_donors}'
assert (counts == N_PER).all(), 'some donor != 1000 sampled cells'
first_idx = np.unique(inv, return_index=True)[1]
donor_age = pt[first_idx]
print(f'OK: {len(selected_indices)} cells, {n_donors} donors, '
      f'{counts.min()}-{counts.max()} cells/donor')
print(f'OK: pseudotime.npy matches ages[selected_indices] (allclose)')
print(f'OK: X_dense shape {X.shape}, ages [{donor_age.min():.0f}, {donor_age.max():.0f}]')

# ---------------------------------------------------------------------------
# Step 1: donor pseudobulk (mean expression over the donor's sampled cells)
# ---------------------------------------------------------------------------
print('\n' + '=' * 70)
print('Step 1: donor pseudobulk (421 x 2000, mean over sampled cells)')
print('=' * 70)

pseudo = np.zeros((n_donors, X.shape[1]), dtype=np.float32)
np.add.at(pseudo, inv, X)
pseudo = (pseudo / counts[:, None]).astype(np.float32)
del X
np.save(f'{OUT}/pseudobulk_profiles.npy', pseudo)
pd.DataFrame({'donor': uniq_donors, 'age': donor_age.astype(int),
              'n_cells': counts}).to_csv(f'{OUT}/pseudobulk_donors.csv', index=False)
print(f'OK: pseudobulk {pseudo.shape} saved (mean log-norm expr over HVG)')
print(f'    {pseudo.mean():.3f} mean, {pseudo.std():.3f} sd')

# ---------------------------------------------------------------------------
# Step 2: donor-level AUROC (LOOCV ridge LR on PCA) + donor bootstrap CI
# ---------------------------------------------------------------------------
print('\n' + '=' * 70)
print('Step 2: donor-level AUROC per CP + bootstrap CI (no null)')
print('=' * 70)

with open(f'{SRC}/BioCPD_v3.json') as fj:
    b3 = json.load(fj)
peak_by_round = {round(r['pseudotime'], 2): r['pseudotime'] for r in b3['auroc_results']}
cps = [peak_by_round[t] for t in CP_TARGETS]
print(f'candidate CPs carried to the donor level: {[round(t, 2) for t in cps]}')

# standardize donor profiles, then fixed PCA basis (shared by all CPs & bootstraps)
mu, sd = pseudo.mean(0), pseudo.std(0)
sd[sd == 0] = 1.0
Z = (pseudo - mu) / sd
pca = PCA(n_components=K_FIX, random_state=SEED)
S = pca.fit_transform(Z)                                   # 421 x K_FIX
print(f'PCA: {K_FIX} components '
      f'({pca.explained_variance_ratio_[:K_FIX].sum():.3f} of variance)')

clf = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, solver='lbfgs')
loo = LeaveOneOut()

def loocv_auroc(Xf, y):
    proba = cross_val_predict(clf, Xf, y, cv=loo, method='predict_proba',
                              n_jobs=-1)[:, 1]
    if len(np.unique(proba)) < 2:
        return float('nan')
    return float(roc_auc_score(y, proba))

rows = []
boot_dist = {}                                    # cp_t -> bootstrap AUROC draws
for t_c in cps:
    pre = donor_age <= t_c
    post = donor_age > t_c
    n_pre, n_post = int(pre.sum()), int(post.sum())
    y = np.concatenate([np.zeros(n_pre), np.ones(n_post)])

    auroc = loocv_auroc(S, y)

    idx_pre = np.where(pre)[0]
    idx_post = np.where(post)[0]
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        bi = np.concatenate([rng.choice(idx_pre, size=n_pre, replace=True),
                             rng.choice(idx_post, size=n_post, replace=True)])
        yb = np.concatenate([np.zeros(n_pre), np.ones(n_post)])
        boot[b] = loocv_auroc(S[bi], yb)
        if (b + 1) % 100 == 0:
            print(f'  [CP {t_c:.2f}] bootstrap {b + 1}/{N_BOOT}', flush=True)
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    boot_dist[round(t_c, 2)] = boot
    rows.append({'cp_t': round(t_c, 2), 'n_pre': n_pre, 'n_post': n_post,
                 'donor_auroc': round(auroc, 4), 'ci_lo': round(lo, 4),
                 'ci_hi': round(hi, 4)})
    print(f'  CP {t_c:.2f} yr: pre={n_pre} post={n_post}  '
          f'donor AUROC={auroc:.3f}  bootstrap 95% CI [{lo:.2f}, {hi:.2f}]')

res = pd.DataFrame(rows)
res.to_csv(f'{OUT}/pseudobulk_cp_results.csv', index=False)
with open(f'{OUT}/pseudobulk_cp_results.json', 'w') as fj:
    json.dump(rows, fj, indent=2)

# K-sensitivity (point estimate only, no bootstrap): donor AUROC stable in K?
print('\n--- donor AUROC vs number of PCs (LOOCV point estimate) ---')
for kk in K_SWEEP:
    Sk = PCA(n_components=kk, random_state=SEED).fit_transform(Z)
    vals = []
    for t_c in cps:
        pre = donor_age <= t_c
        y = np.concatenate([np.zeros(int(pre.sum())), np.ones(int((~pre).sum()))])
        vals.append(loocv_auroc(Sk, y))
    print(f'  K={kk:>2d}: ' + '  '.join(f'CP {t:.2f} = {v:.3f}' for t, v in zip(cps, vals)))

# ---------------------------------------------------------------------------
# Step 3: figure
# ---------------------------------------------------------------------------
print('\n' + '=' * 70)
print('Step 3: figure')
print('=' * 70)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
INK, MAIN, MIN, ACC = '#111111', '#2E86C1', '#B3B6B7', '#85C1E9'

# panel 1: donors ordered by chronological age, CP cuts marked
ax = axes[0]
ax.hlines(0, donor_age.min() - 1, donor_age.max() + 1, color=MIN, lw=3)
ax.plot(donor_age, np.zeros(n_donors), ls='', marker='|', color=MAIN,
        ms=14, mew=1.6)
for t_c in cps:
    ax.axvline(t_c, color=INK, ls='--', lw=1.4)
    ax.text(t_c, 0.62, f'{t_c:.1f} yr', color=INK, fontsize=9,
            ha='center', va='bottom')
ax.set_xlabel('Chronological age (yr)')
ax.set_yticks([])
ax.set_xlim(donor_age.min() - 2, donor_age.max() + 2)
ax.set_title(f'{n_donors} donors ordered by chronological age', fontsize=11)
for sp in ['top', 'right', 'left']:
    ax.spines[sp].set_visible(False)

# panels 2-3: one per CP — bootstrap AUROC distribution + observed + CI
for ax, row in zip(axes[1:], rows):
    boot_b = boot_dist[row['cp_t']]
    n_pre, n_post = row['n_pre'], row['n_post']
    lo, hi = row['ci_lo'], row['ci_hi']
    ax.hist(boot_b, bins=30, color=MIN, alpha=0.9, edgecolor='none')
    ax.axvline(row['donor_auroc'], color=INK, ls='--', lw=1.6)
    ax.axvspan(lo, hi, color=ACC, alpha=0.35)
    ax.text(0.03, 0.97,
            f'CP {row["cp_t"]:.1f} yr\nn_pre={n_pre}, n_post={n_post}'
            f'\nAUROC = {row["donor_auroc"]:.3f}'
            f'\n95% CI [{lo:.2f}, {hi:.2f}]',
            transform=ax.transAxes, va='top', fontsize=9, color=INK)
    ax.set_xlabel('Donor-level AUROC (bootstrap)')
    ax.set_title(f'CP {row["cp_t"]:.1f} yr — donor-level separation',
                 fontsize=11)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

fig.tight_layout(pad=1.2)
fig.savefig(f'{OUT}/Figure_aging_pseudobulk.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/Figure_aging_pseudobulk.png', dpi=300, bbox_inches='tight')
print(f'saved {OUT}/Figure_aging_pseudobulk.pdf/.png')

print('\n' + '=' * 70)
print('SUMMARY (donor-level, one row per strong CP)')
print('=' * 70)
header = f"{'CP (yr)':>8s} {'n_pre':>6s} {'n_post':>7s} {'AUROC':>7s} {'95% CI':>12s}"
print(header)
print('-' * len(header))
for r in rows:
    print(f"{r['cp_t']:>8.1f} {r['n_pre']:>6d} {r['n_post']:>7d} "
          f"{r['donor_auroc']:>7.3f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]")
print(f'\ntotal time {time.time() - t0_all:.1f}s')
print(f'saved {OUT}/pseudobulk_cp_results.csv/.json')
