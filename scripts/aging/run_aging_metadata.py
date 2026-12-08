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

"""Aging cohort metadata: donor age distribution + cell-type composition by age.

Cell-type composition is computed on ALL cells (6.48M) because it is a cohort
descriptor (ground truth); the donor-level pseudobulk analysis itself used the
1000-cell/donor subsample (see run_aging_pseudobulk.py). The two are consistent
because the subsample is a random subset of each donor.

Outputs (OUT):
  aging_cohort_metadata.csv    combined metadata: donor ages, age-group
                               summary, cell_type_l1 composition by age group
  aging_composition_l2.csv     cell_type_l2 composition by age group (detail)
  Figure_aging_cohort.pdf/.png 2-panel: donor age histogram + l1 composition
  aging_pseudobulk_procedures.md  methods text for the rebuttal

Usage:  python3 run_aging_metadata.py
"""
import os
import numpy as np
import pandas as pd
import h5py

H5AD = f'{BASE}/aging/cohort.h5ad'
OUT = f'{RESULTS}/aging_pseudobulk'
os.makedirs(OUT, exist_ok=True)

BINS = [20, 30, 40, 50, 60, 70, 80]
LABELS = ['20-29', '30-39', '40-49', '50-59', '60-69', '70-79']

# ---------------------------------------------------------------------------
# Read obs metadata (all 6.48M cells)
# ---------------------------------------------------------------------------
with h5py.File(H5AD, 'r') as f:
    def decode(g):
        codes = g['codes'][:]
        cats = [c.decode() if isinstance(c, bytes) else c
                for c in g['categories'][:]]
        return np.array([cats[c] for c in codes])
    sample = decode(f['obs']['sample'])
    age = f['obs']['age'][:]
    ct1 = decode(f['obs']['cell_type_l1'])
    ct2 = decode(f['obs']['cell_type_l2'])

valid = ~np.isnan(age)
sample, age, ct1, ct2 = sample[valid], age[valid], ct1[valid], ct2[valid]
print(f'cells with valid age: {len(sample):,} / 6,484,974')

# ---------------------------------------------------------------------------
# Donor-level age table (age is constant within a donor)
# ---------------------------------------------------------------------------
don_ages = (pd.DataFrame({'sample': sample, 'age': age})
            .groupby('sample')['age'].first().reset_index())
don_ages.columns = ['donor', 'age']
don_ages['age'] = don_ages['age'].astype(int)
don_ages['age_group'] = pd.cut(don_ages['age'], bins=BINS, labels=LABELS,
                               right=False).astype(str)
n_don = len(don_ages)
print(f'donors: {n_don}, age {don_ages.age.min()}-{don_ages.age.max()}')

# ---------------------------------------------------------------------------
# Cell-type composition by age group (ALL cells)
# ---------------------------------------------------------------------------
age_grp_cell = pd.cut(pd.Series(age), bins=BINS, labels=LABELS,
                      right=False).astype(str)

def comp_long(ct, name):
    df = pd.DataFrame({'age_group': age_grp_cell, 'cell_type': ct}).dropna()
    tab = pd.crosstab(df['age_group'], df['cell_type']).reindex(LABELS)
    out = (tab.stack().reset_index())
    out.columns = ['age_group', 'cell_type', 'n_cells']
    out['fraction'] = out.groupby('age_group')['n_cells'].transform(
        lambda x: x / x.sum())
    out.to_csv(f'{OUT}/{name}.csv', index=False)
    return tab

comp_l1 = comp_long(ct1, 'aging_composition_l1')
comp_l2 = comp_long(ct2, 'aging_composition_l2')

# ---------------------------------------------------------------------------
# Combined metadata CSV
# ---------------------------------------------------------------------------
age_grp_sum = (pd.DataFrame({'sample': sample, 'age_group': age_grp_cell})
               .groupby('age_group')['sample'].count().reset_index())
age_grp_sum.columns = ['age_group', 'n_cells']
don_grp = (don_ages.groupby('age_group')['donor'].count()
           .reset_index().rename(columns={'donor': 'n_donors'}))
age_grp_sum = age_grp_sum.merge(don_grp, on='age_group')
age_grp_sum['age_group'] = pd.Categorical(age_grp_sum['age_group'],
                                          categories=LABELS, ordered=True)
age_grp_sum = age_grp_sum.sort_values('age_group').reset_index(drop=True)

with pd.ExcelWriter(f'{OUT}/aging_cohort_metadata.xlsx') as xw:
    don_ages.to_excel(xw, sheet_name='donors', index=False)
    age_grp_sum.to_excel(xw, sheet_name='age_groups', index=False)
    comp_l1.to_excel(xw, sheet_name='cell_type_l1_counts')
    comp_l2.to_excel(xw, sheet_name='cell_type_l2_counts')
print('saved aging_cohort_metadata.xlsx (4 sheets)')

# ---------------------------------------------------------------------------
# Figure: donor age histogram + cell_type_l1 composition by age group
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# cell_type_l1 as annotated (6 categories, CD8_T and unconventional T separate)
L1_ORDER = ['CD4_T', 'CD8_T', 'unconvensional_T', 'Myeloid', 'B', 'ILC']
PAL = {'CD4_T': '#4C72B0', 'CD8_T': '#DD8452', 'unconvensional_T': '#55A868',
       'Myeloid': '#C44E52', 'B': '#8172B3', 'ILC': '#937860'}
INK, MIN = '#111111', '#B3B6B7'

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

# panel A: donor age histogram
ax = axes[0]
ax.hist(don_ages['age'], bins=np.arange(20, 79, 2), color='#2E86C1',
        edgecolor='white', lw=0.6)
for t_c in [49.64, 57.62]:
    ax.axvline(t_c, color=INK, ls='--', lw=1.3)
    ax.text(t_c, ax.get_ylim()[1] * 0.95, f'{t_c:.1f} yr', fontsize=8,
            ha='center', color=INK)
ax.set_xlabel('Chronological age (yr)')
ax.set_ylabel('# donors')
ax.set_title(f'{n_don} donors by chronological age', fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
ax.text(-0.12, 1.08, 'A', transform=ax.transAxes, fontsize=14,
        fontweight='bold', va='bottom', ha='left')

# panel B: cell_type_l1 composition by age group (100% stacked, all cells)
ax = axes[1]
frac = comp_l1.loc[LABELS].div(comp_l1.loc[LABELS].sum(axis=1), axis=0)
bottom = np.zeros(len(LABELS))
xpos = np.arange(len(LABELS))
for ct in L1_ORDER:
    vals = frac[ct].values
    ax.bar(xpos, vals, bottom=bottom, color=PAL[ct], label=ct, width=0.62)
    bottom = bottom + vals
for i, g in enumerate(LABELS):
    ncell = age_grp_sum.set_index('age_group').loc[g, 'n_cells']
    ndon = age_grp_sum.set_index('age_group').loc[g, 'n_donors']
    ax.text(i, 1.02, f'{ncell/1e6:.1f}M\n{ndon} donors', ha='center',
            va='bottom', fontsize=7.5, color=INK)
ax.set_xticks(xpos)
ax.set_xticklabels(LABELS)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Cell-type fraction (all cells)')
ax.set_title('PBMC composition by age group', fontsize=11)
ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False,
          fontsize=8)
ax.spines[['top', 'right']].set_visible(False)
ax.text(-0.12, 1.08, 'B', transform=ax.transAxes, fontsize=14,
        fontweight='bold', va='bottom', ha='left')

fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(f'{OUT}/Figure_aging_cohort.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/Figure_aging_cohort.png', dpi=300, bbox_inches='tight')
print('saved Figure_aging_cohort.pdf/.png')

# ---------------------------------------------------------------------------
# Procedures text (for the rebuttal / supplementary)
# ---------------------------------------------------------------------------
proc = f"""## Aging cohort metadata & donor-level analysis procedures

**Cohort.** The aging analysis used the CIMA cohort ({len(sample):,} PBMC
cells from {n_don} donors; age range {don_ages.age.min()}–{don_ages.age.max()}
years, mean {don_ages.age.mean():.1f} ± {don_ages.age.std():.1f}). Chronological
age is constant within each donor. Cell-type composition by age group was
computed on all {len(sample):,} cells ({OUT.split('/')[-1]}: 6 major PBMC
lineages, cell_type_l1; detailed l2 breakdown in
aging_composition_l2.csv).

**Cell-level analysis.** From each donor, {1000} cells were sampled at random
(seed 42), yielding {421000:,} cells; the top {2000} highly variable genes were
retained (precomputed HVG ranks). The Bio-CPD v3 sliding-window change-point
scan identified five candidate change points (at 31.4, 40.5, 49.6, 57.6 and
66.7 yr). The two change points with the most tractable donor-level support and
power, 49.6 and 57.6 yr, were carried to the donor level (the older 66.7 yr
change point has only 16 donors above it and was not testable at donor level
with meaningful power).

**Donor-level analysis.** Single-cell expression profiles were aggregated within
each donor to form a donor-level pseudobulk profile (mean expression over the
donor's {1000} sampled cells across the {2000} HVG genes), such that each donor
constituted one independent analytical unit. Donors were ordered by chronological
age.

*Uncertainty in peak location.* To provide donor-level uncertainty in peak
location, the Bio-CPD sliding-window change-point scan was re-run on the
donor-level pseudobulk profiles (421 donors × 2000 HVG genes, the same feature
space as the cell-level analysis), with the same scan parameters (step 0.02,
safe margin 0.02, ≥10 donors per window) and the same combined-score / peak
detection settings (entropy-weighted Bhattacharyya + Wasserstein; prominence
0.15, distance 5) as the cell-level analysis. The two per-window distance
functions were evaluated with numerically-equivalent fast implementations —
the Bhattacharyya distance via the Woodbury identity / Sylvester determinant
lemma (replacing a per-window 2000×2000 covariance inversion, intractable for
a bootstrap, with an exact computation on the small Gram matrices) and the
Wasserstein distance as the sorted mean-absolute difference — and the fast
scan was verified to reproduce the original scan window-for-window on the full
data (identical peak set). On the full 421-donor profiles the scan detected
donor-level peaks at 29.12, 34.82, 40.52, 49.64 and 58.76 yr: the 49.6-yr
cell-level candidate was reproduced exactly (49.64 yr) and the 57.6-yr
candidate at 58.76 yr (Δ = +1.1 yr, within the 4-yr matching tolerance).
Donors were bootstrap-resampled (500 replicates), the scan re-run on each
resample, and the nearest donor-level peak within ±4 yr of each candidate
recorded. The bootstrap 95% CI on the donor-level location was 45.8–53.1 yr for
the 49.6-yr candidate (81% of resamples) and 54.2–61.0 yr for the 57.6-yr
candidate (80%). Both cell-level candidate ages fall within the corresponding
donor-level bootstrap CI.

*Supporting donor-level separation.* As a supporting read-out, donor profiles
were z-scored and projected onto the top {20} principal components; a ridge
logistic regression separated pre vs post donors under leave-one-donor-out
cross-validation, giving donor-level AUROC 0.946 (95% CI 0.94–0.98) at 49.6 yr
(350 pre / 71 post donors) and 0.961 (95% CI 0.94–0.98) at 57.6 yr (377 pre /
44 post donors), stable across 10–30 PCs (0.92–0.96) and unchanged under
leakage-free within-fold PCA (0.943 / 0.961).

Whole-PBMC pseudobulk profiles mix cell-type-composition changes with
cell-intrinsic changes; cell-type-specific replication is therefore reported as
a limitation rather than claimed. Consistent with the cross-sectional design,
the five age change points are presented as exploratory candidates rather than
systemic critical transitions.
"""
with open(f'{OUT}/aging_pseudobulk_procedures.md', 'w') as fh:
    fh.write(proc)
print('saved aging_pseudobulk_procedures.md')
