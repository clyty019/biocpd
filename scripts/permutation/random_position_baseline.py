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
from config import BASE as INPUT_ROOT, RESULTS  # noqa: E402

"""Random baseline with n=1000 trials for 5 datasets + empirical p-value.

Method per dataset:
1. Bio-CPD detects N cliff points → overall AUROC = mean across N CPs.
2. Each random trial: sample N random pseudotime positions, compute AUROC
   for each (same ±delta window, same LR classifier), take mean → 1 random mean AUROC.
3. Repeat 1000 times → background distribution of 1000 random mean AUROCs.
4. p_emp = (1 + #{random_auroc >= bio_spc_auroc}) / (1 + 1000)
5. Save histogram PDF + updated JSON per dataset.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import json, warnings, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

BASE = f'{RESULTS}'

DATASETS = {
    'simulated': {
        'type': 'precomputed',
        'X_path': f'{BASE}/simulated/X_hvg.npy',
        'pseudo_path': f'{BASE}/simulated/pseudotime_sim.npy',
        'delta': 3.0,
    },
    'periodontitis': {
        'type': 'h5ad',
        'h5ad_path': f'{INPUT_ROOT}/periodontitis/expression.h5ad',
        'pseudo_path': f'{INPUT_ROOT}/periodontitis/pseudotime.csv',
        'delta_ratio': 0.10,
    },
    'dfu': {
        'type': 'h5ad',
        'h5ad_path': f'{INPUT_ROOT}/dfu/expression.h5ad',
        'pseudo_path': f'{INPUT_ROOT}/dfu/pseudotime.csv',
        'delta_ratio': 0.10,
    },
    'crc': {
        'type': 'h5ad',
        'h5ad_path': f'{INPUT_ROOT}/crc/expression.h5ad',
        'pseudo_path': f'{INPUT_ROOT}/crc/pseudotime.csv',
        'delta_ratio': 0.10,
    },
    'gc': {
        'type': 'h5ad',
        'h5ad_path': f'{INPUT_ROOT}/gastric/expression.h5ad',
        'pseudo_path': f'{INPUT_ROOT}/gastric/pseudotime.csv',
        'delta_ratio': 0.10,
    },
}

N_TRIALS = 1000


def compute_auroc(X, pseudotime, cp_t, delta):
    t = np.asarray(pseudotime).flatten()
    pre_mask = (t >= cp_t - delta) & (t <= cp_t)
    post_mask = (t > cp_t) & (t <= cp_t + delta)
    n_pre, n_post = pre_mask.sum(), post_mask.sum()
    if n_pre < 10 or n_post < 10:
        return None
    X_real = np.vstack([X[pre_mask], X[post_mask]])
    y_real = np.hstack([np.zeros(n_pre), np.ones(n_post)])
    if len(np.unique(y_real)) < 2:
        return None
    clf = LogisticRegression(penalty='l2', C=1.0, max_iter=500, random_state=SEED, solver='lbfgs')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(clf, X_real, y_real, cv=cv, scoring='roc_auc')
    return float(scores.mean())


def load_dataset(name, cfg):
    out_dir = f'{BASE}/{name}'
    if cfg['type'] == 'precomputed':
        X = np.load(cfg['X_path'])
        pseudotime = np.load(cfg['pseudo_path'])
        delta = cfg['delta']
    else:
        adata = sc.read_h5ad(cfg['h5ad_path'])
        meta = pd.read_csv(cfg['pseudo_path'], index_col=0)
        pseudotime = meta['Pseudotime'].loc[adata.obs_names].values.astype(np.float64)
        X_raw = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.array(adata.X)
        gene_vars = np.var(X_raw, axis=0)
        top_hvg_idx = np.argsort(gene_vars)[-2000:]
        X = X_raw[:, top_hvg_idx]
        delta = (pseudotime.max() - pseudotime.min()) * cfg['delta_ratio']
    return out_dir, X, pseudotime, delta


def compute_random_baseline(X, pseudotime, delta, n_cps, n_trials=N_TRIALS):
    valid_min = pseudotime.min() + delta
    valid_max = pseudotime.max() - delta
    trial_aurocs = []

    for trial in range(n_trials):
        cp_aurocs = []
        for _ in range(n_cps):
            rand_t = np.random.uniform(valid_min, valid_max)
            r = compute_auroc(X, pseudotime, rand_t, delta)
            if r is not None:
                cp_aurocs.append(r)
        if cp_aurocs:
            trial_aurocs.append(float(np.mean(cp_aurocs)))

    trial_aurocs = np.array(trial_aurocs)
    overall = float(trial_aurocs.mean()) if len(trial_aurocs) > 0 else 0.5
    std_val = float(trial_aurocs.std()) if len(trial_aurocs) > 1 else 0.0
    return trial_aurocs, overall, std_val


def compute_single_cp_random(X, pseudotime, delta, n_trials=N_TRIALS):
    """Generate null distribution: 1000 AUROCs from single random positions."""
    valid_min = pseudotime.min() + delta
    valid_max = pseudotime.max() - delta
    trial_aurocs = []
    for _ in range(n_trials):
        rand_t = np.random.uniform(valid_min, valid_max)
        r = compute_auroc(X, pseudotime, rand_t, delta)
        if r is not None:
            trial_aurocs.append(r)
    return np.array(trial_aurocs)


def compute_p_emp(trial_aurocs, biocpd_auroc):
    """p_emp = (1 + #{random >= biocpd}) / (1 + n_trials)"""
    n_ge = (trial_aurocs >= biocpd_auroc).sum()
    p = (1 + n_ge) / (1 + len(trial_aurocs))
    return p, int(n_ge)


def plot_histogram(trial_aurocs, biocpd_auroc, p_emp, n_ge, ds_name, n_cps, out_dir, suffix=''):
    """Histogram of 1000 random AUROCs with Bio-CPD AUROC marked."""
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(trial_aurocs, bins=50, color='#A0C0E0', edgecolor='#6080A0', linewidth=0.4, alpha=0.85)
    ax.axvline(biocpd_auroc, color='#DC143C', linewidth=2.5, linestyle='--',
               label=f'Bio-CPD v3 (AUROC={biocpd_auroc:.4f})')

    n_positions = n_cps if isinstance(n_cps, int) else 1
    ax.set_xlabel(f'Random AUROC ({len(trial_aurocs)} trials, {n_positions} position{"s" if n_positions > 1 else ""})', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    ax.set_title(f'{ds_name}: Random Baseline Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9.5, loc='upper left')

    textstr = f'p_emp = {p_emp:.4f}\n{int(n_ge)} / {len(trial_aurocs)} random trials >= Bio-CPD'
    props = dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8)
    ax.text(0.98, 0.88, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right', bbox=props)

    fig.tight_layout()
    fname = f'{out_dir}/Random_Baseline_hist{suffix}.pdf'
    fig.savefig(fname, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  Histogram saved: {fname}")


# =============================================================================
# Main
# =============================================================================
summary_rows = []
summary_per_cp_rows = []

for ds_name, cfg in DATASETS.items():
    print(f"\n{'='*60}")
    print(f"Dataset: {ds_name}")
    print(f"{'='*60}")

    out_dir, X, pseudotime, delta = load_dataset(ds_name, cfg)
    print(f"  X: {X.shape}, pseudotime: [{pseudotime.min():.3f}, {pseudotime.max():.3f}], delta={delta:.3f}")

    # Bio-CPD v3 results
    biocpd_path = f'{out_dir}/BioCPD_v3.json'
    with open(biocpd_path) as f:
        biocpd_result = json.load(f)
    n_cps = biocpd_result.get('n_cliff_points', 0)
    biocpd_auroc = biocpd_result.get('overall_auroc', 0.5)
    auroc_results = biocpd_result.get('auroc_results', [])
    print(f"  Bio-CPD v3: {n_cps} CPs, Overall AUROC={biocpd_auroc:.4f}")

    # Pre-compute single-position null distribution (shared across all CPs)
    print(f"  Generating single-position null distribution ({N_TRIALS} trials)...")
    trial_single = compute_single_cp_random(X, pseudotime, delta, N_TRIALS)
    print(f"    Single-random AUROC: mean={trial_single.mean():.4f} +/- {trial_single.std():.4f}")

    # ---- Overall (mean across n_cps random positions, for backward compat) ----
    print(f"  Running {N_TRIALS} random trials (n_cps={n_cps})...")
    trial_aurocs, random_mean, random_std = compute_random_baseline(X, pseudotime, delta, n_cps)
    p_emp, n_ge = compute_p_emp(trial_aurocs, biocpd_auroc)

    print(f"  Overall: Random mean={random_mean:.4f} +/- {random_std:.4f}, p_emp={p_emp:.4f}")

    # ---- Per-cliff-point p_emp ----
    per_cp_results = []
    for i, cp in enumerate(auroc_results):
        cp_t = float(cp['pseudotime'])
        cp_auroc = float(cp['auroc'])
        cp_p_emp, cp_n_ge = compute_p_emp(trial_single, cp_auroc)
        per_cp_results.append({
            'rank': int(cp.get('rank', i + 1)),
            'pseudotime': cp_t,
            'auroc': cp_auroc,
            'p_emp': cp_p_emp,
            'n_ge': int(cp_n_ge),
            'n_trials': int(len(trial_single)),
        })
        sig = '**' if cp_p_emp < 0.01 else ('*' if cp_p_emp < 0.05 else '')
        print(f"  CP{cp.get('rank', i+1)} t={cp_t:.4f} AUROC={cp_auroc:.4f} p_emp={cp_p_emp:.4f} {sig}")
        # Per-CP histogram
        plot_histogram(trial_single, cp_auroc, cp_p_emp, cp_n_ge, ds_name, 1, out_dir,
                       suffix=f'_cp{cp.get("rank", i+1)}')

    # Save JSON (with per-CP results)
    r_random = {
        'method_id': 'Random_Baseline',
        'dataset': ds_name,
        'overall_auroc': random_mean,
        'auroc_std': random_std,
        'n_trials': N_TRIALS,
        'n_positions_per_trial': n_cps,
        'p_emp': p_emp,
        'n_ge_bio_spc': int(n_ge),
        'bio_spc_overall_auroc': biocpd_auroc,
        'trials': trial_aurocs.tolist(),
        'per_cliff_point': per_cp_results,
    }
    save_path = f'{out_dir}/Random_Baseline.json'
    with open(save_path, 'w') as f:
        json.dump(r_random, f, indent=2)
    print(f"  Saved: {save_path}")

    # Overall histogram
    plot_histogram(trial_aurocs, biocpd_auroc, p_emp, n_ge, ds_name, n_cps, out_dir)

    summary_rows.append({
        'dataset': ds_name,
        'bio_spc_n_cps': n_cps,
        'bio_spc_overall_auroc': biocpd_auroc,
        'random_mean_auroc': random_mean,
        'random_auroc_std': random_std,
        'p_emp': p_emp,
        'n_ge_bio_spc': int(n_ge),
        'n_trials': N_TRIALS,
    })
    for cp_r in per_cp_results:
        summary_per_cp_rows.append({
            'dataset': ds_name,
            **cp_r,
        })

# =============================================================================
# Summary tables
# =============================================================================
print(f"\n{'='*80}")
print("FINAL SUMMARY — Overall")
print(f"{'='*80}")

df = pd.DataFrame(summary_rows)
print(f"\n{'Dataset':<16s} {'CPs':>5s} {'BioCPD':>10s} {'Random':>10s} {'Std':>8s} {'p_emp':>8s} {'n_ge':>6s}")
print("-" * 70)
for _, row in df.iterrows():
    print(f"{row['dataset']:<16s} {row['bio_spc_n_cps']:>5d} {row['bio_spc_overall_auroc']:>10.4f} "
          f"{row['random_mean_auroc']:>10.4f} {row['random_auroc_std']:>8.4f} {row['p_emp']:>8.4f} {row['n_ge_bio_spc']:>6d}")

print(f"\n{'='*80}")
print("FINAL SUMMARY — Per Cliff Point")
print(f"{'='*80}")

df_cp = pd.DataFrame(summary_per_cp_rows)
print(f"\n{'Dataset':<16s} {'Rank':>5s} {'t':>10s} {'AUROC':>8s} {'p_emp':>8s} {'sig':>4s}")
print("-" * 60)
for _, row in df_cp.iterrows():
    sig = '**' if row['p_emp'] < 0.01 else ('*' if row['p_emp'] < 0.05 else '')
    print(f"{row['dataset']:<16s} {row['rank']:>5d} {row['pseudotime']:>10.4f} {row['auroc']:>8.4f} {row['p_emp']:>8.4f} {sig:>4s}")

summary_path = f'{BASE}/random_baseline_summary_1000.csv'
df.to_csv(summary_path, index=False)
print(f"\nOverall summary saved: {summary_path}")

per_cp_path = f'{BASE}/random_baseline_per_cp_summary_1000.csv'
df_cp.to_csv(per_cp_path, index=False)
print(f"Per-CP summary saved: {per_cp_path}")
print("\nDone.")
