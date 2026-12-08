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

"""Mean Vector Distance (MVD) sliding-window baseline for 5 datasets.

For each sliding window position:
  - Extract pre-window and post-window cells
  - Compute D_mean(t) = ||μ_pre(t) - μ_post(t)||₂
  - Detect peaks in distance curve as cliff points
  - Evaluate each CP with standard AUROC framework
"""
import os, sys, json, warnings, time, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.signal import find_peaks
import scanpy as sc

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

try:
    import threadpoolctl
    threadpoolctl.threadpool_limits(limits=1, user_api='blas')
except ImportError:
    pass

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

BASE_RESULTS = f'{RESULTS}'

# =============================================================================
# Dataset configs
# =============================================================================
DATASETS = {
    'simulated': {
        'type': 'precomputed',
        'X_path': f'{BASE_RESULTS}/simulated/X_hvg.npy',
        'pseudo_path': f'{BASE_RESULTS}/simulated/pseudotime_sim.npy',
        'delta': 3.0,
    },
    'periodontitis': {
        'type': 'h5ad',
        'h5ad': f'{BASE}/periodontitis/expression.h5ad',
        'pseudo_csv': f'{BASE}/periodontitis/pseudotime.csv',
        'delta_ratio': 0.10,
    },
    'dfu': {
        'type': 'h5ad',
        'h5ad': f'{BASE}/dfu/expression.h5ad',
        'pseudo_csv': f'{BASE}/dfu/pseudotime.csv',
        'delta_ratio': 0.10,
    },
    'crc': {
        'type': 'h5ad',
        'h5ad': f'{BASE}/crc/expression.h5ad',
        'pseudo_csv': f'{BASE}/crc/pseudotime.csv',
        'delta_ratio': 0.10,
    },
    'gc': {
        'type': 'h5ad',
        'h5ad': f'{BASE}/gastric/expression.h5ad',
        'pseudo_csv': f'{BASE}/gastric/pseudotime.csv',
        'delta_ratio': 0.10,
    },
}

# =============================================================================
# Mean Vector Distance
# =============================================================================
def mean_vector_distance(X_pre, X_post):
    """D_mean = ||μ_pre - μ_post||₂"""
    mu_pre = X_pre.mean(axis=0)
    mu_post = X_post.mean(axis=0)
    return float(np.linalg.norm(mu_pre - mu_post))


# =============================================================================
# Sliding window MVD scan
# =============================================================================
def sliding_mvd_scan(X, pseudotime, delta, step_ratio=0.02, safe_margin_ratio=0.02,
                     min_cells_ratio=0.025):
    t_arr = np.asarray(pseudotime).flatten()
    t_min, t_max = t_arr.min(), t_arr.max()
    n_total = len(t_arr)

    n_pcs = min(50, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=n_pcs, random_state=SEED)
    X_pca = pca.fit_transform(X)

    step = max(1, int(n_total * step_ratio))
    margin = int(n_total * safe_margin_ratio)
    min_cells = max(10, int(n_total * min_cells_ratio))

    sorted_idx = np.argsort(t_arr)
    t_sorted = t_arr[sorted_idx]
    X_sorted = X_pca[sorted_idx]

    results = []
    for i in range(margin, n_total - margin, step):
        t_center = t_sorted[i]

        pre_mask = (t_sorted >= t_center - delta) & (t_sorted <= t_center)
        post_mask = (t_sorted > t_center) & (t_sorted <= t_center + delta)

        if pre_mask.sum() < min_cells or post_mask.sum() < min_cells:
            continue

        X_pre = X_sorted[pre_mask]
        X_post = X_sorted[post_mask]

        d = mean_vector_distance(X_pre, X_post)
        results.append({'t': t_center, 'dist': d,
                        'n_pre': int(pre_mask.sum()), 'n_post': int(post_mask.sum())})

    return pd.DataFrame(results)


# =============================================================================
# AUROC computation
# =============================================================================
def compute_auroc(X, pseudotime, cliff_t, delta, n_null=50):
    t = np.asarray(pseudotime).flatten()
    pre_mask = (t >= cliff_t - delta) & (t <= cliff_t)
    post_mask = (t > cliff_t) & (t <= cliff_t + delta)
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
    auroc = float(scores.mean())

    null_aurocs = []
    vmin, vmax = t.min() + delta, t.max() - delta
    for _ in range(n_null):
        rand_t = np.random.uniform(vmin, vmax)
        if abs(rand_t - cliff_t) < 4 * delta:
            continue
        pre_m = (t >= rand_t - delta) & (t <= rand_t)
        post_m = (t > rand_t) & (t <= rand_t + delta)
        if pre_m.sum() < 10 or post_m.sum() < 10:
            continue
        X_null = np.vstack([X[pre_m], X[post_m]])
        y_null = np.hstack([np.zeros(pre_m.sum()), np.ones(post_m.sum())])
        if len(np.unique(y_null)) < 2:
            continue
        n_tot = len(y_null)
        n_train = int(n_tot * 0.8)
        n_test = n_tot - n_train
        if n_test < 2:
            continue
        idx = np.arange(n_tot)
        np.random.shuffle(idx)
        train_idx, test_idx = idx[:n_train], idx[n_train:]
        clf_null = LogisticRegression(penalty='l2', C=1.0, max_iter=200, random_state=SEED, solver='lbfgs')
        clf_null.fit(X_null[train_idx], y_null[train_idx])
        y_pred = clf_null.predict_proba(X_null[test_idx])[:, 1]
        null_aurocs.append(float(roc_auc_score(y_null[test_idx], y_pred)))

    null_aurocs = np.array(null_aurocs)
    p_value = float((null_aurocs >= auroc).mean()) if len(null_aurocs) > 0 else 1.0
    grade = 'noise'
    if auroc >= 0.8: grade = 'strong'
    elif auroc >= 0.7: grade = 'moderate'
    elif auroc >= 0.6: grade = 'weak'

    return {'pseudotime': float(cliff_t), 'n_pre': int(n_pre), 'n_post': int(n_post),
            'auroc': auroc, 'null_mean': float(null_aurocs.mean()) if len(null_aurocs) > 0 else 0.5,
            'null_sd': float(null_aurocs.std()) if len(null_aurocs) > 0 else 0.0,
            'p_value': p_value, 'grade': grade}


# =============================================================================
# Load data helpers
# =============================================================================
def load_dataset(name, cfg):
    out_dir = f'{BASE_RESULTS}/{name}'
    if cfg['type'] == 'precomputed':
        X = np.load(cfg['X_path'])
        pseudotime = np.load(cfg['pseudo_path'])
        delta = cfg['delta']
        return out_dir, X, pseudotime, delta, X

    adata = sc.read_h5ad(cfg['h5ad'])
    meta = pd.read_csv(cfg['pseudo_csv'], index_col=0)
    pseudotime = meta['Pseudotime'].loc[adata.obs_names].values.astype(np.float64)
    X_raw = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.array(adata.X)
    gene_vars = np.var(X_raw, axis=0)
    top_hvg_idx = np.argsort(gene_vars)[-2000:]
    X_hvg = X_raw[:, top_hvg_idx]
    delta = (pseudotime.max() - pseudotime.min()) * cfg['delta_ratio']
    return out_dir, X_hvg, pseudotime, delta, X_hvg


# =============================================================================
# Main
# =============================================================================
all_rows = []

for ds_name, cfg in DATASETS.items():
    print(f"\n{'='*60}")
    print(f"Mean Vector Distance: {ds_name}")
    print(f"{'='*60}")

    out_dir, X_hvg, pseudotime, delta, X_auroc = load_dataset(ds_name, cfg)
    print(f"  Cells: {len(pseudotime)}, Genes: {X_hvg.shape[1]}, delta={delta:.3f}")

    # Step 1: Sliding window MVD scan
    print("  Running sliding-window MVD scan...")
    t_start = time.time()
    df_dist = sliding_mvd_scan(X_hvg, pseudotime, delta)
    print(f"  MVD scan done in {time.time() - t_start:.1f}s, {len(df_dist)} windows")

    if len(df_dist) == 0:
        print("  No valid windows!")
        result = {'method_id': 'MeanVectorDist', 'dataset': ds_name,
                  'n_cliff_points': 0, 'auroc_results': [], 'overall_auroc': 0.5}
        save_path = f'{out_dir}/MeanVectorDist.json'
        with open(save_path, 'w') as f:
            json.dump(result, f, indent=2)
        continue

    # Step 2: Detect peaks
    dist_vals = df_dist['dist'].values
    dist_max = dist_vals.max()
    prominence = max(dist_max * 0.15, 1e-6)
    peaks, peak_props = find_peaks(dist_vals, prominence=prominence, distance=3)
    print(f"  Dist range: [{dist_vals.min():.4f}, {dist_max:.4f}], prominence_threshold={prominence:.4f}")

    if len(peaks) == 0:
        print("  No peaks detected!")
        result = {'method_id': 'MeanVectorDist', 'dataset': ds_name,
                  'n_cliff_points': 0, 'auroc_results': [], 'overall_auroc': 0.5}
    else:
        peak_confidences = dist_vals[peaks]
        peak_times = df_dist.iloc[peaks]['t'].values
        sort_idx = np.argsort(peak_confidences)[::-1]
        peaks_sorted = list(zip(peak_times[sort_idx], peak_confidences[sort_idx]))

        print(f"  Detected {len(peaks_sorted)} peaks")

        # Step 3: AUROC for each peak
        auroc_results = []
        for rank, (cp_t, dist_val) in enumerate(peaks_sorted):
            t_peval = time.time()
            r = compute_auroc(X_auroc, pseudotime, cp_t, delta)
            elapsed = time.time() - t_peval
            if r is not None:
                auroc_results.append({**r, 'rank': rank + 1, 'mvd_statistic': float(dist_val)})
                print(f"    Rank {rank+1}: t={cp_t:.3f}, D_mean={dist_val:.4f}, AUROC={r['auroc']:.4f}, {r['grade']} ({elapsed:.1f}s)")
                sys.stdout.flush()

        overall = float(np.mean([ar['auroc'] for ar in auroc_results])) if auroc_results else 0.5
        result = {
            'method_id': 'MeanVectorDist', 'dataset': ds_name,
            'n_cliff_points': len(auroc_results),
            'auroc_results': auroc_results,
            'overall_auroc': overall,
        }
        print(f"  Overall AUROC: {overall:.4f}")

    save_path = f'{out_dir}/MeanVectorDist.json'
    with open(save_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)

    all_rows.append({
        'dataset': ds_name,
        'method': 'MeanVectorDist',
        'n_cps': result['n_cliff_points'],
        'overall_auroc': result['overall_auroc'],
        'rank1_auroc': result['auroc_results'][0]['auroc'] if result['auroc_results'] else None,
        'rank1_grade': result['auroc_results'][0]['grade'] if result['auroc_results'] else 'N/A',
        'top1_pseudotime': result['auroc_results'][0]['pseudotime'] if result['auroc_results'] else None,
    })

# =============================================================================
# Update unified comparison CSV
# =============================================================================
print(f"\n{'='*60}")
print("SUMMARY: Mean Vector Distance")
print(f"{'='*60}")

# Read existing table
existing_path = f'{BASE_RESULTS}/../table_all5_methods_comparison.csv'
existing_df = pd.read_csv(existing_path)

# Append MVD rows
mvd_rows = []
for row in all_rows:
    mvd_rows.append({
        'Dataset': row['dataset'],
        'Method': 'MeanVectorDist',
        'N_CPs': row['n_cps'],
        'Top1_Pseudotime': row['top1_pseudotime'] if row['n_cps'] > 0 else '',
        'Top1_AUROC': row['rank1_auroc'] if row['n_cps'] > 0 else '',
        'Top1_Grade': row['rank1_grade'] if row['n_cps'] > 0 else 'N/A',
        'Overall_AUROC': f"{row['overall_auroc']:.4f}",
    })

updated_df = pd.concat([existing_df, pd.DataFrame(mvd_rows)], ignore_index=True)
updated_path = f'{BASE_RESULTS}/../table_all6_methods_comparison.csv'
updated_df.to_csv(updated_path, index=False)
print(f"Updated table saved to: {updated_path}")

# Print summary
for row in all_rows:
    print(f"  {row['dataset']:<16s} CPs={row['n_cps']:>2d}  Overall AUROC={row['overall_auroc']:.4f}  Top1 AUROC={row['rank1_auroc']}")

print("\nDone. MeanVectorDist.json saved for each dataset.")
