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

"""Bio-CPD v3 on aging cohort: per-individual 1000-cell subsampling, HVG top 2000."""
import os, sys, json, time, warnings, gc, subprocess
import numpy as np
import pandas as pd
import h5py
from scipy.sparse import csr_matrix
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
warnings.filterwarnings('ignore')

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                    'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})

# =============================================================================
# Config
# =============================================================================
H5AD_PATH = f'{BASE}/aging/cohort.h5ad'
OUT_DIR = f'{RESULTS}/aging'
N_PER_INDIV = 1000      # cells per individual
N_HVG = 2000             # top HVG genes
DELTA = 3.0              # AUROC window half-width (years)
N_NULL = 200             # null permutations
RANDOM_SEED = 42
rng = np.random.RandomState(RANDOM_SEED)

os.makedirs(OUT_DIR, exist_ok=True)

# =============================================================================
# Step 1: Sample cells & identify HVG genes
# =============================================================================
print("=" * 70)
print("Step 1: Sampling 1000 cells per individual & selecting HVG")
print("=" * 70)

with h5py.File(H5AD_PATH, 'r') as f:
    # --- decode sample and age ---
    sample_codes = f['obs']['sample']['codes'][:]
    sample_cats = [c.decode() if isinstance(c, bytes) else c
                   for c in f['obs']['sample']['categories'][:]]
    samples = np.array([sample_cats[c] for c in sample_codes])
    ages = f['obs']['age'][:]
    n_total = len(samples)

    unique_samples = np.unique(samples)
    n_indiv = len(unique_samples)
    print(f"Total cells: {n_total}, individuals: {n_indiv}")
    print(f"Age range: {ages.min():.0f} - {ages.max():.0f}")

    # --- per-individual random sampling ---
    selected_indices = []
    individual_ages = {}
    for s in unique_samples:
        idx = np.where(samples == s)[0]
        n_sample = min(N_PER_INDIV, len(idx))
        chosen = rng.choice(idx, size=n_sample, replace=False)
        selected_indices.append(chosen)
        individual_ages[s] = ages[idx[0]]
    selected_indices = np.sort(np.concatenate(selected_indices))
    n_selected = len(selected_indices)
    print(f"Sampled cells: {n_selected}")

    # --- HVG: use precomputed highly_variable_rank ---
    hvg_rank = f['var']['highly_variable_rank'][:]
    hvg_idx = np.argsort(hvg_rank)[:N_HVG]  # indices into var (gene columns)
    hvg_idx = np.sort(hvg_idx)
    print(f"HVG genes: {N_HVG} (precomputed ranks)")

    # --- Build sparse matrix: batch-read X rows, filter to HVG ---
    print("Building expression matrix for sampled cells...")
    indptr_full = f['X']['indptr'][:]
    t0 = time.time()

    rows_list = []
    data_list = []
    idx_list = []
    row_ptr = [0]

    # Process selected indices in batches aligned with source chunks
    CHUNK = 100000
    for chunk_start in range(0, n_total, CHUNK):
        chunk_end = min(chunk_start + CHUNK, n_total)
        mask = (selected_indices >= chunk_start) & (selected_indices < chunk_end)
        if not mask.any():
            continue
        chunk_sel = selected_indices[mask]

        d_start = indptr_full[chunk_start]
        d_end = indptr_full[chunk_end]
        chunk_data = f['X']['data'][d_start:d_end]
        chunk_indices = f['X']['indices'][d_start:d_end]
        chunk_indptr_local = indptr_full[chunk_start:chunk_end+1] - d_start

        # Build a lookup: global gene idx -> local HVG column idx
        gene_to_hvg = np.full(f['var']['_index'].shape[0], -1, dtype=int)
        gene_to_hvg[hvg_idx] = np.arange(N_HVG)

        for gi in chunk_sel:
            li = gi - chunk_start
            rs = chunk_indptr_local[li]
            re = chunk_indptr_local[li + 1]
            r_data = chunk_data[rs:re]
            r_indices = chunk_indices[rs:re]
            # Filter to HVG
            hvg_col = gene_to_hvg[r_indices]
            keep = hvg_col >= 0
            if keep.any():
                data_list.append(r_data[keep])
                idx_list.append(hvg_col[keep])
            row_ptr.append(row_ptr[-1] + keep.sum())

    X_all = csr_matrix(
        (np.concatenate(data_list) if data_list else np.array([]),
         np.concatenate(idx_list) if idx_list else np.array([]),
         row_ptr),
        shape=(n_selected, N_HVG), dtype=np.float32)
    print(f"  X shape: {X_all.shape}, nnz: {X_all.nnz}, time: {time.time()-t0:.1f}s")

    # --- Build age vector for selected cells ---
    ages_selected = ages[selected_indices]

    # --- Gene names ---
    gene_names = np.array([g.decode() if isinstance(g, bytes) else g
                           for g in f['var']['_index'][:]])
    hvg_names = gene_names[hvg_idx]

print(f"Age distribution in sampled cells: min={ages_selected.min():.0f}, "
      f"max={ages_selected.max():.0f}, median={np.median(ages_selected):.0f}")

# =============================================================================
# Step 2: Bio-CPD v3 pipeline
# =============================================================================
print("\n" + "=" * 70)
print("Step 2: Bio-CPD v3")
print("=" * 70)

import biocpd as biocpd
from biocpd.analysis import sliding_window_scan, compute_combined_score, find_cliff_peaks
from biocpd.extract_cell import extract_cliff_cells
import anndata

# Build AnnData
gene_names_full = [f"gene_{i}" for i in range(N_HVG)]
adata = anndata.AnnData(X_all, var=pd.DataFrame(index=hvg_names))
adata.obs['Pseudotime'] = ages_selected

print(f"Cells: {adata.n_obs}, Genes (HVG): {adata.n_vars}")
total_span = ages_selected.max() - ages_selected.min()
print(f"Age range: [{ages_selected.min():.0f}, {ages_selected.max():.0f}], span={total_span:.1f}")

# Run Bio-CPD v3
t0 = time.time()
peak_report = biocpd.bio_cpd_pipeline(
    adata, time_col='Pseudotime',
    feature_type='raw',
    step_ratio=0.02, safe_margin_ratio=0.02, min_cells_ratio=0.025,
    prominence=0.15, distance=5,
    save_dir=OUT_DIR,
    random_seed=RANDOM_SEED,
    do_plot=True,
    save_plot=f'{OUT_DIR}/BioCPD_v3_cliff.pdf',
)
elapsed = time.time() - t0
print(f"Bio-CPD v3 completed in {elapsed:.1f}s")

# Free AnnData (biocpd may have created internal dense copies)
del adata
gc.collect()

# =============================================================================
# Step 3: AUROC computation (shared function)
# =============================================================================
print("\n" + "=" * 70)
print("Step 3: AUROC computation")
print("=" * 70)

N_DELTA = DELTA
N_NULL_PER_CP = N_NULL

def compute_auroc(X, pseudotime, cp_t, delta, n_null):
    """Compute AUROC for a cliff point at cp_t.

    window: [cp_t - delta, cp_t] vs (cp_t, cp_t + delta]
    null: 200 random positions, excluding [cp_t - 4*delta, cp_t + 4*delta]
    """
    t = np.asarray(pseudotime).flatten()
    pre_mask = (t >= cp_t - delta) & (t <= cp_t)
    post_mask = (t > cp_t) & (t <= cp_t + delta)

    if pre_mask.sum() < 10 or post_mask.sum() < 10:
        return None

    X_pre = X[pre_mask]
    X_post = X[post_mask]
    n_pre = X_pre.shape[0]
    n_post = X_post.shape[0]

    X_both = np.vstack([X_pre, X_post])
    y_both = np.array([0] * n_pre + [1] * n_post)

    if len(np.unique(y_both)) < 2:
        return None

    # Real AUROC
    clf = LogisticRegression(penalty='l2', C=1.0, max_iter=500, solver='lbfgs', random_state=RANDOM_SEED)
    try:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        scores = cross_val_score(clf, X_both, y_both, cv=cv, scoring='roc_auc')
        real_auroc = float(scores.mean())
    except Exception:
        return None

    # Null distribution
    null_aurocs = []
    exclusion_zone = 4 * delta
    t_min = t.min() + delta
    t_max = t.max() - delta
    attempts = 0
    while len(null_aurocs) < n_null and attempts < n_null * 10:
        t_null = rng.uniform(t_min, t_max)
        if abs(t_null - cp_t) < exclusion_zone:
            attempts += 1
            continue
        pre_m = (t >= t_null - delta) & (t <= t_null)
        post_m = (t > t_null) & (t <= t_null + delta)
        if pre_m.sum() < 10 or post_m.sum() < 10:
            attempts += 1
            continue
        X_n = np.vstack([X[pre_m], X[post_m]])
        y_n = np.array([0] * pre_m.sum() + [1] * post_m.sum())
        try:
            s = cross_val_score(clf, X_n, y_n, cv=cv, scoring='roc_auc')
            null_aurocs.append(float(s.mean()))
        except Exception:
            pass
        attempts += 1

    if len(null_aurocs) < 10:
        return None

    null_aurocs = np.array(null_aurocs)
    null_mean = float(null_aurocs.mean())
    null_std = float(null_aurocs.std())
    p_value = float((null_aurocs >= real_auroc).mean())
    if p_value < 1e-10:
        p_value = 0.0

    if real_auroc < 0.6:
        grade = 'noise'
    elif real_auroc < 0.7:
        grade = 'weak'
    elif real_auroc < 0.8:
        grade = 'moderate'
    else:
        grade = 'strong'

    return {'pseudotime': float(cp_t), 'auroc': real_auroc,
            'n_pre': int(pre_mask.sum()), 'n_post': int(post_mask.sum()),
            'null_mean': null_mean, 'null_std': null_std,
            'p_value': p_value, 'grade': grade}


def compute_all_aurocs(X, pseudotime, peak_df, method_name, dataset_name, delta=N_DELTA, n_null=N_NULL_PER_CP):
    """Compute AUROC for all peaks, return JSON-compatible result dict."""
    auroc_results = []
    if peak_df is not None and not peak_df.empty:
        peak_vals = peak_df['t'].values
    else:
        peak_vals = np.array([])

    for i, cp_t in enumerate(peak_vals):
        r = compute_auroc(X, pseudotime, float(cp_t), delta, n_null)
        if r is not None:
            r['rank'] = i + 1
            auroc_results.append(r)
        else:
            auroc_results.append({'rank': i + 1, 'pseudotime': float(cp_t),
                                  'auroc': 0.5, 'p_value': 1.0, 'grade': 'N/A'})

    overall = float(np.mean([r['auroc'] for r in auroc_results])) if auroc_results else 0.5

    return {'method_id': method_name, 'dataset': dataset_name,
            'n_cliff_points': len(auroc_results), 'auroc_results': auroc_results,
            'overall_auroc': overall, 'elapsed_s': 0.0}

# Use dense array for AUROC (LogisticRegression needs dense)
X_dense = X_all.toarray().astype(np.float32)
del X_all
gc.collect()
print(f"X_dense: {X_dense.shape}, dtype={X_dense.dtype}, memory={X_dense.nbytes/1e9:.2f} GB")
pseudotime_arr = ages_selected.copy()

# Save intermediates to avoid re-loading 6.5M cells
np.save(f'{OUT_DIR}/X_dense.npy', X_dense)
np.save(f'{OUT_DIR}/pseudotime.npy', pseudotime_arr)

# Bio-CPD v3 AUROC
res_v3 = compute_all_aurocs(X_dense, pseudotime_arr, peak_report, 'BioCPD_v3', 'aging')
with open(f'{OUT_DIR}/BioCPD_v3.json', 'w') as fj:
    json.dump(res_v3, fj, indent=2)
print(f"Bio-CPD v3: {res_v3['n_cliff_points']} CPs, Overall AUROC={res_v3['overall_auroc']:.4f}")

print("\n" + "=" * 70)
print("AGING CELL-LEVEL ANALYSIS COMPLETE")
print("=" * 70)
print(f"Results saved to: {OUT_DIR}")
print("  BioCPD_v3.json, BioCPD_v3_cliff.pdf, X_dense.npy, pseudotime.npy")
