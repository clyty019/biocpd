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

# =============================================================================
# Step 4: Comparison Methods (BCP, WBS, ECP, Rbeast, Random Baseline)
# =============================================================================
print("\n" + "=" * 70)
print("Step 4: Comparison Methods")
print("=" * 70)

# 1D signal: bin cells by age, take mean expression of all HVG genes
n_bins = 100
bins = np.linspace(pseudotime_arr.min(), pseudotime_arr.max(), n_bins + 1)
bin_means = np.zeros((n_bins, X_dense.shape[1]))
for i in range(n_bins):
    mask = (pseudotime_arr >= bins[i]) & (pseudotime_arr < bins[i + 1])
    bin_means[i] = X_dense[mask].mean(axis=0) if mask.any() else (bin_means[i-1] if i > 0 else 0)
signal_1d = bin_means.mean(axis=1)
bin_centers = (bins[:-1] + bins[1:]) / 2

signal_df = pd.DataFrame({'t': bin_centers, 'signal': signal_1d})
signal_df.to_csv(f'{OUT_DIR}/signal_1d.csv', index=False)

# Run R methods via subprocess, output JSON
r_script = f'''
suppressMessages({{
  library(bcp); library(ecp); library(wbs); library(Rbeast)
}})

signal <- read.csv("{OUT_DIR}/signal_1d.csv")
x <- signal$signal
t_vals <- signal$t

results <- list()

# BCP
tryCatch({{
  bcp_res <- bcp(x)
  bcp_cp <- which(bcp_res$posterior.prob > 0.5)
  results$BCP <- if(length(bcp_cp) > 0) as.list(t_vals[bcp_cp]) else list()
}}, error=function(e){{ results$BCP <- list(); cat("BCP error:", e$message, "\\n") }})

# WBS
tryCatch({{
  wbs_res <- wbs(x)
  wbs_cp <- changepoints(wbs_res)
  results$WBS <- if(length(wbs_cp) > 0) as.list(t_vals[wbs_cp]) else list()
}}, error=function(e){{ results$WBS <- list(); cat("WBS error:", e$message, "\\n") }})

# ECP
tryCatch({{
  ecp_res <- e.divisive(matrix(x, ncol=1), k=1)
  ecp_cp <- ecp_res$estimates[-c(1,length(ecp_res$estimates))]
  results$ECP <- if(length(ecp_cp) > 0) as.list(t_vals[ecp_cp]) else list()
}}, error=function(e){{ results$ECP <- list(); cat("ECP error:", e$message, "\\n") }})

# Rbeast
tryCatch({{
  beast_res <- beast(x, season="none", quiet=TRUE)
  beast_cp <- which(beast_res$trend$cpOccPr > 0.5)
  results$Rbeast <- if(length(beast_cp) > 0) as.list(t_vals[beast_cp]) else list()
}}, error=function(e){{ results$Rbeast <- list(); cat("Rbeast error:", e$message, "\\n") }})

# Write JSON
library(jsonlite)
write_json(results, "{OUT_DIR}/r_cp_results.json", auto_unbox=FALSE)

# Print summary
for (name in names(results)) {{
  cps <- unlist(results[[name]])
  cat(sprintf("%s: %d CPs\\n", name, length(cps)))
  if (length(cps) > 0) cat(paste("  t =", round(cps, 3), "\\n"))
}}
'''

with open(f'{OUT_DIR}/run_cp.R', 'w') as fr:
    fr.write(r_script)

import subprocess
rc = subprocess.run(['Rscript', f'{OUT_DIR}/run_cp.R'], capture_output=True, text=True, timeout=300)
print(rc.stdout.strip())
if rc.stderr:
    print("R stderr:", rc.stderr[:800])

# Read R results from JSON and compute AUROC
if os.path.exists(f'{OUT_DIR}/r_cp_results.json'):
    with open(f'{OUT_DIR}/r_cp_results.json') as fj:
        r_results = json.load(fj)

    for method_id in ['BCP', 'WBS', 'ECP', 'Rbeast']:
        cp_values = r_results.get(method_id, [])
        if not cp_values:
            res = {'method_id': method_id, 'dataset': 'aging', 'n_cliff_points': 0,
                   'auroc_results': [], 'overall_auroc': 0.5}
        else:
            peak_df = pd.DataFrame({'t': [float(v) for v in cp_values],
                                    'CPI': [1.0] * len(cp_values)})
            res = compute_all_aurocs(X_dense, pseudotime_arr, peak_df, method_id, 'aging')
        with open(f'{OUT_DIR}/{method_id}.json', 'w') as fj2:
            json.dump(res, fj2, indent=2)
        print(f"{method_id}: {res['n_cliff_points']} CPs, Overall AUROC={res['overall_auroc']:.4f}")
else:
    print("WARNING: R comparison results not found. Creating placeholders.")
    for method_id in ['BCP', 'WBS', 'ECP', 'Rbeast']:
        res = {'method_id': method_id, 'dataset': 'aging', 'n_cliff_points': 0,
               'auroc_results': [], 'overall_auroc': 0.5}
        with open(f'{OUT_DIR}/{method_id}.json', 'w') as fj:
            json.dump(res, fj, indent=2)

# Random Baseline
print("Computing Random Baseline...")
n_random_trials = 10
random_aurocs = []
t_min_r = pseudotime_arr.min() + DELTA
t_max_r = pseudotime_arr.max() - DELTA
for trial in range(n_random_trials):
    t_rand = rng.uniform(t_min_r, t_max_r)
    r = compute_auroc(X_dense, pseudotime_arr, float(t_rand), DELTA, N_NULL)
    if r is not None:
        random_aurocs.append(r['auroc'])
overall_random = float(np.mean(random_aurocs)) if random_aurocs else 0.5

res_random = {'method_id': 'Random Baseline', 'dataset': 'aging',
              'n_cliff_points': 0, 'auroc_results': [], 'overall_auroc': overall_random}
with open(f'{OUT_DIR}/Random_Baseline.json', 'w') as fj:
    json.dump(res_random, fj, indent=2)
print(f"Random Baseline: Overall AUROC={overall_random:.4f}")

# =============================================================================
# Step 5: Ablation
# =============================================================================
print("\n" + "=" * 70)
print("Step 5: Ablation")
print("=" * 70)

# Reuse already-computed BioCPD_v3 (Raw HVG, BD+WD entropy)
# AB-F1: PCA top 50
print("\n--- AB-F1: PCA top 50 ---")
from sklearn.decomposition import PCA
pca = PCA(n_components=50, random_state=RANDOM_SEED)
X_pca = pca.fit_transform(X_dense)
print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")

df_pca = sliding_window_scan(X_pca, pseudotime_arr, step_ratio=0.02,
                              safe_margin_ratio=0.02, min_cells_ratio=0.025,
                              random_state=RANDOM_SEED)
df_pca, _, _ = compute_combined_score(df_pca)
peaks_pca = find_cliff_peaks(df_pca, prominence=0.15, distance=5)

# Need custom metric extraction for PCA features (no BD/WD entropy, use BD+WD directly)
# The sliding_window_scan already computes BD and WD
# We need to compute combined score and peaks
# compute_combined_score uses the df_res columns ['bhatt', 'wass']
# So this should work directly

res_f1 = compute_all_aurocs(X_dense, pseudotime_arr, peaks_pca, 'AB-F1', 'aging')
with open(f'{OUT_DIR}/AB-F1.json', 'w') as fj:
    json.dump(res_f1, fj, indent=2)
print(f"AB-F1 (PCA): {res_f1['n_cliff_points']} CPs, Overall AUROC={res_f1['overall_auroc']:.4f}")

# AB-F2 (1D ResNet) skipped for the aging cohort (see README).

# AB-M1: BD only
print("\n--- AB-M1: BD only ---")
from biocpd.analysis import compute_combined_score as ccs
df_m1 = sliding_window_scan(X_dense, pseudotime_arr, step_ratio=0.02,
                             safe_margin_ratio=0.02, min_cells_ratio=0.025,
                             random_state=RANDOM_SEED)

# Custom: BD only combined score
def compute_bd_only(df_res):
    """Compute CPI using only Bhattacharyya distance, no smoothing."""
    scores = df_res['bhatt'].values.copy()
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    df_res = df_res.copy()
    df_res['combined_score_raw'] = scores
    df_res['combined_score_smooth'] = scores
    return df_res, scores.reshape(-1, 1), np.array([1.0])

df_m1, _, _ = compute_bd_only(df_m1)
peaks_m1 = find_cliff_peaks(df_m1, prominence=0.15, distance=5)
res_m1 = compute_all_aurocs(X_dense, pseudotime_arr, peaks_m1, 'AB-M1', 'aging')
with open(f'{OUT_DIR}/AB-M1.json', 'w') as fj:
    json.dump(res_m1, fj, indent=2)
print(f"AB-M1 (BD only): {res_m1['n_cliff_points']} CPs, Overall AUROC={res_m1['overall_auroc']:.4f}")

# AB-M2: WD only
print("\n--- AB-M2: WD only ---")
df_m2 = sliding_window_scan(X_dense, pseudotime_arr, step_ratio=0.02,
                             safe_margin_ratio=0.02, min_cells_ratio=0.025,
                             random_state=RANDOM_SEED)

def compute_wd_only(df_res):
    scores = df_res['wass'].values.copy()
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    df_res = df_res.copy()
    df_res['combined_score_raw'] = scores
    df_res['combined_score_smooth'] = scores
    return df_res, scores.reshape(-1, 1), np.array([1.0])

df_m2, _, _ = compute_wd_only(df_m2)
peaks_m2 = find_cliff_peaks(df_m2, prominence=0.15, distance=5)
res_m2 = compute_all_aurocs(X_dense, pseudotime_arr, peaks_m2, 'AB-M2', 'aging')
with open(f'{OUT_DIR}/AB-M2.json', 'w') as fj:
    json.dump(res_m2, fj, indent=2)
print(f"AB-M2 (WD only): {res_m2['n_cliff_points']} CPs, Overall AUROC={res_m2['overall_auroc']:.4f}")

# =============================================================================
# Step 6: Generate tables
# =============================================================================
print("\n" + "=" * 70)
print("Step 6: Tables")
print("=" * 70)

def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def extract_row(method_id, r, category, dataset):
    auroc_list = r.get('auroc_results', [])
    rank1 = auroc_list[0] if auroc_list else {}
    t_vals = [ar.get('pseudotime') for ar in auroc_list if ar.get('pseudotime') is not None]
    return {
        'method_id': method_id, 'dataset': dataset, 'method_category': category,
        'n_cliff_points': r.get('n_cliff_points', 0),
        'cp_t_min': min(t_vals) if t_vals else None,
        'cp_t_max': max(t_vals) if t_vals else None,
        'rank1_pseudotime': rank1.get('pseudotime', None),
        'rank1_auroc': rank1.get('auroc', None),
        'rank1_p': rank1.get('p_value', None),
        'rank1_grade': rank1.get('grade', 'N/A'),
        'overall_auroc': r.get('overall_auroc', None),
    }

# Part A: Method Comparison
part_a = [
    ('Bio-CPD v3', 'BioCPD_v3.json', 'Bio-CPD'),
    ('BCP', 'BCP.json', 'change_point'),
    ('WBS', 'WBS.json', 'change_point'),
    ('ECP', 'ECP.json', 'change_point'),
    ('Rbeast', 'Rbeast.json', 'change_point'),
    ('Random Baseline', 'Random_Baseline.json', 'random'),
]

print("\n--- Part A: Method Comparison ---")
comp_rows = []
for name, fname, cat in part_a:
    r = load_json(f'{OUT_DIR}/{fname}')
    if r is None:
        print(f"  WARNING: {name} not found!")
        continue
    if name == 'Random Baseline':
        row = {'method_id': name, 'dataset': 'aging', 'method_category': cat,
               'n_cliff_points': 0, 'cp_t_min': None, 'cp_t_max': None,
               'rank1_pseudotime': None, 'rank1_auroc': None,
               'rank1_p': None, 'rank1_grade': 'N/A',
               'overall_auroc': r.get('overall_auroc', 0.5)}
    else:
        row = extract_row(name, r, cat, 'aging')
    comp_rows.append(row)

comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv(f'{OUT_DIR}/table_comparison.csv', index=False)

header = f"{'Method':<20s} {'CPs':>5s} {'CP Range (age)':>22s} {'Top-1 age':>10s} {'Top-1 AUROC':>12s} {'Overall AUROC':>14s} {'Grade':>10s}"
print(header)
print("-" * len(header))
for _, row in comp_df.iterrows():
    cp = int(row['n_cliff_points']) if pd.notna(row['n_cliff_points']) else 'N/A'
    cp_range = 'N/A'
    if pd.notna(row.get('cp_t_min')) and pd.notna(row.get('cp_t_max')):
        cp_range = f"{row['cp_t_min']:.1f} – {row['cp_t_max']:.1f} yr"
    t1 = f"{row['rank1_pseudotime']:.1f}" if pd.notna(row['rank1_pseudotime']) else 'N/A'
    a1 = f"{row['rank1_auroc']:.4f}" if pd.notna(row['rank1_auroc']) else 'N/A'
    grade = row['rank1_grade'] if pd.notna(row['rank1_grade']) else 'N/A'
    oa = f"{row['overall_auroc']:.4f}" if pd.notna(row['overall_auroc']) else 'N/A'
    print(f"{row['method_id']:<20s} {str(cp):>5s} {cp_range:>22s} {t1:>10s} {a1:>12s} {oa:>14s} {grade:>10s}")

print("\n--- Detected Cliff Points ---")
for name, fname, cat in part_a:
    if name == 'Random Baseline': continue
    r = load_json(f'{OUT_DIR}/{fname}')
    if r is None: continue
    auroc_list = r.get('auroc_results', [])
    if not auroc_list:
        print(f"  {name}: 0 CPs")
        continue
    print(f"  {name} (Overall AUROC={r['overall_auroc']:.4f}):")
    for ar in auroc_list:
        print(f"    Rank {ar.get('rank','?')}: age={ar.get('pseudotime',0):.1f}, AUROC={ar.get('auroc',0):.4f}, p={ar.get('p_value',1):.2e}, {ar.get('grade','N/A')}")

# Part B: Ablation
print("\n--- Part B: Ablation ---")
ablation_groups = [
    ('Feature', [
        ('BioCPD_v3', 'Raw HVG (default)'),
        ('AB-F1', 'PCA top 50'),
        ('AB-F2', '1D ResNet'),
    ]),
    ('Metric', [
        ('BioCPD_v3', 'BD+WD entropy (default)'),
        ('AB-M1', 'BD only'),
        ('AB-M2', 'WD only'),
    ]),
]

abl_rows = []
for group, items in ablation_groups:
    print(f"\n  [{group}]")
    print(f"  {'Condition':<30s} {'CPs':>5s} {'Top-1 AUROC':>12s} {'Overall AUROC':>14s} {'Grade':>10s}")
    print(f"  {'-'*28}  {'-'*5}  {'-'*12}  {'-'*14}  {'-'*10}")
    for ab_id, short_name in items:
        r = load_json(f'{OUT_DIR}/{ab_id}.json')
        if r is None:
            print(f"  {short_name:<30s}  MISSING")
            continue
        auroc_list = r.get('auroc_results', [])
        cp = r.get('n_cliff_points', 0)
        t1_auroc = f"{auroc_list[0]['auroc']:.4f}" if auroc_list else 'N/A'
        grade = auroc_list[0]['grade'] if auroc_list else 'N/A'
        oa = r.get('overall_auroc', 0.5)
        print(f"  {short_name:<30s} {cp:>5d}  {t1_auroc:>12s}  {oa:.4f}  {grade:>10s}")

        row = extract_row(ab_id, r, 'ablation', 'aging')
        row['ablation_group'] = group
        row['short_name'] = short_name
        abl_rows.append(row)

abl_df = pd.DataFrame(abl_rows)
abl_df.to_csv(f'{OUT_DIR}/table_ablation.csv', index=False)

# Summary
all_rows = comp_rows + abl_rows
summary_df = pd.DataFrame(all_rows)
summary_df = summary_df.drop_duplicates(subset=['method_id'], keep='first')
summary_df.to_csv(f'{OUT_DIR}/phase3_summary.csv', index=False)
print(f"\n  phase3_summary.csv: {len(summary_df)} entries")

print("\n" + "=" * 70)
print("AGING ANALYSIS COMPLETE")
print("=" * 70)
print(f"Results saved to: {OUT_DIR}")
print(f"  BioCPD_v3_cliff.pdf (300dpi)")
print(f"  table_comparison.csv, table_ablation.csv, phase3_summary.csv")
