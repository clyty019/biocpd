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

"""Bio-CPD v3: GC (gastric cancer) — Part A (method comparison) + Part B (ablation).
Skips AB-F2 (ResNet) per user request.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import json, warnings, time, subprocess, tempfile, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from scipy.signal import find_peaks
import anndata as ad
import biocpd as biocpd
from biocpd.analysis import sliding_window_scan

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

H5AD_PATH   = f'{BASE}/gastric/expression.h5ad'
PSEUDO_PATH = f'{BASE}/gastric/pseudotime.csv'
DATASET     = 'gc'
OUT_DIR     = f'{RESULTS}/{DATASET}'
os.makedirs(OUT_DIR, exist_ok=True)

# =============================================================================
# AUROC computation
# =============================================================================
def compute_auroc(expr_matrix, pseudotime, cliff_t, delta, n_null=200):
    pre_mask = (pseudotime >= cliff_t - delta) & (pseudotime <= cliff_t)
    post_mask = (pseudotime > cliff_t) & (pseudotime <= cliff_t + delta)
    n_pre, n_post = pre_mask.sum(), post_mask.sum()
    if n_pre < 10 or n_post < 10:
        return None
    X_real = np.vstack([expr_matrix[pre_mask], expr_matrix[post_mask]])
    y_real = np.hstack([np.zeros(n_pre), np.ones(n_post)])
    clf = LogisticRegression(penalty='l2', C=1.0, max_iter=500, random_state=SEED, solver='lbfgs')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(clf, X_real, y_real, cv=cv, scoring='roc_auc')
    auroc = float(scores.mean())

    null_aurocs = []
    vmin, vmax = pseudotime.min() + delta, pseudotime.max() - delta
    for _ in range(n_null):
        rand_t = np.random.uniform(vmin, vmax)
        if abs(rand_t - cliff_t) < 4 * delta: continue
        pre_m = (pseudotime >= rand_t - delta) & (pseudotime <= rand_t)
        post_m = (pseudotime > rand_t) & (pseudotime <= rand_t + delta)
        if pre_m.sum() < 10 or post_m.sum() < 10: continue
        X_null = np.vstack([expr_matrix[pre_m], expr_matrix[post_m]])
        y_null = np.hstack([np.zeros(pre_m.sum()), np.ones(post_m.sum())])
        n_total = len(y_null); n_train = int(n_total * 0.8); n_test = n_total - n_train
        if n_test < 2: continue
        idx = np.arange(n_total); np.random.shuffle(idx)
        train_idx, test_idx = idx[:n_train], idx[n_train:]
        clf_null = LogisticRegression(penalty='l2', C=1.0, max_iter=500, random_state=SEED, solver='lbfgs')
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

def evaluate_peaks(name, peaks, X_auroc, pseudotime, delta, n_null=200):
    if isinstance(peaks, pd.DataFrame) and not peaks.empty:
        peak_vals = peaks['t'].values
    elif isinstance(peaks, (list, np.ndarray)):
        peak_vals = np.array(peaks)
    else:
        peak_vals = np.array([])

    auroc_results = []
    for i, cp_t in enumerate(peak_vals):
        r = compute_auroc(X_auroc, pseudotime, float(cp_t), delta, n_null)
        if r is not None:
            r['rank'] = i + 1
            auroc_results.append(r)

    overall_auroc = float(np.mean([r['auroc'] for r in auroc_results])) if auroc_results else 0.5
    return {'method_id': name, 'dataset': DATASET,
            'n_cliff_points': len(auroc_results), 'auroc_results': auroc_results,
            'overall_auroc': overall_auroc}

def save_json(r, name):
    path = f'{OUT_DIR}/{name}.json'
    with open(path, 'w') as f:
        json.dump(r, f, indent=2, default=str)
    return path

# =============================================================================
# Custom pipeline components (BD+WD)
# =============================================================================
def compute_combined_custom(df_res, metric_names, weighting):
    if len(metric_names) == 1:
        scaler = MinMaxScaler()
        scores = scaler.fit_transform(df_res[metric_names].values)
        df_res['combined_score'] = scores[:, 0]
    elif weighting == 'entropy':
        scaler = MinMaxScaler()
        X = scaler.fit_transform(df_res[metric_names].values) + 1e-6
        p = X / X.sum(axis=0)
        n = X.shape[0]
        E = -np.sum(p * np.log(p), axis=0) / np.log(n) if n > 1 else np.zeros(len(metric_names))
        D = 1 - E
        weights = D / D.sum() if D.sum() > 0 else np.ones(len(metric_names)) / len(metric_names)
        norm_scores = X / X.max(axis=0)
        df_res['combined_score'] = np.dot(norm_scores, weights)
    elif weighting == 'equal':
        scaler = MinMaxScaler()
        scores = scaler.fit_transform(df_res[metric_names].values)
        w = np.ones(len(metric_names)) / len(metric_names)
        df_res['combined_score'] = np.dot(scores, w)
    return df_res

def detect_peaks_no_sg(df_res, prominence=0.15, distance=3):
    peaks, _ = find_peaks(df_res['combined_score'], prominence=prominence, distance=distance)
    peak_report = pd.DataFrame({
        't': df_res.loc[peaks, 't'].values,
        'CPI': df_res.loc[peaks, 'combined_score'].values
    }).sort_values('CPI', ascending=False)
    peak_report['Rank'] = range(1, len(peak_report) + 1)
    return peak_report

# =============================================================================
# Load data
# =============================================================================
print("=" * 60)
print(f"Loading {DATASET} data...")
print("=" * 60)

adata = ad.read_h5ad(H5AD_PATH)
pseudo_df = pd.read_csv(PSEUDO_PATH, index_col=0)
pseudotime = pseudo_df['Pseudotime'].values.astype(np.float64)

print(f"  Cells: {adata.shape[0]}, Genes: {adata.shape[1]}")
print(f"  Pseudotime range: [{pseudotime.min():.3f}, {pseudotime.max():.3f}]")

X_raw = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.array(adata.X)

# HVG top 2000
gene_vars = np.var(X_raw, axis=0)
top_hvg_idx = np.argsort(gene_vars)[-2000:]
X_hvg = X_raw[:, top_hvg_idx]
print(f"  HVG matrix: {X_hvg.shape}")

# PCA top 50
pca = PCA(n_components=50, random_state=SEED)
features_pca = pca.fit_transform(X_hvg)
print(f"  PCA features: {features_pca.shape}")

delta = (pseudotime.max() - pseudotime.min()) * 0.10
print(f"  Delta (10% range): {delta:.3f}")

ADAPTIVE_KW = {'step_ratio': 0.02, 'safe_margin_ratio': 0.02,
               'min_cells_ratio': 0.025, 'random_state': SEED}

# =============================================================================
# Part A: Method comparison
# =============================================================================
print("\n" + "=" * 60)
print("PART A: Method Comparison")
print("=" * 60)

# --- Bio-CPD v3: BD+WD entropy, raw HVG, adaptive, no SG ---
v3_path = f'{OUT_DIR}/BioCPD_v3.json'
if os.path.exists(v3_path):
    with open(v3_path) as f:
        r_v3 = json.load(f)
    print(f"\n  Bio-CPD v3: loaded existing ({r_v3['n_cliff_points']} CPs, Overall AUROC={r_v3['overall_auroc']:.4f})")
else:
    print("\n  Running Bio-CPD v3 (BD+WD entropy, raw HVG, no SG)...")
    t0 = time.time()
    adata_v3 = adata.copy()
    adata_v3.obs['Pseudotime'] = pseudotime
    pdf_path = f'{OUT_DIR}/BioCPD_v3_cliff.pdf'
    peak_v3 = biocpd.bio_cpd_pipeline(
        adata_v3, time_col='Pseudotime',
        feature_type='raw',
        prominence=0.15, distance=3,
        step_ratio=0.02, safe_margin_ratio=0.02,
        min_cells_ratio=0.025, random_seed=SEED,
        do_plot=True, save_plot=pdf_path,
        save_dir=OUT_DIR
    )
    r_v3 = evaluate_peaks('BioCPD_v3', peak_v3, X_hvg, pseudotime, delta)
    r_v3['elapsed_s'] = round(time.time() - t0, 1)
    save_json(r_v3, 'BioCPD_v3')
    for ar in r_v3['auroc_results']:
        print(f"    AUROC={ar['auroc']:.4f} | p={ar['p_value']:.2e} | {ar['grade']}")
    print(f"    {r_v3['n_cliff_points']} CPs, Overall AUROC={r_v3['overall_auroc']:.4f} ({r_v3['elapsed_s']}s)")

# --- 1D signal & bin_centers for R-based CP methods ---
print("\n  Generating 1D signal for R CP methods...")
n_bins = 100
bin_edges = np.linspace(pseudotime.min(), pseudotime.max(), n_bins + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
bin_indices = np.digitize(pseudotime, bin_edges) - 1
bin_indices = np.clip(bin_indices, 0, n_bins - 1)

signal_1d = np.array([X_hvg[bin_indices == b].mean() for b in range(n_bins)])

signal_csv = f'{OUT_DIR}/signal_1d.csv'
bin_centers_csv = f'{OUT_DIR}/bin_centers.csv'
pca_csv = f'{OUT_DIR}/X_pca_top50.csv'
pseudotime_csv = f'{OUT_DIR}/pseudotime.csv'
np.savetxt(signal_csv, signal_1d, delimiter=',')
np.savetxt(bin_centers_csv, bin_centers, delimiter=',')
np.savetxt(pca_csv, features_pca, delimiter=',')
np.savetxt(pseudotime_csv, pseudotime, delimiter=',')

# --- Run R CP methods ---
print("\n  Running R CP methods (BCP, WBS, ECP, Rbeast)...")
r_script = f'''
library(changepoint)
library(bcp)
library(ecp)
library(Rbeast)
library(wbs)

signal_1d <- scan("{signal_csv}", sep=",")
bin_centers <- scan("{bin_centers_csv}", sep=",")
X_pca <- as.matrix(read.csv("{pca_csv}", header=FALSE))
n_bins <- length(signal_1d)
pseudotime <- scan("{pseudotime_csv}", sep=",")

results <- list()

tryCatch({{
    fit_bcp <- bcp(signal_1d)
    bcp_probs <- fit_bcp$posterior.prob
    cp_idx <- which(bcp_probs > 0.5)
    cp_idx <- cp_idx[cp_idx > 1 & cp_idx < n_bins]
    if(length(cp_idx) > 0) {{
        results[["BCP"]] <- data.frame(t=bin_centers[cp_idx], confidence=bcp_probs[cp_idx])
    }} else {{
        results[["BCP"]] <- data.frame(t=numeric(), confidence=numeric())
    }}
}}, error=function(e) {{ results[["BCP"]] <<- data.frame(t=numeric(), confidence=numeric()) }})

tryCatch({{
    fit_wbs <- wbs(signal_1d)
    cp_wbs <- changepoints(fit_wbs)
    cp_wbs <- cp_wbs$cpt.th[[1]]
    cp_wbs <- cp_wbs[cp_wbs > 1 & cp_wbs < n_bins]
    if(length(cp_wbs) > 0) {{
        results[["WBS"]] <- data.frame(t=bin_centers[cp_wbs], confidence=1.0)
    }} else {{
        results[["WBS"]] <- data.frame(t=numeric(), confidence=numeric())
    }}
}}, error=function(e) {{ results[["WBS"]] <<- data.frame(t=numeric(), confidence=numeric()) }})

tryCatch({{
    set.seed(42)
    bin_labels <- cut(pseudotime, breaks=100, labels=FALSE)
    bin_pca <- t(sapply(1:100, function(b) {{
        idx <- which(bin_labels == b)
        if(length(idx) > 0) colMeans(X_pca[idx, 1:min(50, ncol(X_pca))]) else rep(0, min(50, ncol(X_pca)))
    }}))
    fit_ecp <- e.divisive(bin_pca, k=5, R=199)
    cp_ecp <- fit_ecp$estimates
    cp_ecp <- cp_ecp[cp_ecp > 1 & cp_ecp <= 100]
    if(length(cp_ecp) > 0) {{
        results[["ECP"]] <- data.frame(t=bin_centers[cp_ecp-1], confidence=1.0)
    }} else {{
        results[["ECP"]] <- data.frame(t=numeric(), confidence=numeric())
    }}
}}, error=function(e) {{ results[["ECP"]] <<- data.frame(t=numeric(), confidence=numeric()) }})

tryCatch({{
    fit_beast <- beast(signal_1d, season="none", quiet=TRUE)
    cp_prob <- fit_beast$trend$cp
    cp_idx <- which(cp_prob > 0.5)
    if(length(cp_idx) > 0) {{
        results[["Rbeast"]] <- data.frame(t=bin_centers[cp_idx], confidence=cp_prob[cp_idx])
    }} else {{
        results[["Rbeast"]] <- data.frame(t=numeric(), confidence=numeric())
    }}
}}, error=function(e) {{ results[["Rbeast"]] <<- data.frame(t=numeric(), confidence=numeric()) }})

for(nm in names(results)) {{
    write.csv(results[[nm]], file=paste0("{OUT_DIR}/", nm, "_cp.csv"), row.names=FALSE)
    cat(nm, ":", nrow(results[[nm]]), "changepoints\\n")
}}
'''

with tempfile.NamedTemporaryFile(mode='w', suffix='.R', delete=False) as f:
    f.write(r_script)
    r_tmp = f.name

try:
    result = subprocess.run(['Rscript', r_tmp], capture_output=True, text=True, timeout=600)
    print("  R output:", result.stdout)
    if result.stderr:
        print("  R stderr:", result.stderr[:500])
except Exception as e:
    print(f"  R script failed: {e}")
finally:
    os.unlink(r_tmp)

# Process R CP method results
r_methods = ['BCP', 'WBS', 'ECP', 'Rbeast']
for method in r_methods:
    cp_csv = f'{OUT_DIR}/{method}_cp.csv'
    json_path = f'{OUT_DIR}/{method}.json'

    if os.path.exists(json_path):
        with open(json_path) as f:
            existing = json.load(f)
        print(f"  {method}: loaded existing ({existing.get('n_cliff_points', 0)} CPs, Overall AUROC={existing.get('overall_auroc', 0.5):.4f})")
        continue

    if not os.path.exists(cp_csv):
        print(f"  {method}: no CP CSV found, saving empty result")
        r = {'method_id': method, 'dataset': DATASET, 'n_cliff_points': 0,
             'auroc_results': [], 'overall_auroc': 0.5}
        save_json(r, method)
        continue

    cp_df = pd.read_csv(cp_csv)
    if cp_df.empty or 't' not in cp_df.columns:
        print(f"  {method}: 0 CPs detected")
        r = {'method_id': method, 'dataset': DATASET, 'n_cliff_points': 0,
             'auroc_results': [], 'overall_auroc': 0.5}
        save_json(r, method)
        continue

    cp_positions = cp_df['t'].values
    print(f"  {method}: {len(cp_positions)} CPs at {cp_positions}")
    r = evaluate_peaks(method, cp_positions, X_hvg, pseudotime, delta)
    for ar in r['auroc_results']:
        print(f"    AUROC={ar['auroc']:.4f} | p={ar['p_value']:.2e} | {ar['grade']}")
    print(f"    Overall AUROC: {r['overall_auroc']:.4f}")
    save_json(r, method)

# --- Random Baseline ---
print("\n  Computing Random Baseline...")
random_path = f'{OUT_DIR}/Random_Baseline.json'
if os.path.exists(random_path):
    with open(random_path) as f:
        r_random = json.load(f)
    print(f"  Random Baseline: loaded existing (Overall AUROC={r_random['overall_auroc']:.4f})")
else:
    valid_min = pseudotime.min() + delta
    valid_max = pseudotime.max() - delta
    trials = []
    for trial in range(10):
        rand_t = np.random.uniform(valid_min, valid_max)
        rr = compute_auroc(X_hvg, pseudotime, rand_t, delta, n_null=0)
        if rr is not None:
            trials.append(rr['auroc'])
    r_random = {
        'method_id': 'Random_Baseline', 'dataset': DATASET,
        'overall_auroc': float(np.mean(trials)) if trials else 0.5,
        'auroc_std': float(np.std(trials)) if trials else 0.0,
        'trials': trials
    }
    save_json(r_random, 'Random_Baseline')
    print(f"  Random Baseline: Overall AUROC={r_random['overall_auroc']:.4f} +/- {r_random['auroc_std']:.4f}")

# =============================================================================
# Part B: Ablation (AB-F1, AB-M1, AB-M2 — skip AB-F2 ResNet)
# =============================================================================
print("\n" + "=" * 60)
print("PART B: Ablation Study (no AB-F2/ResNet)")
print("=" * 60)

ablation_conditions = [
    # (id, features, metric_names, weighting, description)
    ('AB-F1', features_pca, ['bhatt', 'wass'], 'entropy', 'PCA top 50, BD+WD entropy'),
    ('AB-M1', X_hvg,      ['bhatt'],          'entropy', 'BD only, raw HVG'),
    ('AB-M2', X_hvg,      ['wass'],           'entropy', 'WD only, raw HVG'),
]

for ab_id, features, metric_names, weighting, desc in ablation_conditions:
    json_path = f'{OUT_DIR}/{ab_id}.json'

    if os.path.exists(json_path):
        with open(json_path) as f:
            existing = json.load(f)
        if existing.get('auroc_results') is not None:
            print(f"\n  {ab_id} ({desc}): already done ({existing['n_cliff_points']} CPs, Overall AUROC={existing['overall_auroc']:.4f}), skipping.")
            continue

    print(f"\n  Running {ab_id} ({desc})...", flush=True)
    t0 = time.time()

    df_res = sliding_window_scan(features, pseudotime, **ADAPTIVE_KW)
    if len(df_res) <= 5:
        print(f"    Too few scanning points ({len(df_res)}), saving empty.")
        r = {'method_id': ab_id, 'dataset': DATASET, 'n_cliff_points': 0,
             'auroc_results': [], 'overall_auroc': 0.5}
        save_json(r, ab_id)
        continue

    df_res = compute_combined_custom(df_res, metric_names, weighting)
    peak_report = detect_peaks_no_sg(df_res)

    if peak_report.empty:
        print(f"    No peaks detected.")
        r = {'method_id': ab_id, 'dataset': DATASET, 'n_cliff_points': 0,
             'auroc_results': [], 'overall_auroc': 0.5}
    else:
        print(f"    Detected {len(peak_report)} CPs:", flush=True)
        for _, row in peak_report.iterrows():
            print(f"      Rank {int(row['Rank'])}: t={row['t']:.4f}, CPI={row['CPI']:.4f}", flush=True)
        r = evaluate_peaks(ab_id, peak_report, X_hvg, pseudotime, delta)
        for ar in r['auroc_results']:
            print(f"      AUROC={ar['auroc']:.4f} | p={ar['p_value']:.2e} | {ar['grade']}", flush=True)

    r['elapsed_s'] = round(time.time() - t0, 1)
    print(f"    Overall AUROC: {r['overall_auroc']:.4f} ({r['elapsed_s']}s)", flush=True)
    save_json(r, ab_id)

# =============================================================================
# Generate tables
# =============================================================================
print("\n" + "=" * 60)
print("Generating summary tables...")
print("=" * 60)

def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def extract_row(method_id, r, category):
    auroc_list = r.get('auroc_results', [])
    rank1 = auroc_list[0] if auroc_list else {}
    t_vals = [ar.get('pseudotime') for ar in auroc_list if ar.get('pseudotime') is not None]
    return {
        'method_id': method_id, 'dataset': DATASET, 'method_category': category,
        'n_cliff_points': r.get('n_cliff_points', 0),
        'cp_t_min': min(t_vals) if t_vals else None,
        'cp_t_max': max(t_vals) if t_vals else None,
        'rank1_pseudotime': rank1.get('pseudotime'),
        'rank1_auroc': rank1.get('auroc'),
        'rank1_p': rank1.get('p_value'),
        'rank1_grade': rank1.get('grade', 'N/A'),
        'overall_auroc': r.get('overall_auroc'),
    }

# Part A: Comparison table
part_a_methods = [
    ('BioCPD_v3',      'BioCPD_v3.json',      'Bio-CPD'),
    ('BCP',             'BCP.json',             'change_point'),
    ('WBS',             'WBS.json',             'change_point'),
    ('ECP',             'ECP.json',             'change_point'),
    ('Rbeast',          'Rbeast.json',          'change_point'),
    ('Random_Baseline', 'Random_Baseline.json', 'random'),
]

comp_rows = []
print("\n--- Part A: Method Comparison ---")
header = f"{'Method':<20s} {'CPs':>5s} {'CP Range (t)':>20s} {'Top-1 t':>10s} {'Top-1 AUROC':>12s} {'Overall AUROC':>14s} {'Grade':>10s}"
print(header)
print("-" * len(header))

for name, fname, cat in part_a_methods:
    r = load_json(f'{OUT_DIR}/{fname}')
    if r is None:
        print(f"  WARNING: {name} not found!")
        continue
    if name == 'Random_Baseline':
        row = {'method_id': name, 'dataset': DATASET, 'method_category': cat,
               'n_cliff_points': 0, 'cp_t_min': None, 'cp_t_max': None,
               'rank1_pseudotime': None, 'rank1_auroc': None,
               'rank1_p': None, 'rank1_grade': 'N/A',
               'overall_auroc': r.get('overall_auroc', 0.5)}
    else:
        row = extract_row(name, r, cat)
    comp_rows.append(row)

    cp = int(row['n_cliff_points']) if row['n_cliff_points'] is not None else 'N/A'
    cp_range = f"{row['cp_t_min']:.2f} – {row['cp_t_max']:.2f}" if row.get('cp_t_min') and row.get('cp_t_max') else 'N/A'
    t1 = f"{row['rank1_pseudotime']:.3f}" if row['rank1_pseudotime'] is not None else 'N/A'
    a1 = f"{row['rank1_auroc']:.4f}" if row['rank1_auroc'] is not None else 'N/A'
    oa = f"{row['overall_auroc']:.4f}" if row['overall_auroc'] is not None else 'N/A'
    grade = row['rank1_grade'] if row['rank1_grade'] else 'N/A'
    print(f"{row['method_id']:<20s} {str(cp):>5s} {cp_range:>20s} {t1:>10s} {a1:>12s} {oa:>14s} {grade:>10s}")

comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv(f'{OUT_DIR}/table_comparison.csv', index=False)

# Part B: Ablation table
print("\n--- Part B: Ablation ---")
ablation_sets = [
    ('Feature', [('BioCPD_v3', 'Raw HVG (default)'), ('AB-F1', 'PCA top 50')]),
    ('Metric',  [('BioCPD_v3', 'BD+WD entropy (default)'), ('AB-M1', 'BD only'), ('AB-M2', 'WD only')]),
]

abl_rows = []
for group, items in ablation_sets:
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

        row = extract_row(ab_id, r, 'ablation')
        row['ablation_group'] = group
        row['short_name'] = short_name
        abl_rows.append(row)

abl_df = pd.DataFrame(abl_rows)
abl_df.to_csv(f'{OUT_DIR}/table_ablation.csv', index=False)

# phase3_summary.csv
all_rows = comp_rows + abl_rows
summary_df = pd.DataFrame(all_rows)
summary_df = summary_df.drop_duplicates(subset=['method_id'], keep='first')
summary_df.to_csv(f'{OUT_DIR}/phase3_summary.csv', index=False)

print(f"\n{'=' * 60}")
print(f"GC: ALL DONE. Results in {OUT_DIR}")
print(f"{'=' * 60}")
