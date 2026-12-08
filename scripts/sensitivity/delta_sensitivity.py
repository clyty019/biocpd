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

"""δ sensitivity analysis: re-evaluate Bio-CPD v3 AUROC at 5 δ values per dataset."""
import os, json, warnings, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
import scanpy as sc

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)

BASE = f'{RESULTS}'

# δ ratios to test (fraction of pseudotime span)
DELTA_RATIOS = [0.05, 0.075, 0.10, 0.125, 0.15]

# =============================================================================
# Data loading
# =============================================================================
def load_simulated():
    X = np.load(f'{BASE}/simulated/X_hvg.npy')
    pt = np.load(f'{BASE}/simulated/pseudotime_sim.npy')
    span = pt.max() - pt.min()
    # base_delta=3.0 corresponds to ratio=0.03. Scale each ratio to actual delta values
    base_delta = 3.0
    base_ratio = base_delta / span  # ≈ 0.03
    deltas = [r / base_ratio * base_delta for r in DELTA_RATIOS]
    return X, pt, deltas

def load_real(h5ad_path, pseudo_csv):
    adata = sc.read_h5ad(h5ad_path)
    meta = pd.read_csv(pseudo_csv, index_col=0)
    pt = meta['Pseudotime'].loc[adata.obs_names].values.astype(np.float64)
    X_raw = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.array(adata.X)
    gene_vars = np.var(X_raw, axis=0)
    X = X_raw[:, np.argsort(gene_vars)[-2000:]]
    span = pt.max() - pt.min()
    deltas = [r * span for r in DELTA_RATIOS]
    return X, pt, deltas

DATASET_LOADERS = {
    'simulated':     lambda: load_simulated(),
    'periodontitis': lambda: load_real(f'{BASE}/periodontitis/expression.h5ad', f'{BASE}/periodontitis/pseudotime.csv'),
    'dfu':           lambda: load_real(f'{BASE}/dfu/expression.h5ad', f'{BASE}/dfu/pseudotime.csv'),
    'crc':           lambda: load_real(f'{BASE}/crc/expression.h5ad', f'{BASE}/crc/pseudotime.csv'),
    'gc':            lambda: load_real(f'{BASE}/gastric/expression.h5ad', f'{BASE}/gastric/pseudotime.csv'),
}

# =============================================================================
# AUROC (no null — faster, since we only compare across δ values)
# =============================================================================
def compute_auroc_fast(X, pseudotime, cliff_t, delta):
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
    return float(scores.mean())

# =============================================================================
# Main
# =============================================================================
heatmap_data = {}  # {dataset: [auroc_list for each delta ratio]}
all_details = []   # all CP-level results

for ds_name, loader in DATASET_LOADERS.items():
    print(f"\n{'='*60}")
    print(f"Dataset: {ds_name}")
    print(f"{'='*60}")

    X, pt, deltas = loader()
    print(f"  Cells: {len(pt)}, Genes: {X.shape[1]}")
    for ratio, delta in zip(DELTA_RATIOS, deltas):
        print(f"  δ={ratio:.3f} → {delta:.3f} pseudotime units")

    # Load BioCPD CP positions
    biocpd_path = f'{BASE}/{ds_name}/BioCPD_v3.json'
    with open(biocpd_path) as f:
        biocpd = json.load(f)
    cp_times = [ar['pseudotime'] for ar in biocpd['auroc_results']]
    print(f"  BioCPD CP positions: {[f'{t:.3f}' for t in cp_times]}")

    aurocs_per_delta = []
    for ratio, delta in zip(DELTA_RATIOS, deltas):
        cp_aurocs = []
        for cp_t in cp_times:
            auroc = compute_auroc_fast(X, pt, cp_t, delta)
            if auroc is not None:
                cp_aurocs.append(auroc)
                all_details.append({
                    'dataset': ds_name, 'delta_ratio': ratio, 'delta_value': delta,
                    'cp_t': cp_t, 'auroc': auroc,
                })

        overall = float(np.mean(cp_aurocs)) if cp_aurocs else None
        aurocs_per_delta.append(overall)
        print(f"  δ={ratio:.3f}: CP AUROCs={[f'{a:.4f}' for a in cp_aurocs]}, Overall={overall:.4f}" if overall else f"  δ={ratio:.3f}: NO VALID CPs")

    heatmap_data[ds_name] = aurocs_per_delta

# =============================================================================
# Save
# =============================================================================
# Heatmap matrix
df_heatmap = pd.DataFrame(heatmap_data, index=[f'{r:.3f}' for r in DELTA_RATIOS]).T
df_heatmap.index.name = 'dataset'
df_heatmap.to_csv(f'{BASE}/delta_sensitivity_heatmap.csv')
print(f"\nSaved: delta_sensitivity_heatmap.csv")

# Details
df_detail = pd.DataFrame(all_details)
df_detail.to_csv(f'{BASE}/delta_sensitivity_details.csv', index=False)
print(f"Saved: delta_sensitivity_details.csv")

# Print
print(f"\n{'='*60}")
print("SENSITIVITY HEATMAP: Overall AUROC vs δ ratio")
print(f"{'='*60}")
cols = [f'δ={r:.3f}' for r in DELTA_RATIOS]
print(f"{'Dataset':<16s}", end='')
for c in cols:
    print(f" {c:>10s}", end='')
print(f"  {'Range':>8s}  {'Std':>8s}")
print("-" * (16 + 11*5 + 10 + 10))

for ds in DATASET_LOADERS:
    vals = [heatmap_data[ds][i] for i in range(len(DELTA_RATIOS))]
    valid = [v for v in vals if v is not None]
    rng = max(valid) - min(valid) if len(valid) >= 2 else 0
    std = np.std(valid) if len(valid) >= 2 else 0
    print(f"{ds:<16s}", end='')
    for v in vals:
        print(f" {v:>10.4f}" if v is not None else f" {'N/A':>10s}", end='')
    print(f"  {rng:>8.4f}  {std:>8.4f}")

print(f"\nMean std across datasets: {np.mean([np.std([v for v in heatmap_data[ds] if v is not None]) for ds in DATASET_LOADERS]):.4f}")
print("Done.")
