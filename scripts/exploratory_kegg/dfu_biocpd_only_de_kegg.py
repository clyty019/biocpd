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

"""DFU: DE + KEGG enrichment for all Bio-CPD-only cliff points."""
import os, json, warnings, h5py, numpy as np, pandas as pd
from scipy.stats import ranksums
from scipy.sparse import csr_matrix
from statsmodels.stats.multitest import multipletests
import gseapy as gp

warnings.filterwarnings('ignore')

OUT_DIR = f'{RESULTS}/dfu'
FIG_DIR = f'{RESULTS}/figures'
SEURAT_PATH = f'{BASE}/dfu/expression.h5seurat'
PSEUDO_PATH = f'{BASE}/dfu/pseudotime.csv'

LOG2FC_THRESH = 0.25
PADJ_CUTOFF = 0.05
DELTA_RATIO = 0.04

# ============================================================
# 1. Identify Bio-CPD-only cliffs
# ============================================================
with open(f'{OUT_DIR}/BioCPD_v3.json') as f:
    biocpd = json.load(f)
with open(f'{OUT_DIR}/MeanVectorDist.json') as f:
    mvd = json.load(f)

# Load pseudotime span
pt_arr = np.load(f'{OUT_DIR}/../plot_data/dfu/pseudotime.npy')
total_span = pt_arr.max() - pt_arr.min()
TOL = total_span * 0.03

biocpd_peaks = [(ar['pseudotime'], ar) for ar in biocpd['auroc_results']]

# Classify
biocpd_only = []
shared = []
for bt, bar in biocpd_peaks:
    best_dist = min((abs(bt - ar['pseudotime']) for ar in mvd['auroc_results']), default=float('inf'))
    if best_dist < TOL:
        shared.append((bt, bar))
    else:
        biocpd_only.append((bt, bar))

print(f"DFU: {len(biocpd_only)} Bio-CPD-only cliffs, {len(shared)} shared cliffs")
for bt, bar in biocpd_only:
    print(f"  Bio-CPD-only: t={bt:.3f} AUROC={bar['auroc']:.4f} {bar['grade']}")

# ============================================================
# 2. Load full counts from h5seurat
# ============================================================
print("\nLoading DFU full counts...")
f = h5py.File(SEURAT_PATH, 'r')
gene_names = [g.decode('utf-8') if isinstance(g, bytes) else str(g)
              for g in f['assays/RNA/features'][:]]
cell_names = [c.decode('utf-8') if isinstance(c, bytes) else str(c)
              for c in f['cell.names'][:]]
counts_data = f['assays/RNA/counts/data'][:]
counts_indices = f['assays/RNA/counts/indices'][:]
counts_indptr = f['assays/RNA/counts/indptr'][:]
f.close()

counts = csr_matrix((counts_data, counts_indices, counts_indptr),
                     shape=(len(cell_names), len(gene_names)))
meta = pd.read_csv(PSEUDO_PATH, index_col=0)
pseudotime = meta['Pseudotime'].loc[cell_names].values.astype(np.float64)

# Normalize
counts_dense = counts.toarray().astype(np.float64)
lib_sizes = counts_dense.sum(axis=1)
cpm = counts_dense / (lib_sizes[:, None] + 1) * 1e6
expr = np.log1p(cpm)
print(f"  Cells: {counts.shape[0]}, Genes: {counts.shape[1]}")

# ============================================================
# 3. DE + KEGG for each Bio-CPD-only cliff
# ============================================================
all_deg_counts = []
all_kegg_dfs = []

for bt, bar in biocpd_only:
    cp_t = float(bt)
    delta = total_span * DELTA_RATIO

    print(f"\n{'─'*60}")
    print(f"Cliff t={cp_t:.3f} (AUROC={bar['auroc']:.4f}, {bar['grade']})")
    print(f"{'─'*60}")

    pre_mask = (pseudotime >= cp_t - delta) & (pseudotime <= cp_t)
    post_mask = (pseudotime > cp_t) & (pseudotime <= cp_t + delta)
    n_pre, n_post = pre_mask.sum(), post_mask.sum()
    print(f"  Pre: {n_pre} cells, Post: {n_post} cells")

    if n_pre < 10 or n_post < 10:
        print("  SKIP: not enough cells")
        continue

    expr_pre = expr[pre_mask, :]
    expr_post = expr[post_mask, :]
    pct_pre = (expr_pre > 0).mean(axis=0)
    pct_post = (expr_post > 0).mean(axis=0)
    expr_mask = (pct_pre >= 0.10) | (pct_post >= 0.10)

    # Wilcoxon DE
    print(f"  Running Wilcoxon on {expr_mask.sum()} genes...")
    results = []
    for j in np.where(expr_mask)[0]:
        u, p = ranksums(expr_post[:, j], expr_pre[:, j])
        mean_pre = expr_pre[:, j].mean()
        mean_post = expr_post[:, j].mean()
        log2fc = np.log2((np.expm1(mean_post) + 0.01) / (np.expm1(mean_pre) + 0.01))
        results.append({
            'gene': gene_names[j], 'log2FC': log2fc,
            'pct_pre': pct_pre[j], 'pct_post': pct_post[j],
            'statistic': u, 'p_value': p,
        })

    df_de = pd.DataFrame(results)
    _, df_de['p_adj'], _, _ = multipletests(df_de['p_value'], method='fdr_bh')
    df_de = df_de.sort_values('p_value')

    df_deg = df_de[(df_de['p_adj'] < PADJ_CUTOFF) & (df_de['log2FC'].abs() > LOG2FC_THRESH)]
    deg_genes = list(df_deg['gene'].values)
    print(f"  DEGs: {len(deg_genes)} (|log2FC|>{LOG2FC_THRESH}, padj<{PADJ_CUTOFF})")

    de_path = f'{OUT_DIR}/dfu_biocpd_only_t{cp_t:.3f}_DE.csv'
    df_de.to_csv(de_path, index=False)

    all_deg_counts.append({'t': cp_t, 'auroc': bar['auroc'], 'n_deg': len(deg_genes)})

    if len(deg_genes) < 5:
        print(f"  Too few DEGs for KEGG enrichment, skipping")
        continue

    # KEGG via Enrichr
    print(f"  KEGG Enrichr on {len(deg_genes)} DEGs...")
    try:
        enr = gp.enrichr(gene_list=deg_genes, gene_sets='KEGG_2021_Human',
                         organism='human', outdir=None, cutoff=1.0, no_plot=True, verbose=False)
        if enr.results is not None and len(enr.results) > 0:
            df_kegg = enr.results.copy()
            df_kegg['cliff_t'] = cp_t
            df_kegg['n_deg'] = len(deg_genes)
            all_kegg_dfs.append(df_kegg)
            n_sig = (df_kegg['P-value'] < 0.05).sum()
            print(f"  {len(df_kegg)} KEGG terms, {n_sig} p<0.05")
            # Top 5
            for i, (_, row) in enumerate(df_kegg.head(5).iterrows()):
                print(f"    {i+1}. {row['Term'][:70]}")
                print(f"       p={row['P-value']:.2e} overlap={row['Overlap']}")
        else:
            print("  No KEGG results")
    except Exception as e:
        print(f"  KEGG error: {e}")

# ============================================================
# 4. Summary
# ============================================================
print(f"\n{'='*60}")
print("DFU Bio-CPD-only Cliffs: DE + KEGG Summary")
print(f"{'='*60}")
for d in all_deg_counts:
    print(f"  t={d['t']:.3f}  AUROC={d['auroc']:.4f}  DEGs={d['n_deg']}")

# Save combined KEGG
if all_kegg_dfs:
    df_all_kegg = pd.concat(all_kegg_dfs, ignore_index=True)
    # Standardize columns
    df_all_kegg = df_all_kegg.rename(columns={
        'Term': 'description', 'Overlap': 'gene_ratio',
        'P-value': 'p_value', 'Adjusted P-value': 'p_adj',
        'Genes': 'overlap_gene_str'})
    kegg_path = f'{OUT_DIR}/dfu_biocpd_only_all_KEGG.csv'
    df_all_kegg.to_csv(kegg_path, index=False)
    print(f"\nCombined KEGG saved: {kegg_path} ({len(df_all_kegg)} rows)")

print("\nDone.")
