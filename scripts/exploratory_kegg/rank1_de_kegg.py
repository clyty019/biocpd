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

"""Rank-1 cliff point DE + KEGG enrichment (all DEGs, up+down) for 4 real datasets.

Uses h5seurat files for full gene counts (not HVG-filtered h5ad).
"""
import os, json, warnings, h5py, numpy as np, pandas as pd
from scipy.stats import ranksums
from scipy.sparse import csr_matrix
from statsmodels.stats.multitest import multipletests
import gseapy as gp

warnings.filterwarnings('ignore')

OUT_BASE = f'{RESULTS}'

DATASETS = {
    'gc': {
        'seurat': f'{BASE}/gastric/expression.h5seurat',
        'pseudo': f'{BASE}/gastric/pseudotime.csv',
        'label': 'GC',
    },
    'crc': {
        'seurat': f'{BASE}/crc/expression.h5seurat',
        'pseudo': f'{BASE}/crc/pseudotime.csv',
        'label': 'CRC',
    },
    'periodontitis': {
        'seurat': f'{BASE}/periodontitis/expression.h5seurat',
        'pseudo': f'{BASE}/periodontitis/pseudotime.csv',
        'label': 'Periodontitis',
    },
    'dfu': {
        'seurat': f'{BASE}/dfu/expression.h5seurat',
        'pseudo': f'{BASE}/dfu/pseudotime.csv',
        'label': 'DFU',
    },
}

LOG2FC_UP = 0.25
LOG2FC_DOWN = -0.25
PADJ_CUTOFF = 0.05
DELTA_RATIO = 0.04


def load_seurat(seurat_path, pseudo_path):
    """Load full counts from h5seurat + pseudotime."""
    f = h5py.File(seurat_path, 'r')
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
    meta = pd.read_csv(pseudo_path, index_col=0)
    pseudotime = meta['Pseudotime'].loc[cell_names].values.astype(np.float64)
    return counts, gene_names, cell_names, pseudotime


# =============================================================================
for ds_name, cfg in DATASETS.items():
    out_dir = f'{OUT_BASE}/{ds_name}'
    label = cfg['label']

    print(f"\n{'='*70}")
    print(f"{label} ({ds_name}): Rank-1 DE + KEGG (full genes)")
    print(f"{'='*70}")

    # ---- 1. Rank-1 cliff point ----
    biocpd = json.loads(open(f'{out_dir}/BioCPD_v3.json').read())
    r1 = biocpd['auroc_results'][0]  # list of dicts; rank-1 is first element
    cp_t = float(r1['pseudotime'])
    print(f"  Rank-1 CP: t={cp_t:.4f} (AUROC={r1['auroc']:.4f})")

    # ---- 2. Load full counts ----
    counts, gene_names, cell_names, pseudotime = load_seurat(cfg['seurat'], cfg['pseudo'])
    total_span = pseudotime.max() - pseudotime.min()
    delta = total_span * DELTA_RATIO
    print(f"  Cells: {counts.shape[0]}, Genes: {counts.shape[1]}, delta={delta:.4f}")

    # ---- 3. Pre/post windows ----
    pre_mask = (pseudotime >= cp_t - delta) & (pseudotime <= cp_t)
    post_mask = (pseudotime > cp_t) & (pseudotime <= cp_t + delta)
    n_pre, n_post = pre_mask.sum(), post_mask.sum()
    print(f"  Pre: {n_pre} cells, Post: {n_post} cells")

    if n_pre < 10 or n_post < 10:
        print("  ERROR: Not enough cells.")
        continue

    # ---- 4. Normalize ----
    counts_dense = counts.toarray().astype(np.float64)
    lib_sizes = counts_dense.sum(axis=1)
    cpm = counts_dense / (lib_sizes[:, None] + 1) * 1e6
    expr = np.log1p(cpm)

    expr_pre = expr[pre_mask, :]
    expr_post = expr[post_mask, :]

    pct_pre = (expr_pre > 0).mean(axis=0)
    pct_post = (expr_post > 0).mean(axis=0)
    expr_mask = (pct_pre >= 0.10) | (pct_post >= 0.10)
    print(f"  Genes passing filter: {expr_mask.sum()}/{len(gene_names)}")

    # ---- 5. Wilcoxon DE ----
    print("  Running Wilcoxon DE...")
    results = []
    for j in np.where(expr_mask)[0]:
        u, p = ranksums(expr_post[:, j], expr_pre[:, j])
        mean_pre = expr_pre[:, j].mean()
        mean_post = expr_post[:, j].mean()
        log2fc = np.log2((np.expm1(mean_post) + 0.01) / (np.expm1(mean_pre) + 0.01))
        results.append({
            'gene': gene_names[j],
            'mean_expr_pre': mean_pre, 'mean_expr_post': mean_post,
            'log2FC': log2fc, 'pct_pre': pct_pre[j], 'pct_post': pct_post[j],
            'statistic': u, 'p_value': p,
        })

    df_de = pd.DataFrame(results)
    _, df_de['p_adj'], _, _ = multipletests(df_de['p_value'], method='fdr_bh')
    df_de = df_de.sort_values('p_value')

    df_up = df_de[(df_de['log2FC'] > LOG2FC_UP) & (df_de['p_adj'] < PADJ_CUTOFF)]
    df_down = df_de[(df_de['log2FC'] < LOG2FC_DOWN) & (df_de['p_adj'] < PADJ_CUTOFF)]
    df_allDEG = pd.concat([df_up, df_down]).sort_values('p_value')
    all_deg_genes = list(df_allDEG['gene'].values)

    print(f"  Up: {len(df_up)}, Down: {len(df_down)}, Total DEGs: {len(df_allDEG)}")

    de_path = f'{out_dir}/{ds_name}_rank1_DE_all_4pct.csv'
    df_de.to_csv(de_path, index=False)
    print(f"  Saved: {de_path}")

    if len(all_deg_genes) == 0:
        print("  No DEGs, skipping KEGG.")
        continue

    # ---- 6. KEGG via Enrichr ----
    print(f"  KEGG on {len(all_deg_genes)} DEGs via Enrichr...")
    enr = gp.enrichr(
        gene_list=all_deg_genes,
        gene_sets='KEGG_2021_Human',
        organism='human', outdir=None, cutoff=1.0, no_plot=True, verbose=False)

    if enr.results is None or len(enr.results) == 0:
        print("  No KEGG results.")
        continue

    df_kegg = enr.results.copy()
    df_kegg = df_kegg.rename(columns={
        'Term': 'description', 'Overlap': 'gene_ratio',
        'P-value': 'p_value', 'Adjusted P-value': 'p_adj',
        'Genes': 'overlap_gene_str'})
    df_kegg = df_kegg.sort_values('p_value')

    n_sig = (df_kegg['p_value'] < 0.05).sum()
    print(f"  KEGG terms: {len(df_kegg)} total, {n_sig} p<0.05")

    kegg_path = f'{out_dir}/{ds_name}_rank1_KEGG_allDEG_4pct_enrichment.csv'
    df_kegg.to_csv(kegg_path, index=False)
    print(f"  Saved: {kegg_path}")

    # ---- 7. Top 20 ----
    sig = df_kegg[df_kegg['p_value'] < 0.05].head(20)
    for i, (_, row) in enumerate(sig.iterrows()):
        print(f"  {i+1:>2}. {row['description'][:72]}")
        print(f"      p={row['p_value']:.2e} padj={row['p_adj']:.2e} {row['gene_ratio']}")

    # ---- 8. Cancer keywords ----
    print(f"\n  Cancer-interest (p<0.05):")
    kw = (r'EMT|epithelial|mesenchymal|invasion|metasta|migration|'
          r'ECM|collagen|integrin|focal adhesion|adherens|tight junction|'
          r'hypoxia|HIF|angiogenesis|VEGF|'
          r'Wnt|Notch|TGF|MAPK|PI3K|Ras|JAK|STAT|NF-kappa|chemokine|cytokine|TNF|'
          r'cancer|carcinom|tumor|glycolysis|p53|apoptosis|necroptosis|senescence|'
          r'proteoglycan|IL-17|T cell|B cell|immune')
    hits = df_kegg[(df_kegg['description'].str.contains(kw, case=False, regex=True)) & (df_kegg['p_value'] < 0.05)]
    if len(hits) > 0:
        for _, row in hits.iterrows():
            print(f"    {row['description'][:72]} | p={row['p_value']:.2e} | {row['gene_ratio']}")
    else:
        print("    (none)")

print(f"\n{'='*70}")
print("All done.")
print(f"{'='*70}")
