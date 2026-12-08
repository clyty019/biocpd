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

"""Bio-CPD v3 on CRC (colorectal cancer) epithelial cells — peak detection, cell extraction, plotting.
No AUC computation. Results saved to biocpd_v3_results/."""

import os, sys, time, warnings, json
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import biocpd as biocpd
from biocpd.analysis import sliding_window_scan, compute_combined_score, find_cliff_peaks
from biocpd.extract_cell import extract_cliff_cells
from biocpd.visual import plot_cpi_curve

warnings.filterwarnings('ignore')

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})

# =============================================================================
# Config
# =============================================================================
H5AD_PATH = f'{BASE}/crc/expression.h5ad'
PSEUDO_PATH = f'{BASE}/crc/pseudotime.csv'
OUT_DIR = f'{BASE}/crc/biocpd_results'
RANDOM_SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)

# =============================================================================
# Step 1: Load data
# =============================================================================
print("=" * 70)
print("Step 1: Loading CRC scRNA-seq data")
print("=" * 70)

adata = sc.read_h5ad(H5AD_PATH)
print(f"Cells: {adata.n_obs}, Genes: {adata.n_vars}")

meta = pd.read_csv(PSEUDO_PATH, index_col=0)
pseudotime = meta['Pseudotime'].loc[adata.obs_names].values.astype(np.float64)
adata.obs['Pseudotime'] = pseudotime
total_span = pseudotime.max() - pseudotime.min()
print(f"Pseudotime range: [{pseudotime.min():.2f}, {pseudotime.max():.2f}], span={total_span:.2f}")

# =============================================================================
# Step 2: Run Bio-CPD v3 pipeline
# =============================================================================
print("\n" + "=" * 70)
print("Step 2: Bio-CPD v3 pipeline (raw features, no smoothing, BD+WD entropy)")
print("=" * 70)

t0 = time.time()
peak_report = biocpd.bio_cpd_pipeline(
    adata, time_col='Pseudotime',
    feature_type='raw',
    step_ratio=0.02, safe_margin_ratio=0.02, min_cells_ratio=0.025,
    prominence=0.15, distance=3,
    save_dir=OUT_DIR,
    random_seed=RANDOM_SEED,
    do_plot=True,
    save_plot=f'{OUT_DIR}/BioCPD_v3_crc_cliff.pdf',
)
elapsed = time.time() - t0
print(f"\nBio-CPD v3 completed in {elapsed:.1f}s")

n_cps = len(peak_report) if peak_report is not None else 0
print(f"Detected {n_cps} cliff point(s)")

# =============================================================================
# Step 3: Save peak report
# =============================================================================
print("\n" + "=" * 70)
print("Step 3: Saving peak report")
print("=" * 70)

if peak_report is not None and not peak_report.empty:
    peak_report.to_csv(f'{OUT_DIR}/peak_report.csv', index=False)
    print(f"Peak report saved to {OUT_DIR}/peak_report.csv")
    print(peak_report[['Rank', 't', 'CPI']].to_string(index=False))
else:
    print("No peaks detected, creating empty report.")
    pd.DataFrame(columns=['Rank', 't', 'CPI']).to_csv(
        f'{OUT_DIR}/peak_report.csv', index=False)

# =============================================================================
# Step 4: Also run sliding window scan manually to save df_res (intermediate data)
# =============================================================================
print("\n" + "=" * 70)
print("Step 4: Saving intermediate scan results (df_res)")
print("=" * 70)

X_raw = adata.X.toarray() if hasattr(adata.X, 'toarray') else np.array(adata.X)
time_vec = pseudotime.astype(np.float64)

df_res = sliding_window_scan(
    X_raw, time_vec,
    step_ratio=0.02, safe_margin_ratio=0.02, min_cells_ratio=0.025,
    random_state=RANDOM_SEED,
)
df_res, norm_scores, weights = compute_combined_score(df_res)

# Save scan results
df_res.to_csv(f'{OUT_DIR}/scan_results.csv', index=False)
print(f"Scan results: {len(df_res)} scanning points, saved to {OUT_DIR}/scan_results.csv")

# Save weights
weights_df = pd.DataFrame({'metric': ['bhatt', 'wass'], 'weight': weights})
weights_df.to_csv(f'{OUT_DIR}/metric_weights.csv', index=False)
print(f"Entropy weights: BD={weights[0]:.4f}, WD={weights[1]:.4f}")

# =============================================================================
# Step 5: Additional custom plot (300dpi PDF) — detailed version
# =============================================================================
print("\n" + "=" * 70)
print("Step 5: Generating custom detailed plot (300dpi PDF)")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Panel A: BD & WD raw curves
ax = axes[0, 0]
ax.plot(df_res['t'], df_res['bhatt'], color='#3498db', lw=1.5, alpha=0.8, label='Bhattacharyya')
ax.plot(df_res['t'], df_res['wass'], color='#e67e22', lw=1.5, alpha=0.8, label='Wasserstein')
if peak_report is not None and not peak_report.empty:
    for _, row in peak_report.iterrows():
        color = 'red' if row['Rank'] == 1 else '#f39c12'
        ax.axvline(x=row['t'], color=color, ls='--', lw=1.5, alpha=0.7)
ax.set_xlabel('Pseudotime')
ax.set_ylabel('Distance')
ax.set_title('A: Raw Distance Metrics')
ax.legend(fontsize=7)
ax.grid(alpha=0.15)

# Panel B: Combined CPI curve
ax = axes[0, 1]
ax.plot(df_res['t'], df_res['combined_score'], color='black', lw=2, label='CPI (combined)')
if peak_report is not None and not peak_report.empty:
    for _, row in peak_report.iterrows():
        color = 'red' if row['Rank'] == 1 else '#f39c12'
        ax.axvline(x=row['t'], color=color, ls='--', lw=1.5, alpha=0.7)
        ax.annotate(f"Rank {int(row['Rank'])}\nt={row['t']:.2f}",
                     xy=(row['t'], row['CPI']),
                     xytext=(0, 8), textcoords='offset points',
                     ha='center', va='bottom', color=color, fontweight='bold', fontsize=8,
                     bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=color, alpha=0.8))
ax.set_xlabel('Pseudotime')
ax.set_ylabel('Cliff Point Index (CPI)')
ax.set_title('B: Combined CPI Curve with Detected Peaks')
ax.grid(alpha=0.15)

# Panel C: Cell density along pseudotime
ax = axes[1, 0]
ax.hist(pseudotime, bins=80, color='#7f8c8d', edgecolor='white', alpha=0.7)
if peak_report is not None and not peak_report.empty:
    for _, row in peak_report.iterrows():
        color = 'red' if row['Rank'] == 1 else '#f39c12'
        ax.axvline(x=row['t'], color=color, ls='--', lw=1.5, alpha=0.7)
ax.set_xlabel('Pseudotime')
ax.set_ylabel('Cell Count')
ax.set_title('C: Cell Density along Pseudotime')
ax.grid(alpha=0.15)

# Panel D: Normalized scores (entropy-weighted components)
ax = axes[1, 1]
ax.plot(df_res['t'], norm_scores[:, 0], color='#3498db', lw=1, alpha=0.7,
        label=f'BD norm (w={weights[0]:.3f})')
ax.plot(df_res['t'], norm_scores[:, 1], color='#e67e22', lw=1, alpha=0.7,
        label=f'WD norm (w={weights[1]:.3f})')
ax.plot(df_res['t'], df_res['combined_score'], color='black', lw=2, label='CPI')
if peak_report is not None and not peak_report.empty:
    for _, row in peak_report.iterrows():
        color = 'red' if row['Rank'] == 1 else '#f39c12'
        ax.axvline(x=row['t'], color=color, ls='--', lw=1.5, alpha=0.7)
ax.set_xlabel('Pseudotime')
ax.set_ylabel('Normalized Score')
ax.set_title('D: Normalized Metrics & CPI')
ax.legend(fontsize=7)
ax.grid(alpha=0.15)

plt.suptitle(f'Bio-CPD v3: CRC Epithelial Cells\n'
             f'{n_cps} cliff point(s) detected | '
             f'{adata.n_obs} cells | Pseudotime span={total_span:.2f}',
             fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(f'{OUT_DIR}/BioCPD_v3_crc_detailed.pdf', dpi=300, format='pdf', bbox_inches='tight')
plt.close()
print(f"Detailed plot saved to {OUT_DIR}/BioCPD_v3_crc_detailed.pdf")

# =============================================================================
# Step 6: Cell extraction summary
# =============================================================================
print("\n" + "=" * 70)
print("Step 6: Tipping cell extraction summary")
print("=" * 70)

barcode_files = sorted([f for f in os.listdir(OUT_DIR)
                        if f.startswith('cliff_point_') and f.endswith('_barcodes.csv')])
print(f"Tipping peak barcode files: {barcode_files}")

cell_summary = []
for bf in barcode_files:
    df_bc = pd.read_csv(f'{OUT_DIR}/{bf}')
    peak_t = df_bc['Tipping_Peak'].iloc[0] if 'Tipping_Peak' in df_bc.columns else 'N/A'
    cell_summary.append({
        'file': bf,
        'peak_pseudotime': peak_t,
        'n_cells': len(df_bc),
    })
    print(f"  {bf}: peak_t={peak_t}, n_cells={len(df_bc)}")

if cell_summary:
    pd.DataFrame(cell_summary).to_csv(f'{OUT_DIR}/tipping_cell_summary.csv', index=False)

# =============================================================================
# Step 7: Save run summary
# =============================================================================
print("\n" + "=" * 70)
print("Step 7: Saving run summary")
print("=" * 70)

summary = {
    'dataset': 'CRC_epithelial',
    'source': 'GSE225857',
    'n_cells': int(adata.n_obs),
    'n_genes': int(adata.n_vars),
    'pseudotime_min': float(pseudotime.min()),
    'pseudotime_max': float(pseudotime.max()),
    'pseudotime_span': float(total_span),
    'method': 'Bio-CPD v3',
    'config': {
        'feature_type': 'raw',
        'smooth': False,
        'metrics': ['bhatt', 'wass'],
        'weighting': 'entropy',
        'prominence': 0.15,
        'distance': 3,
        'step_ratio': 0.02,
        'safe_margin_ratio': 0.02,
        'min_cells_ratio': 0.025,
    },
    'n_cliff_points': n_cps,
    'elapsed_seconds': round(elapsed, 1),
    'peak_report': peak_report.to_dict(orient='records') if (peak_report is not None and not peak_report.empty) else [],
    'tipping_cell_files': barcode_files,
    'entropy_weights': {'bhatt': float(weights[0]), 'wass': float(weights[1])},
}

with open(f'{OUT_DIR}/run_summary.json', 'w') as f:
    json.dump(summary, f, indent=2, default=str)
print(f"Run summary saved to {OUT_DIR}/run_summary.json")

# =============================================================================
# Done
# =============================================================================
print("\n" + "=" * 70)
print("Bio-CPD v3 CRC analysis COMPLETE")
print("=" * 70)
print(f"Results directory: {OUT_DIR}")
print(f"Output files:")
for f in sorted(os.listdir(OUT_DIR)):
    fpath = os.path.join(OUT_DIR, f)
    size_kb = os.path.getsize(fpath) / 1024
    print(f"  {f:50s} ({size_kb:8.1f} KB)")
print(f"\nPeaks detected: {n_cps}")
if peak_report is not None and not peak_report.empty:
    for _, row in peak_report.iterrows():
        print(f"  Rank {int(row['Rank'])}: pseudotime={row['t']:.4f}, confidence={row['CPI']:.4f}")
