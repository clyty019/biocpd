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

"""Extract tipping peak cells with 3% and 5% window ratios for GC and CRC.

Reuses the same logic as biocpd.extract_cell.extract_cliff_cells()
but writes to separate output directories without  covering 4% results.
"""
import os
import numpy as np
import pandas as pd
import anndata as ad

# ============================================================
# GC Dataset
# ============================================================
GC_PEAKS = [3.586329290012576, 5.695934754725855, 6.961698033553824,
            8.227461312381793, 9.071303498267104]
GC_H5AD = f'{BASE}/gastric/expression.h5ad'
GC_PSEUDO = f'{BASE}/gastric/pseudotime.csv'
GC_OUT_BASE = f'{RESULTS}/gc'

# ============================================================
# CRC Dataset
# ============================================================
CRC_PEAKS = [3.0785727297460643, 9.620539780456452, 17.70179319603987]
CRC_H5AD = f'{BASE}/crc/expression.h5ad'
CRC_PSEUDO = f'{BASE}/crc/pseudotime.csv'
CRC_OUT_BASE = f'{BASE}/crc'


def extract_cells_for_ratio(h5ad_path, pseudo_path, peaks, out_dir, extract_ratio):
    """Extract cells within +/- (extract_ratio * total_span) of each peak."""
    adata = ad.read_h5ad(h5ad_path)
    pseudo_df = pd.read_csv(pseudo_path, index_col=0)
    pseudotime = pseudo_df['Pseudotime'].values.astype(np.float64)

    total_span = pseudotime.max() - pseudotime.min()
    window_radius = total_span * extract_ratio
    print(f"  Total span: {total_span:.4f}, extract_ratio: {extract_ratio}, "
          f"window_radius: {window_radius:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    peak_times = sorted(peaks)
    used_cells = set()

    summary = []
    for i, t_peak in enumerate(peak_times, start=1):
        t_min = t_peak - window_radius
        t_max = t_peak + window_radius
        mask = ((pseudotime >= t_min) & (pseudotime <= t_max) &
                (~adata.obs.index.isin(used_cells)))
        tipping_cells = adata.obs.index[mask].tolist()
        used_cells.update(tipping_cells)

        tipping_name = f"cliff_point_{i}"
        df = pd.DataFrame(tipping_cells, columns=["Barcode"])
        df['Tipping_Name'] = tipping_name
        df['Tipping_Peak'] = t_peak

        csv_path = os.path.join(out_dir, f"{tipping_name}_barcodes.csv")
        df.to_csv(csv_path, index=False)
        print(f"    Peak {i}: t={t_peak:.4f}, cells={len(tipping_cells)} -> {csv_path}")
        summary.append({'peak': i, 'pseudotime': t_peak, 'n_cells': len(tipping_cells)})

    return summary


# ============================================================
# Run extraction
# ============================================================
print("=" * 60)
print("GC Dataset")
print("=" * 60)

for ratio in [0.03, 0.05]:
    pct_label = f"{int(ratio * 100)}pct"
    out_dir = os.path.join(GC_OUT_BASE, f"barcodes_{pct_label}")
    print(f"\n--- Extract ratio={ratio} ({pct_label}) ---")
    extract_cells_for_ratio(GC_H5AD, GC_PSEUDO, GC_PEAKS, out_dir, ratio)

print("\n" + "=" * 60)
print("CRC Dataset")
print("=" * 60)

for ratio in [0.03, 0.05]:
    pct_label = f"{int(ratio * 100)}pct"
    out_dir = os.path.join(CRC_OUT_BASE, f"barcodes_{pct_label}")
    print(f"\n--- Extract ratio={ratio} ({pct_label}) ---")
    extract_cells_for_ratio(CRC_H5AD, CRC_PSEUDO, CRC_PEAKS, out_dir, ratio)

print("\nDone.")
