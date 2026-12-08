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

#!/usr/bin/env python3
"""SAMPLE-level leave-one-out subsets for any dataset with per-cell metadata.

One subset per orig.ident sample: all cells EXCEPT that sample's cells.
Used to answer reviewer Comment 5 ("major CPI peaks not driven by a single
sample") at the finest, sample granularity.

Usage:
  python3 70_prep_sample_loo.py --dataset <periodontitis|dfu|crc>

Outputs (under resample_sample/<dataset>/):
  subsets/subset_XX_barcodes.txt : barcode per line (matches the cds colnames)
  subsets_summary.csv            : per-subset composition

NOTE: invariant required by the rest of the pipeline (verified separately):
meta csv index order == plot_data <ds>/X_hvg.npy row order == pseudotime order.
"""
import argparse
import os

import pandas as pd

OUT_BASE = f"{RESULTS}/robustness/sample_loo/resample_sample"

CONFIG = {
    "periodontitis": dict(meta=f"{BASE}/periodontitis/pseudotime.csv"),
    "dfu": dict(meta=f"{BASE}/dfu/pseudotime.csv"),
    "crc": dict(meta=f"{BASE}/crc/pseudotime.csv"),
    "gc": dict(meta=f"{BASE}/gastric/pseudotime.csv"),
}
SAMPLE_COL = "orig.ident"


def main(ds):
    meta_path = CONFIG[ds]["meta"]
    res_dir = os.path.join(OUT_BASE, ds)
    subset_dir = os.path.join(res_dir, "subsets")
    os.makedirs(subset_dir, exist_ok=True)

    meta = pd.read_csv(meta_path, index_col=0)[[SAMPLE_COL]].copy()
    meta[SAMPLE_COL] = meta[SAMPLE_COL].astype(str)
    print(f"[{ds}] {len(meta)} cells, {meta[SAMPLE_COL].nunique()} samples")

    samples = sorted(meta[SAMPLE_COL].unique())
    rows = []
    for sid, s in enumerate(samples, start=1):
        kept = meta.index[meta[SAMPLE_COL] != s].tolist()
        with open(os.path.join(subset_dir, f"subset_{sid:02d}_barcodes.txt"), "w") as f:
            f.write("\n".join(kept) + "\n")
        rows.append(dict(
            subset_id=f"subset_{sid:02d}", type="LOO_sample",
            samples_excluded=str(s), n_cells=len(kept),
        ))
        print(f"  {rows[-1]['subset_id']} exclude={str(s):<28} -> {len(kept):>5} cells")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(res_dir, "subsets_summary.csv"), index=False)
    print(f"\n[{ds}] saved {len(summary)} sample-LOO subsets -> {subset_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=sorted(CONFIG))
    main(ap.parse_args().dataset)
