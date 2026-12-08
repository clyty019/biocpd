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

"""Extract cliff-point cells with 3% and 5% window ratios for GC (Figure 5B,D).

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

print("\nDone.")
