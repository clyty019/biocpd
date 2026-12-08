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

"""Prepare splatter_switch simulated data into BioTIP input format.

Outputs (all under the script directory):
  - counts.csv.gz          : genes x cells expression matrix, log2(x+1)
  - samplesL.csv           : (cell, state) membership, states ordered along Step
  - meta_info.json         : ground-truth switch location + bin boundaries
"""
import json
import os
import numpy as np
import pandas as pd

OUT_DIR = f"{BASE}/derived"
EXPR = f"{BASE}/simulated/expression.csv"
META = f"{BASE}/simulated/metadata.csv"

# Ground truth: the "switch" (cliff point) lies at Step 40-45 (center 42.5).
GROUND_TRUTH = {"step_range": [40, 45], "center": 42.5}

N_BINS = int(os.environ.get("N_BINS", "20"))  # discretize Step 1-100 into N_BINS states

X = pd.read_csv(EXPR, index_col=0)          # 6000 cells x 2000 genes
meta = pd.read_csv(META, index_col=0)       # 6000 cells
step = meta["Step"].astype(float)

# --- expression: genes x cells (input is ALREADY log2-normalized by splatter
#     logNormCounts; do NOT log again) ---
counts = X.values.astype(float).T   # 2000 genes x 6000 cells
genes = X.columns.tolist()
cells = X.index.tolist()

# --- states: bin Step into N_BINS equal-width bins ---
step_min, step_max = step.min(), step.max()
edges = np.linspace(step_min, step_max, N_BINS + 1)
bin_idx = np.digitize(step.values, edges, right=False)
bin_idx = np.clip(bin_idx - 1, 0, N_BINS - 1)      # 0..N_BINS-1

state_names = []
state_of_cell = []
for i in range(N_BINS):
    lo, hi = edges[i], edges[i + 1]
    state_names.append(f"S{i + 1}_{int(round(lo))}_{int(round(hi))}")
for b in bin_idx:
    state_of_cell.append(state_names[b])

# map each state name -> step interval
state_interval = {state_names[i]: (int(round(edges[i])), int(round(edges[i + 1])))
                  for i in range(N_BINS)}
gt_overlap = [s for s, (lo, hi) in state_interval.items()
              if hi >= GROUND_TRUTH["step_range"][0] and lo <= GROUND_TRUTH["step_range"][1]]

# --- write counts (genes x cells) ---
counts_df = pd.DataFrame(counts, index=genes, columns=cells)
counts_df.to_csv(f"{OUT_DIR}/counts.csv.gz", compression="gzip")
print(f"wrote counts.csv.gz  shape={counts_df.shape}")

# --- write samplesL ---
samples_df = pd.DataFrame({"cell": cells, "state": state_of_cell})
samples_df.to_csv(f"{OUT_DIR}/samplesL.csv", index=False)
print(f"wrote samplesL.csv  n_states={N_BINS}")

meta_out = {
    "n_cells": int(len(cells)),
    "n_genes": int(len(genes)),
    "n_bins": N_BINS,
    "step_range": [float(step_min), float(step_max)],
    "state_interval": state_interval,
    "ground_truth": GROUND_TRUTH,
    "ground_truth_states": gt_overlap,
    "transform": "none (input already log2-normalized by splatter logNormCounts)",
}
with open(f"{OUT_DIR}/meta_info.json", "w") as f:
    json.dump(meta_out, f, indent=2)
print(f"ground_truth_states = {gt_overlap}")
print("done.")
