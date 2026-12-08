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
from config import BASE as INPUT_ROOT, RESULTS  # noqa: E402

"""Build shifted-edge BioTIP state assignments for bin-phase sensitivity.

Writes only scheme-specific samplesL/state_edges/meta; the 75 MB counts
matrix is reused in place by the R runner.
"""
import os
import json
import argparse
import numpy as np
import pandas as pd

BASE = f"{INPUT_ROOT}/derived"
EXPR = f"{BASE}/simulated/expression.csv"
META = f"{BASE}/simulated/metadata.csv"
COUNTS = os.path.join(BASE, "counts.csv.gz")
OUT_ROOT = os.path.join(RESULTS, "rev2_resolution", "biotip_binsens")


def build_scheme(step, edges, state_names, offset_frac, out_dir, n_bins):
    bin_idx = np.digitize(step.values, edges, right=False) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    states = np.array(state_names)[bin_idx]
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({
        "cell": step.index,
        "state": states,
        "state_index": bin_idx + 1,
    }).to_csv(os.path.join(out_dir, "samplesL.csv"), index=False)

    sizes = pd.Series(states).value_counts().reindex(state_names).fillna(0).astype(int)
    edges_df = pd.DataFrame({
        "state_id": state_names,
        "state_index": np.arange(1, n_bins + 1),
        "lo": edges[:-1],
        "hi": edges[1:],
        "n_cells": sizes.values,
    })
    edges_df["width"] = edges_df["hi"] - edges_df["lo"]
    edges_df.to_csv(os.path.join(out_dir, "state_edges.csv"), index=False)

    meta = {
        "n_bins": n_bins,
        "offset_frac": offset_frac,
        "step_range": [float(step.min()), float(step.max())],
        "edges": [float(x) for x in edges],
        "state_names": state_names,
        "state_sizes": {s: int(sizes[s]) for s in state_names},
        "counts_path": COUNTS,
        "source_meta": META,
        "rule": ("base edges = linspace(step_min, step_max, n_bins+1); "
                 "interior edges shifted by offset_frac * bin_width; "
                 "first/last fixed at step_min/step_max"),
    }
    with open(os.path.join(out_dir, "meta_info.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"{out_dir}: n={n_bins} offset={offset_frac:+.2f} "
          f"min_state={sizes.min()} max_state={sizes.max()} "
          f"first_bin={edges[1]-edges[0]:.3f} last_bin={edges[-1]-edges[-2]:.3f}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-bins", type=int, default=20)
    ap.add_argument("--offsets", default="0,0.25,0.50,0.75")
    ap.add_argument("--out-root", default=OUT_ROOT)
    args = ap.parse_args()

    meta = pd.read_csv(META, index_col=0)
    step = meta["Step"].astype(float)
    step_min, step_max = float(step.min()), float(step.max())
    n_bins = args.n_bins
    width = (step_max - step_min) / n_bins
    base = np.linspace(step_min, step_max, n_bins + 1)
    state_names = [f"S{i:02d}" for i in range(1, n_bins + 1)]

    for off in [float(x) for x in args.offsets.split(",")]:
        edges = base.copy()
        if off != 0:
            for k in range(1, n_bins):
                edges[k] = step_min + width * (k + off)
            edges[0], edges[-1] = step_min, step_max
            if not np.all(np.diff(edges) > 0):
                raise ValueError(f"non-monotone edges at offset {off}: {edges}")
        tag = f"off{int(round(off * 100)):03d}"
        build_scheme(step, edges, state_names, off,
                     os.path.join(args.out_root, tag), n_bins)

    # also write a scheme index
    idx = []
    for off in [float(x) for x in args.offsets.split(",")]:
        tag = f"off{int(round(off * 100)):03d}"
        idx.append({"scheme_id": tag, "n_bins": n_bins, "offset_frac": off,
                    "dir": os.path.join(args.out_root, tag)})
    pd.DataFrame(idx).to_csv(os.path.join(args.out_root, "schemes.csv"), index=False)
    print("wrote", os.path.join(args.out_root, "schemes.csv"))


if __name__ == "__main__":
    main()
