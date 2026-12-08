#!/usr/bin/env python3
"""Sample composition along pseudotime (Figure S7).

For each of the four real datasets, cells are ordered by pseudotime and binned
into 20 equal-width bins. The relative contribution of each sample
(``orig.ident``) within a bin is the number of cells from that sample divided by
the total number of cells in the bin. The resulting composition matrix is saved
as CSV and plotted as stacked bars (2 x 2 panels).

Outputs (under $BIOCPD_RESULTS/robustness/sample_composition):
  sample_composition.csv
  Figure_sample_composition.pdf / .png
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- make repo root importable (biocpd package + config) ---
_p = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_p, "config.py")):
    _q = os.path.dirname(_p)
    if _q == _p:
        break
    _p = _q
sys.path.insert(0, _p)
from config import BASE, RESULTS  # noqa: E402

OUT = os.path.join(RESULTS, "robustness", "sample_composition")
N_BINS = 20
DATASETS = {
    "periodontitis": os.path.join(BASE, "periodontitis", "pseudotime.csv"),
    "dfu": os.path.join(BASE, "dfu", "pseudotime.csv"),
    "crc": os.path.join(BASE, "crc", "pseudotime.csv"),
    "gastric": os.path.join(BASE, "gastric", "pseudotime.csv"),
}
TITLE = {"periodontitis": "Periodontitis", "dfu": "DFU",
         "crc": "CRC", "gastric": "GC"}


def composition(meta, sample_col="orig.ident"):
    pt = pd.to_numeric(meta["Pseudotime"], errors="coerce")
    ok = pt.notna()
    pt = pt[ok].to_numpy(dtype=float)
    samples = meta.loc[ok, sample_col].astype(str).to_numpy()
    edges = np.linspace(pt.min(), pt.max(), N_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    bin_idx = np.clip(np.digitize(pt, edges) - 1, 0, N_BINS - 1)

    order = sorted(pd.unique(samples))
    label = {s: f"S{i+1}" for i, s in enumerate(order)}
    rows = []
    for b in range(N_BINS):
        m = bin_idx == b
        total = int(m.sum())
        if total == 0:
            continue
        counts = pd.Series(samples[m]).value_counts()
        for s in order:
            rows.append(dict(bin=b + 1, pseudotime_center=float(centers[b]),
                             sample=s, sample_label=label[s],
                             n_cells=int(counts.get(s, 0)),
                             fraction=float(counts.get(s, 0)) / total))
    return pd.DataFrame(rows), label


def main():
    os.makedirs(OUT, exist_ok=True)
    all_rows = []
    matrices = {}
    labels = {}
    for ds, path in DATASETS.items():
        meta = pd.read_csv(path, index_col=0)
        comp, label = composition(meta)
        comp.insert(0, "dataset", ds)
        all_rows.append(comp)
        piv = comp.pivot_table(index="bin", columns="sample_label",
                               values="fraction", fill_value=0.0)
        piv = piv.reindex(columns=[f"S{i+1}" for i in range(len(label))])
        matrices[ds] = piv
        labels[ds] = label
        print(f"[{ds}] {meta.shape[0]} cells, {len(label)} samples")

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv(os.path.join(OUT, "sample_composition.csv"), index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=False)
    for ax, ds in zip(axes.ravel(), ["periodontitis", "dfu", "crc", "gastric"]):
        piv = matrices[ds]
        x = piv.index.to_numpy()
        bottom = np.zeros(len(piv))
        cmap = plt.get_cmap("tab20")
        for j, col in enumerate(piv.columns):
            vals = piv[col].to_numpy()
            ax.bar(x, vals, bottom=bottom, width=0.85,
                   color=cmap(j % 20), linewidth=0)
            bottom += vals
        ax.set_title(TITLE[ds])
        ax.set_ylim(0, 1)
        ax.set_xlabel("Pseudotime bin")
        ax.set_ylabel("Relative sample contribution")
        ax.set_xlim(0.3, len(piv) + 0.7)
        handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(j % 20))
                   for j in range(len(piv.columns))]
        ax.legend(handles, list(piv.columns), fontsize=6, ncol=2,
                  loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "Figure_sample_composition.pdf"),
                dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "Figure_sample_composition.png"),
                dpi=300, bbox_inches="tight")
    print(f"saved {OUT}/sample_composition.csv and figure")


if __name__ == "__main__":
    main()
