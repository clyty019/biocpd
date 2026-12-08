#!/usr/bin/env python3
"""Figure 1: Bio-CPD ablation heatmaps (feature representation and metric fusion).

Four panels, matching the manuscript:
  A  Feature representation - mean detected-cliff AUROC
  B  Metric fusion          - mean detected-cliff AUROC
  C  Feature representation - Rank-1 AUROC
  D  Metric fusion          - Rank-1 AUROC

Values are read from ``ablation_values.csv`` (the numbers reported in Tables 1
and 2). Usage:

  python scripts/ablation/plot_ablation_figure.py --out figure1.pdf
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "ablation_values.csv")

PANELS = [
    ("feature_mean", "A", "Feature representation - Mean detected-cliff AUROC"),
    ("metric_mean", "B", "CPI fusion strategy - Mean detected-cliff AUROC"),
    ("feature_rank1", "C", "Feature representation - Rank-1 AUROC"),
    ("metric_rank1", "D", "CPI fusion strategy - Rank-1 AUROC"),
]
DATASETS = ["Simulated", "Periodontitis", "DFU", "CRC", "GC"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figure1.pdf")
    args = ap.parse_args()

    df = pd.read_csv(CSV)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout="constrained")
    cmap = plt.cm.viridis
    im = None
    for ax, (key, letter, title) in zip(axes.ravel(), PANELS):
        sub = df[df["panel"] == key].set_index("row")[DATASETS]
        data = sub.to_numpy(dtype=float)
        im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0.65, vmax=1.0)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=9, fontweight="bold",
                        color="white" if v < 0.78 else "black")
        ax.set_xticks(range(len(DATASETS)))
        ax.set_xticklabels(DATASETS, fontsize=9)
        ax.set_yticks(range(len(sub.index)))
        ax.set_yticklabels(sub.index, fontsize=9)
        ax.set_title(f"{letter}  {title}", fontsize=10, fontweight="bold",
                     loc="left")

    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.02,
                 label="AUROC")
    out = args.out
    fig.savefig(out, dpi=300, bbox_inches="tight")
    if out.lower().endswith(".pdf"):
        fig.savefig(out[:-4] + ".png", dpi=300, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
