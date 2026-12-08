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

"""Numbering-agnostic 5-panel BioTIP vs Bio-CPD comparison.

Each row: left = Bio-CPD CPI curve, right = BioTIP Ic profile; shared x.
Rows: simulated, periodontitis, DFU, CRC, GC. Panel letters B-F.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BASE = f"{INPUT_ROOT}/derived"
OUT = os.path.join(RESULTS, "rev2_resolution")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

ORANGE = "#eb6834"
BLUE = "#2a78d6"
GT_YELLOW = "#eda100"
PULSE_GRAY = "#898781"
INK = "#1f1f1f"
INK2 = "#52514e"
GRID = "#d9d8d4"

GT_LO, GT_HI = 40.0, 45.0
PULSE_LO, PULSE_HI = 40.0, 44.0
CPI_T = 44.56

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.7,
    "xtick.color": INK2, "ytick.color": INK2,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

REAL = [("periodontitis", "Periodontitis", "C"), ("dfu", "DFU", "D"),
        ("crc", "CRC", "E"), ("gc", "GC", "F")]


def style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.5, alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def load_profile(path, edges):
    ic = pd.read_csv(path)
    mod = ic.loc[ic["Ic"].idxmax(), "module"]
    d = ic[ic["module"] == mod].copy()
    d["idx"] = d["state"].str.extract(r"^S(\d+)")[0].astype(int)
    d = d.sort_values("idx").reset_index(drop=True)
    vals = np.zeros(len(edges) - 1)
    for r in d.itertuples():
        vals[int(r.idx) - 1] = float(r.Ic)
    peak = d.loc[d["Ic"].idxmax()]
    return edges, vals, mod, peak


def build_figure():
    fig, axes = plt.subplots(5, 2, figsize=(10.0, 13.0), sharex="row")
    fig.subplots_adjust(left=0.10, right=0.90, top=0.96, bottom=0.06,
                        hspace=0.42, wspace=0.22)

    # ---------------- simulated ----------------
    ax_cpi, ax_ic = axes[0]
    c = pd.read_csv(os.path.join(OUT, "cpi_curves", "simulated.csv"))
    e = np.linspace(1.0, 100.0, 21)
    ee, v, mod, peak = load_profile(os.path.join(BASE, "ic_scores.csv"), e)
    ic_lo, ic_hi = ee[7], ee[8]  # S8
    ic2_lo, ic2_hi = ee[8], ee[9]  # S9
    for ax in (ax_cpi, ax_ic):
        ax.axvspan(GT_LO, GT_HI, color=GT_YELLOW, alpha=0.16, lw=0, zorder=0)
        ax.axvspan(PULSE_LO, PULSE_HI, color=PULSE_GRAY, alpha=0.20, lw=0, zorder=0)
        ax.set_xlim(30, 55)
    ax_cpi.plot(c["t"], c["combined_score"], color=ORANGE, lw=1.4)
    ax_cpi.axvline(CPI_T, color=ORANGE, ls="--", lw=1.0)
    ax_cpi.set_ylim(0, 1.08)
    ax_cpi.set_ylabel("CPI")
    ax_cpi.tick_params(labelbottom=False)
    ax_cpi.set_title("Simulated", loc="left", color=INK)
    ax_cpi.text(0.99, 1.02, "B", transform=ax_cpi.transAxes, fontsize=12,
                fontweight="bold", va="bottom", ha="right")
    ax_cpi.annotate("CPI 44.56", xy=(CPI_T, 1.0), xytext=(46.0, 0.80),
                    fontsize=7.5, color=INK,
                    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    style(ax_cpi)
    ax_ic.axvspan(ic_lo, ic_hi, color=BLUE, alpha=0.10, lw=0, zorder=0)
    ax_ic.axvspan(ic2_lo, ic2_hi, color=BLUE, alpha=0.045, lw=0, zorder=0)
    ax_ic.stairs(v, ee, color=BLUE, lw=1.6)
    ax_ic.axvline(CPI_T, color=ORANGE, ls="--", lw=1.0)
    ax_ic.text((ic_lo + ic_hi) / 2, 0.98,
               f"S8 [35.65, 40.60) · Ic {peak['Ic']:.3f}",
               ha="center", va="bottom", fontsize=7.2, color=BLUE,
               fontweight="bold")
    ax_ic.text((ic2_lo + ic2_hi) / 2, 0.86,
               f"S9 [40.60, 45.55) · Ic {v[8]:.3f}",
               ha="center", va="bottom", fontsize=7.2, color=BLUE,
               fontweight="bold")
    ax_ic.set_ylim(0, 1.05)
    ax_ic.set_ylabel("BioTIP Ic")
    style(ax_ic)

    # ---------------- real ----------------
    for row, (ds, label, letter) in enumerate(REAL, start=1):
        ax_cpi, ax_ic = axes[row]
        c = pd.read_csv(os.path.join(OUT, "cpi_curves", f"{ds}.csv"))
        meta = json.load(open(os.path.join(BASE, "real", ds, "meta.json")))
        edges = np.array([meta["state_interval"][f"S{i}"][0] for i in range(1, 21)] +
                         [meta["state_interval"]["S20"][1]])
        ee, v, mod, peak = load_profile(
            os.path.join(BASE, "real", ds, "ic_scores.csv"), edges)
        rank1 = float(meta["rank1_peak"])
        ax_cpi.plot(c["t"], c["combined_score"], color=ORANGE, lw=1.2)
        ax_cpi.axvline(rank1, color=ORANGE, ls="--", lw=1.0)
        ax_cpi.set_ylim(0, max(1.05, float(c["combined_score"].max()) * 1.08))
        ax_cpi.set_ylabel("CPI")
        ax_cpi.tick_params(labelbottom=False)
        ax_cpi.set_title(label, loc="left", color=INK)
        ax_cpi.text(0.99, 1.02, letter, transform=ax_cpi.transAxes, fontsize=12,
                    fontweight="bold", va="bottom", ha="right")
        xmin, xmax = float(c["t"].min()), float(c["t"].max())
        m = 0.03 * (xmax - xmin)
        ax_cpi.set_xlim(xmin - m, xmax + m)
        ax_cpi.xaxis.set_major_locator(MaxNLocator(5))
        style(ax_cpi)

        pk = int(peak["idx"]) - 1
        ax_ic.axvspan(edges[pk], edges[pk + 1], color=BLUE, alpha=0.12,
                      lw=0, zorder=0)
        ax_ic.stairs(v, ee, color=BLUE, lw=1.4)
        ax_ic.axvline(rank1, color=ORANGE, ls="--", lw=1.0)
        ax_ic.set_ylim(0, float(v.max()) * 1.12 if v.max() > 0 else 1.0)
        ax_ic.set_ylabel("BioTIP Ic")
        ax_ic.text(0.99, 0.97, f"{peak['state']} · Ic {peak['Ic']:.2f}",
                   transform=ax_ic.transAxes, ha="right", va="top",
                   fontsize=7.5, color=BLUE)
        style(ax_ic)

    axes[-1, 0].set_xlabel("Pseudotime")
    axes[-1, 1].set_xlabel("Pseudotime")
    pdf = os.path.join(FIG, "Figure_BioTIP_vs_BioCPD_resolution.pdf")
    png = os.path.join(FIG, "Figure_BioTIP_vs_BioCPD_resolution.png")
    fig.savefig(pdf, dpi=300, facecolor="white")
    fig.savefig(png, dpi=300, facecolor="white")
    print("saved", pdf)
    print("saved", png)
    return fig


if __name__ == "__main__":
    build_figure()
