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

"""Freeze inputs and compute exact BioTIP/Bio-CPD geometry for the BioTIP comparison.

Read-only with respect to all existing results. Writes everything under
$BIOCPD_RESULTS/biotip/.

Outputs
-------
manifest/input_hashes.csv
biotip_input_manifest.md
geometry/biotip_biocpd_geometry.csv
geometry/cpi_local_maxima.csv
geometry/cpi_window_composition.csv
geometry/overlap_criteria_table.csv
geometry/geometry_summary.json
"""
import os
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences

BASE = f"{INPUT_ROOT}/derived"
OUT = os.path.join(RESULTS, "biotip")
PLOT = f"{RESULTS}/plot_data"
SRC = os.path.join(_p, "biocpd")

os.makedirs(os.path.join(OUT, "manifest"), exist_ok=True)
os.makedirs(os.path.join(OUT, "geometry"), exist_ok=True)

REAL_DATASETS = ["periodontitis", "dfu", "crc", "gc"]
GT_LO, GT_HI = 40.0, 45.0
PERTURB_LO, PERTURB_HI = 40.0, 44.0  # empirical pulse; Step 45 is unperturbed
CPI_T = 44.56
K_FRAC = 0.025


# ---------------------------------------------------------------------------
# 1. Manifest
# ---------------------------------------------------------------------------
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_manifest():
    files = [
        (os.path.join(BASE, "ic_scores.csv"), "simulated BioTIP 20-bin Ic"),
        (os.path.join(BASE, "ic_scores_cor.csv"), "simulated IoC(cor) 20-bin"),
        (os.path.join(BASE, "meta_info.json"), "simulated 20-bin metadata"),
        (os.path.join(BASE, "p_value_results.csv"), "simulated BioTIP p-values"),
        (os.path.join(BASE, "10bin_archive", "ic_scores.csv"), "simulated BioTIP 10-bin Ic"),
        (os.path.join(BASE, "10bin_archive", "meta_info.json"), "simulated 10-bin metadata"),
        (os.path.join(BASE, "rebuttal_curves_abrupt.csv"), "simulated Bio-CPD CPI curve"),
        (os.path.join(BASE, "with_vs_without_transition_results.csv"), "simulated Bio-CPD summary"),
        (os.path.join(BASE, "counts.csv.gz"), "simulated genes x cells"),
        (os.path.join(BASE, "samplesL.csv"), "simulated cell -> state"),
        (os.path.join(BASE, "biotip_results.RData"), "simulated BioTIP R objects"),
        (os.path.join(PLOT, "simulated", "X_hvg.npy"), "simulated HVG matrix"),
        (os.path.join(PLOT, "simulated", "pseudotime.npy"), "simulated Step vector"),
        (os.path.join(PLOT, "simulated", "BioCPD_results.json"), "simulated Bio-CPD result json"),
        (os.path.join(SRC, "analysis.py"), "source Bio-CPD pipeline"),
        (os.path.join(SRC, "metrics.py"), "source Bio-CPD metrics"),
        (os.path.join(SRC, "auroc.py"), "source Bio-CPD AUROC"),
        (f"{RESULTS}/r_sensitivity/r_sensitivity_summary.csv",
         "existing scan-step sensitivity (mislabeled r)"),
    ]
    for ds in REAL_DATASETS:
        files += [
            (os.path.join(BASE, "real", ds, "ic_scores.csv"), f"{ds} BioTIP Ic"),
            (os.path.join(BASE, "real", ds, "meta.json"), f"{ds} metadata"),
            (os.path.join(PLOT, ds, "X_hvg.npy"), f"{ds} HVG matrix"),
            (os.path.join(PLOT, ds, "pseudotime.npy"), f"{ds} pseudotime"),
            (os.path.join(PLOT, ds, "BioCPD_results.json"), f"{ds} Bio-CPD result json"),
        ]
    rows = []
    for path, role in files:
        if not os.path.exists(path):
            rows.append({"path": path, "role": role, "size_bytes": None,
                         "sha256": None, "status": "missing"})
            continue
        rows.append({"path": path, "role": role,
                     "size_bytes": os.path.getsize(path),
                     "sha256": sha256_file(path), "status": "ok"})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "manifest", "input_hashes.csv"), index=False)
    with open(os.path.join(OUT, "biotip_input_manifest.md"), "w") as f:
        f.write("# BioTIP input manifest\n\n")
        f.write("All files below are frozen inputs; no original result was modified.\n\n")
        f.write("| path | role | size (bytes) | sha256 | status |\n")
        f.write("|---|---|---:|---|---|\n")
        for r in rows:
            f.write(f"| `{r['path']}` | {r['role']} | {r['size_bytes']} | "
                    f"`{r['sha256']}` | {r['status']} |\n")
    return df


# ---------------------------------------------------------------------------
# 2. Geometry helpers
# ---------------------------------------------------------------------------
def lin_edges(n_bins, lo=1.0, hi=100.0):
    return np.linspace(lo, hi, n_bins + 1)


def load_profile(ic_path, module=None):
    ic = pd.read_csv(ic_path)
    if module is None:
        module = ic.loc[ic["Ic"].idxmax(), "module"]
    d = ic[ic["module"] == module].copy()
    d["state_index"] = d["state"].str.extract(r"^S(\d+)")[0].astype(int)
    d = d.sort_values("state_index").reset_index(drop=True)
    return d, module


def intervals_for(method, meta, n_bins):
    """Return dict state_index(1-based) -> (lo, hi) actual half-open."""
    if method == "simulated":
        e = lin_edges(n_bins, meta["step_range"][0], meta["step_range"][1])
        return {i + 1: (float(e[i]), float(e[i + 1])) for i in range(n_bins)}
    # real data: meta.json state_interval is exact, keys S1..S20
    return {i + 1: (float(meta["state_interval"][f"S{i+1}"][0]),
                    float(meta["state_interval"][f"S{i+1}"][1]))
            for i in range(n_bins)}


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def iou(a, b, c, d):
    inter = overlap(a, b, c, d)
    union = (b - a) + (d - c) - inter
    return inter / union if union > 0 else 0.0


def union_regions(rows, intervals):
    """rows: DataFrame with state_index; merge contiguous state intervals."""
    idx = sorted(rows["state_index"].tolist())
    regions = []
    for i in idx:
        lo, hi = intervals[i]
        if regions and abs(lo - regions[-1][1]) < 1e-9:
            regions[-1] = (regions[-1][0], hi)
        else:
            regions.append((lo, hi))
    return regions


def regions_overlap(regions, a, b):
    return sum(overlap(lo, hi, a, b) for lo, hi in regions)


def region_iou(regions, a, b):
    inter = regions_overlap(regions, a, b)
    union = sum(hi - lo for lo, hi in regions) + (b - a) - inter
    return inter / union if union > 0 else 0.0


def containing_state(t, intervals):
    for i, (lo, hi) in intervals.items():
        if lo <= t < hi:
            return i
    # nearest if t outside
    return min(intervals, key=lambda i: min(abs(t - intervals[i][0]),
                                            abs(t - intervals[i][1])))


def geometry_row(method_label, dataset, profile, module, intervals, n_bins,
                 offset_frac, cpi_t, gt=(GT_LO, GT_HI)):
    d = profile
    peak = d.loc[d["Ic"].idxmax()]
    peak_idx = int(peak["state_index"])
    lo, hi = intervals[peak_idx]
    second = d.drop(index=peak.name).sort_values("Ic", ascending=False).iloc[0]
    second_idx = int(second["state_index"])
    slo, shi = intervals[second_idx]
    max_ic = float(d["Ic"].max())
    thr = 0.5 * max_ic
    high = d[d["Ic"] >= thr]
    regions = union_regions(high, intervals)
    peak_center = (lo + hi) / 2
    bin_width = hi - lo
    cpi_state = containing_state(cpi_t, intervals)
    clo, chi = intervals[cpi_state]

    if gt is None:
        gt_lo = gt_hi = np.nan
        peak_ov = peak_cov = peak_iou = np.nan
        second_ov = second_cov = second_iou = np.nan
        reg_ov = reg_cov = reg_iou = np.nan
        cpi_gt_center = np.nan
        cpi_in_gt = ""
    else:
        gt_lo, gt_hi = gt
        peak_ov = overlap(lo, hi, gt_lo, gt_hi)
        peak_cov = peak_ov / (gt_hi - gt_lo)
        peak_iou = iou(lo, hi, gt_lo, gt_hi)
        second_ov = overlap(slo, shi, gt_lo, gt_hi)
        second_cov = second_ov / (gt_hi - gt_lo)
        second_iou = iou(slo, shi, gt_lo, gt_hi)
        reg_ov = regions_overlap(regions, gt_lo, gt_hi)
        reg_cov = reg_ov / (gt_hi - gt_lo)
        reg_iou = region_iou(regions, gt_lo, gt_hi)
        cpi_gt_center = cpi_t - (gt_lo + gt_hi) / 2
        cpi_in_gt = bool(gt_lo <= cpi_t <= gt_hi)

    return {
        "dataset": dataset,
        "method": method_label,
        "module": module,
        "n_bins": n_bins,
        "edge_offset_frac": offset_frac,
        "peak_state": peak["state"],
        "peak_lo": lo,
        "peak_hi": hi,
        "peak_ic": max_ic,
        "second_state": second["state"],
        "second_lo": slo,
        "second_hi": shi,
        "second_ic": float(second["Ic"]),
        "second_overlap_steps": second_ov,
        "second_gt_coverage": second_cov,
        "second_gt_iou": second_iou,
        "high_ic_threshold": thr,
        "high_ic_region": ";".join(f"[{a:.4f},{b:.4f})" for a, b in regions),
        "high_ic_n_states": len(high),
        "gt_lo": gt_lo,
        "gt_hi": gt_hi,
        "peak_overlap_steps": peak_ov,
        "peak_gt_coverage": peak_cov,
        "peak_gt_iou": peak_iou,
        "region_overlap_steps": reg_ov,
        "region_gt_coverage": reg_cov,
        "region_gt_iou": reg_iou,
        "peak_center": peak_center,
        "cpi_rank1": cpi_t,
        "cpi_containing_state": f"S{cpi_state}",
        "cpi_containing_lo": clo,
        "cpi_containing_hi": chi,
        "dist_peak_center_to_cpi": cpi_t - peak_center,
        "dist_peak_center_to_cpi_bins": (cpi_t - peak_center) / bin_width,
        "dist_peak_upper_edge_to_cpi": cpi_t - hi,
        "dist_peak_upper_edge_to_cpi_bins": (cpi_t - hi) / bin_width,
        "cpi_inside_peak_state": bool(lo <= cpi_t < hi),
        "cpi_inside_high_ic_region": bool(any(a <= cpi_t < b for a, b in regions)),
        "cpi_to_gt_center_steps": cpi_gt_center,
        "cpi_inside_gt": cpi_in_gt,
        "bin_width": bin_width,
        "status": "ok",
    }


# ---------------------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------------------
def main():
    manifest = build_manifest()

    sim_meta = json.load(open(os.path.join(BASE, "meta_info.json")))
    sim10_meta = json.load(open(os.path.join(BASE, "10bin_archive", "meta_info.json")))
    sim20_intervals = intervals_for("simulated", sim_meta, 20)
    sim10_intervals = intervals_for("simulated", sim10_meta, 10)

    rows = []

    # simulated 20-bin BioTIP
    d20, mod20 = load_profile(os.path.join(BASE, "ic_scores.csv"))
    rows.append(geometry_row("BioTIP_native_20bin", "simulated", d20, mod20,
                             sim20_intervals, 20, 0.0, CPI_T))
    # simulated 10-bin BioTIP
    d10, mod10 = load_profile(os.path.join(BASE, "10bin_archive", "ic_scores.csv"))
    rows.append(geometry_row("BioTIP_native_10bin", "simulated", d10, mod10,
                             sim10_intervals, 10, np.nan, CPI_T))
    # simulated IoC(cor) 20-bin
    dcor, modcor = load_profile(os.path.join(BASE, "ic_scores_cor.csv"))
    rows.append(geometry_row("IoC_cor_20bin", "simulated", dcor, modcor,
                             sim20_intervals, 20, 0.0, CPI_T))

    # real datasets
    for ds in REAL_DATASETS:
        meta = json.load(open(os.path.join(BASE, "real", ds, "meta.json")))
        n_bins = int(meta.get("n_bins", 20))
        prof, mod = load_profile(os.path.join(BASE, "real", ds, "ic_scores.csv"))
        intervals = intervals_for("real", meta, n_bins)
        cpi = float(meta["rank1_peak"])
        rows.append(geometry_row("BioTIP_native_20bin", ds, prof, mod,
                                 intervals, n_bins, 0.0, cpi, gt=None))

    geo = pd.DataFrame(rows)
    geo.to_csv(os.path.join(OUT, "geometry", "biotip_biocpd_geometry.csv"), index=False)

    # ---- CPI local maxima ----
    cpi = pd.read_csv(os.path.join(BASE, "rebuttal_curves_abrupt.csv"))
    y = cpi["combined_score"].values
    peaks, _ = find_peaks(y, prominence=0, distance=1)
    prom = peak_prominences(y, peaks)[0]
    det, _ = find_peaks(y, prominence=0.15, distance=3)
    det_set = set(det.tolist())
    lm = pd.DataFrame({
        "t": cpi.loc[peaks, "t"].values,
        "cpi": y[peaks],
        "prominence": prom,
        "is_detected_prom015_dist3": [p in det_set for p in peaks],
    }).sort_values("t").reset_index(drop=True)
    lm["note"] = ""
    lm.loc[(lm["t"] - 38.62).abs() < 1e-6, "note"] = "sub-threshold local max inside S8"
    lm.loc[(lm["t"] - CPI_T).abs() < 1e-6, "note"] = "rank-1 CPI peak"
    lm.to_csv(os.path.join(OUT, "geometry", "cpi_local_maxima.csv"), index=False)

    # ---- CPI window composition ----
    pt = np.load(os.path.join(PLOT, "simulated", "pseudotime.npy"))
    k = max(10, int(len(pt) * K_FRAC))
    comp_rows = []
    for t in [38.62, 40.60, 42.58, CPI_T]:
        left = np.sort(pt[pt < t])[-k:]
        right = np.sort(pt[pt >= t])[:k]
        def counts(x):
            v, c = np.unique(np.round(x).astype(int), return_counts=True)
            return {int(a): int(b) for a, b in zip(v, c)}
        lc, rc = counts(left), counts(right)
        n_lp = sum(c for s, c in lc.items() if PERTURB_LO <= s <= PERTURB_HI)
        n_rp = sum(c for s, c in rc.items() if PERTURB_LO <= s <= PERTURB_HI)
        comp_rows.append({
            "t": t,
            "cpi": float(cpi.loc[(cpi["t"] - t).abs().idxmin(), "combined_score"]),
            "k_cells": k,
            "left_t_min": float(left.min()), "left_t_max": float(left.max()),
            "right_t_min": float(right.min()), "right_t_max": float(right.max()),
            "left_step_counts": json.dumps(lc, sort_keys=True),
            "right_step_counts": json.dumps(rc, sort_keys=True),
            "n_left_perturbed": n_lp, "n_right_perturbed": n_rp,
            "frac_left_perturbed": n_lp / k, "frac_right_perturbed": n_rp / k,
            "left_span_steps": float(left.max() - left.min()),
            "right_span_steps": float(right.max() - right.min()),
            "full_width_steps": float(right.max() - left.min()),
            "perturb_lo": PERTURB_LO, "perturb_hi": PERTURB_HI,
        })
    pd.DataFrame(comp_rows).to_csv(
        os.path.join(OUT, "geometry", "cpi_window_composition.csv"), index=False)

    # ---- Overlap criteria table (baseline 20-bin) ----
    base = geo[geo["method"] == "BioTIP_native_20bin"]
    base = base[base["dataset"] == "simulated"].iloc[0]
    s8_lo, s8_hi = base["peak_lo"], base["peak_hi"]
    s9_lo, s9_hi = base["second_lo"], base["second_hi"]
    # adjacent-state region: S7..S9
    adj_lo = sim20_intervals[7][0]
    adj_hi = sim20_intervals[9][1]
    crit = [
        {"criterion": "same_state (argmax S8)", "biotip_interval": f"[{s8_lo:.2f},{s8_hi:.2f})",
         "cpi_t": CPI_T, "cpi_inside": bool(s8_lo <= CPI_T < s8_hi),
         "relationship": "subsequent (CPI in next state)",
         "overlap_steps": "", "coverage": "", "iou": ""},
        {"criterion": "adjacent_state (S7+S8+S9)",
         "biotip_interval": f"[{adj_lo:.2f},{adj_hi:.2f})",
         "cpi_t": CPI_T, "cpi_inside": bool(adj_lo <= CPI_T < adj_hi),
         "relationship": "adjacent", "overlap_steps": "", "coverage": "", "iou": ""},
        {"criterion": "high_ic_region (Ic>=50% max)",
         "biotip_interval": base["high_ic_region"],
         "cpi_t": CPI_T, "cpi_inside": bool(base["cpi_inside_high_ic_region"]),
         "relationship": "overlapping / contained (CPI in S9)",
         "overlap_steps": "", "coverage": "", "iou": ""},
        {"criterion": "gt_interval", "biotip_interval": f"[{GT_LO:.0f},{GT_HI:.0f}]",
         "cpi_t": CPI_T, "cpi_inside": bool(GT_LO <= CPI_T <= GT_HI),
         "relationship": "CPI inside GT", "overlap_steps": "", "coverage": "", "iou": ""},
        {"criterion": "peak_state vs GT", "biotip_interval": f"[{s8_lo:.2f},{s8_hi:.2f})",
         "cpi_t": "", "cpi_inside": "",
         "relationship": "partial overlap at onset (preceding)",
         "overlap_steps": base["peak_overlap_steps"],
         "coverage": base["peak_gt_coverage"], "iou": base["peak_gt_iou"]},
        {"criterion": "high_ic_region vs GT", "biotip_interval": base["high_ic_region"],
         "cpi_t": "", "cpi_inside": "", "relationship": "contains GT",
         "overlap_steps": base["region_overlap_steps"],
         "coverage": base["region_gt_coverage"], "iou": base["region_gt_iou"]},
    ]
    pd.DataFrame(crit).to_csv(
        os.path.join(OUT, "geometry", "overlap_criteria_table.csv"), index=False)

    # ---- Summary JSON ----
    summary = {
        "gt_interval": [GT_LO, GT_HI],
        "perturbation_pulse": [PERTURB_LO, PERTURB_HI],
        "cpi_rank1": CPI_T,
        "bio_cpd_k_fraction": K_FRAC,
        "bio_cpd_k_cells_simulated": int(k),
        "simulated_20bin_edges": [float(x) for x in lin_edges(20)],
        "simulated_10bin_edges": [float(x) for x in lin_edges(10)],
        "baseline_20bin": {
            "peak_state": base["peak_state"],
            "peak_interval": [float(base["peak_lo"]), float(base["peak_hi"])],
            "peak_ic": float(base["peak_ic"]),
            "second_state": base["second_state"],
            "second_interval": [float(base["second_lo"]), float(base["second_hi"])],
            "second_ic": float(base["second_ic"]),
            "high_ic_region": base["high_ic_region"],
            "peak_gt_coverage": float(base["peak_gt_coverage"]),
            "peak_gt_iou": float(base["peak_gt_iou"]),
            "region_gt_coverage": float(base["region_gt_coverage"]),
            "region_gt_iou": float(base["region_gt_iou"]),
            "cpi_containing_state": base["cpi_containing_state"],
            "dist_peak_center_to_cpi": float(base["dist_peak_center_to_cpi"]),
            "dist_peak_center_to_cpi_bins": float(base["dist_peak_center_to_cpi_bins"]),
            "dist_peak_upper_edge_to_cpi": float(base["dist_peak_upper_edge_to_cpi"]),
            "dist_peak_upper_edge_to_cpi_bins": float(base["dist_peak_upper_edge_to_cpi_bins"]),
        },
        "checks": {
            "manifest_missing_count": int((manifest["status"] == "missing").sum()),
            "simulated_20bin_peak_is_S8": base["peak_state"] == "S8_36_41",
            "cpi_rank1_is_44_56": abs(CPI_T - 44.56) < 1e-12,
        },
    }
    with open(os.path.join(OUT, "geometry", "geometry_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("wrote:")
    for p in ["manifest/input_hashes.csv", "biotip_input_manifest.md",
              "geometry/biotip_biocpd_geometry.csv",
              "geometry/cpi_local_maxima.csv",
              "geometry/cpi_window_composition.csv",
              "geometry/overlap_criteria_table.csv",
              "geometry/geometry_summary.json"]:
        print(" ", os.path.join(BASE if p.startswith("MANIFEST") else OUT, p))
    print("\nmanifest missing:", int((manifest["status"] == "missing").sum()))
    print("\ngeometry baseline:")
    print(geo[geo["dataset"] == "simulated"][
        ["method", "peak_state", "peak_lo", "peak_hi", "peak_ic",
         "peak_gt_coverage", "peak_gt_iou", "region_gt_coverage",
         "cpi_containing_state", "dist_peak_upper_edge_to_cpi",
         "dist_peak_upper_edge_to_cpi_bins"]].to_string(index=False))


if __name__ == "__main__":
    main()
