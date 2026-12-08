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

"""Summarize native and fixed-CTS BioTIP results across bin-phase schemes."""
import os
import json
import numpy as np
import pandas as pd

BASE = f"{INPUT_ROOT}/derived"
ROOT = os.path.join(RESULTS, "rev2_resolution", "biotip_binsens")
GT_LO, GT_HI = 40.0, 45.0
CPI_T = 44.56

SCHEMES = ["off000", "off025", "off050", "off075"]


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def iou(a, b, c, d):
    inter = overlap(a, b, c, d)
    union = (b - a) + (d - c) - inter
    return inter / union if union > 0 else 0.0


def load_edges(scheme):
    e = pd.read_csv(os.path.join(ROOT, scheme, "state_edges.csv"))
    return {r.state_id: (float(r.lo), float(r.hi), int(r.state_index))
            for r in e.itertuples()}


def merge_high(rows, edges):
    idx = sorted(rows["state"].tolist(), key=lambda s: edges[s][2])
    regions = []
    for s in idx:
        lo, hi, _ = edges[s]
        if regions and abs(lo - regions[-1][1]) < 1e-9:
            regions[-1] = (regions[-1][0], hi)
        else:
            regions.append((lo, hi))
    return regions


def summarize_profile(profile, edges, scheme, mode, status, error, offset):
    """profile: DataFrame with state, Ic."""
    if status != "ok" or profile is None or len(profile) == 0:
        return {
            "scheme_id": scheme, "offset_frac": offset, "mode": mode,
            "status": status, "error": error,
            "peak_state": "", "peak_lo": np.nan, "peak_hi": np.nan,
            "peak_ic": np.nan, "second_state": "", "second_ic": np.nan,
            "high_ic_region": "", "peak_gt_overlap": np.nan,
            "peak_gt_coverage": np.nan, "peak_gt_iou": np.nan,
            "region_gt_overlap": np.nan, "region_gt_coverage": np.nan,
            "region_gt_iou": np.nan, "cpi_containing_state": "",
            "cpi_in_peak_state": "", "cpi_in_high_ic_region": "",
        }
    d = profile.copy()
    d = d[d["Ic"].notna()].copy()
    if len(d) == 0:
        return summarize_profile(None, edges, scheme, mode, "failed",
                                 "all Ic NaN", offset)
    d = d.sort_values("Ic", ascending=False).reset_index(drop=True)
    peak = d.iloc[0]
    second = d.iloc[1] if len(d) > 1 else None
    plo, phi, _ = edges[peak["state"]]
    max_ic = float(peak["Ic"])
    high = d[d["Ic"] >= 0.5 * max_ic]
    regions = merge_high(high, edges)
    peak_ov = overlap(plo, phi, GT_LO, GT_HI)
    reg_ov = sum(overlap(a, b, GT_LO, GT_HI) for a, b in regions)
    reg_width = sum(b - a for a, b in regions)
    reg_iou = reg_ov / (reg_width + (GT_HI - GT_LO) - reg_ov) if reg_width else 0.0
    cpi_state = next((s for s, (lo, hi, _) in edges.items()
                      if lo <= CPI_T < hi), "")
    return {
        "scheme_id": scheme, "offset_frac": offset, "mode": mode,
        "status": status, "error": error,
        "peak_state": peak["state"], "peak_lo": plo, "peak_hi": phi,
        "peak_ic": max_ic,
        "second_state": second["state"] if second is not None else "",
        "second_ic": float(second["Ic"]) if second is not None else np.nan,
        "high_ic_region": ";".join(f"[{a:.4f},{b:.4f})" for a, b in regions),
        "peak_gt_overlap": peak_ov,
        "peak_gt_coverage": peak_ov / (GT_HI - GT_LO),
        "peak_gt_iou": iou(plo, phi, GT_LO, GT_HI),
        "region_gt_overlap": reg_ov,
        "region_gt_coverage": reg_ov / (GT_HI - GT_LO),
        "region_gt_iou": reg_iou,
        "cpi_containing_state": cpi_state,
        "cpi_in_peak_state": bool(plo <= CPI_T < phi),
        "cpi_in_high_ic_region": bool(any(a <= CPI_T < b for a, b in regions)),
    }


def read_status(scheme, mode):
    p = os.path.join(ROOT, scheme, f"run_status_{mode}.csv")
    if not os.path.exists(p):
        return "missing", ""
    r = pd.read_csv(p).iloc[0]
    return str(r.get("status", "missing")), str(r.get("error", ""))


def main():
    rows = []
    for scheme in SCHEMES:
        edges = load_edges(scheme)
        offset = float(pd.read_csv(os.path.join(ROOT, "schemes.csv"))
                       .set_index("scheme_id").loc[scheme, "offset_frac"])

        # native
        status, error = read_status(scheme, "native")
        prof = None
        ic_path = os.path.join(ROOT, scheme, "ic_scores.csv")
        if status == "ok" and os.path.exists(ic_path):
            ic = pd.read_csv(ic_path)
            best_mod = ic.loc[ic["Ic"].idxmax(), "module"]
            prof = ic[ic["module"] == best_mod][["state", "Ic"]]
        rows.append(summarize_profile(prof, edges, scheme, "native",
                                      status, error, offset))

        # fixed CTS
        status, error = read_status(scheme, "fixed_cts")
        prof = None
        fpath = os.path.join(ROOT, scheme, "fixed_module_ic.csv")
        if status == "ok" and os.path.exists(fpath):
            prof = pd.read_csv(fpath)[["state", "Ic"]]
        rows.append(summarize_profile(prof, edges, scheme, "fixed_cts",
                                      status, error, offset))

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "summary.csv"), index=False)

    # human-readable audit
    lines = ["# BioTIP bin-phase sensitivity (native + fixed CTS)", ""]
    lines.append("GT = [40,45]; CPI rank-1 = 44.56. All schemes reported, including failures.")
    lines.append("")
    cols = ["scheme_id", "offset_frac", "mode", "status", "peak_state",
            "peak_lo", "peak_hi", "peak_ic", "peak_gt_coverage",
            "peak_gt_iou", "region_gt_coverage", "region_gt_iou",
            "cpi_containing_state", "cpi_in_peak_state",
            "cpi_in_high_ic_region", "error"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in out.to_dict("records"):
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                v = f"{v:.4f}" if np.isfinite(v) else ""
            vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    with open(os.path.join(ROOT, "biotip_binsens_audit.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(out[["scheme_id", "mode", "status", "peak_state", "peak_lo",
               "peak_hi", "peak_ic", "peak_gt_coverage", "region_gt_coverage",
               "cpi_containing_state", "cpi_in_peak_state",
               "cpi_in_high_ic_region", "error"]].to_string(index=False))
    print("\nwrote", os.path.join(ROOT, "summary.csv"))
    print("wrote", os.path.join(ROOT, "biotip_binsens_audit.md"))


if __name__ == "__main__":
    main()
