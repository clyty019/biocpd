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
"""SAMPLE-level leave-one-out resampling summary + anonymised figure.

One resample per orig.ident sample (subset = all cells except that sample),
Monocle2 trajectory re-inferred from scratch per subset (63_run_monocle_gc.R),
then cliff detection repeated with the SAME pipeline and parameters as the
main text (sliding_window_scan -> entropy-weighted CPI -> find_cliff_peaks).

Outputs (per dataset <d>):
  <d>_sample_resample_monocle.csv   per-subset summary
  Figure_<d>_loo_sample_peaks.pdf   LOO figure (x = sample1..N, anonymised)
  Figure_<d>_loo_sample_peaks.png   300 dpi preview

Usage:
  python3 72_loo_sample_loop.py --dataset <gc|periodontitis|dfu|crc> [--fig-only]
"""
import argparse
import json
import os
import re
import sys

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from multiprocessing import get_context

# (package importable)
from biocpd.analysis import sliding_window_scan, compute_combined_score, find_cliff_peaks

OUT = f'{RESULTS}/robustness/sample_loo'
PLOT = f'{RESULTS}/plot_data'

CONFIG = {
    'gc': dict(
        plot='gc', res_dir=f'{OUT}/resample_sample/gc',
        meta=f'{BASE}/gastric/pseudotime.csv'),
    'periodontitis': dict(
        plot='periodontitis', res_dir=f'{OUT}/resample_sample/periodontitis',
        meta=f'{BASE}/periodontitis/pseudotime.csv'),
    'dfu': dict(
        plot='dfu', res_dir=f'{OUT}/resample_sample/dfu',
        meta=f'{BASE}/dfu/pseudotime.csv'),
    'crc': dict(
        plot='crc', res_dir=f'{OUT}/resample_sample/crc',
        meta=f'{BASE}/crc/pseudotime.csv'),
}
TOL = 0.15


def load_globals(ds):
    cfg = CONFIG[ds]
    X = np.load(f'{PLOT}/{cfg["plot"]}/X_hvg.npy').astype(np.float32)
    PT = np.load(f'{PLOT}/{cfg["plot"]}/pseudotime.npy').astype(np.float64)
    meta = pd.read_csv(cfg['meta'], index_col=0)
    bc2row = {bc: i for i, bc in enumerate(meta.index)}
    ref_pt_by_bc = dict(zip(meta.index, PT))

    # reference peaks are deterministic; cache them so figure-only reruns are fast
    span = PT.max() - PT.min()
    cache = os.path.join(OUT, f'ref_peaks_{ds}.json')
    peaks_t = None
    if os.path.exists(cache):
        with open(cache) as fh:
            c = json.load(fh)
        if abs(c.get('span', -1.0) - span) < 1e-9:
            peaks_t = c['peaks_t']          # kept in detector rank order
    if peaks_t is None:
        df_ref = sliding_window_scan(X, PT, step_ratio=0.02, safe_margin_ratio=0.02,
                                     min_cells_ratio=0.025, random_state=42)
        df_ref, _, _ = compute_combined_score(df_ref)
        peaks_ref = find_cliff_peaks(df_ref, prominence=0.15, distance=3)
        if peaks_ref is None or len(peaks_ref) < 2:
            raise RuntimeError(f'{ds}: <2 reference peaks, cannot draw rank-1/2 lines')
        peaks_t = list(peaks_ref['t'])
        with open(cache, 'w') as fh:
            json.dump({'peaks_t': peaks_t, 'span': span}, fh)
    if len(peaks_t) < 2:
        raise RuntimeError(f'{ds}: <2 reference peaks, cannot draw rank-1/2 lines')
    ref_t_norm = float(peaks_t[0] / span)
    ref_rank2_norm = float(peaks_t[1] / span)
    ref_peaks_norm = sorted(float(t / span) for t in peaks_t)
    print(f'[{ds}] ref rank-1 norm={ref_t_norm:.4f} rank-2 norm={ref_rank2_norm:.4f} '
          f'peaks={[round(p, 3) for p in ref_peaks_norm]}', flush=True)
    return X, PT, meta, bc2row, ref_pt_by_bc, ref_t_norm, ref_rank2_norm, ref_peaks_norm


# module-level state set before the Pool (fork inherits it)
RES_DIR = None
BC2ROW = None
REF_PT_BY_BC = None
REF_T_NORM = None
REF_PEAKS_NORM = None


def process_subset(csv_name):
    sid = re.fullmatch(r'pseudo_(\d+)\.csv', csv_name).group(1)
    sub = pd.read_csv(os.path.join(RES_DIR, csv_name), index_col=0)
    sub.columns = [c.strip('"') for c in sub.columns]
    ptcol = [c for c in sub.columns if 'seudotime' in c][0]
    barcodes = list(sub.index)
    pt_sub = sub[ptcol].astype(float).values
    keep = np.array([b in BC2ROW for b in barcodes])
    if keep.sum() < 200:
        return dict(subset_id=f'subset_{sid}', n_cells=int(keep.sum()),
                    spearman_rho=None, flipped=None, n_peaks=0, rank1_norm_t=None,
                    rank1_conf=None, all_peaks_norm_t='', recovered_rank1=0,
                    recovered_any=0, rank1_near_table4=0)
    barcodes = np.array(barcodes)[keep]
    rows = np.array([BC2ROW[b] for b in barcodes])
    pt_sub = pt_sub[keep]

    ref_pt = np.array([REF_PT_BY_BC[b] for b in barcodes])
    rho, _ = spearmanr(pt_sub, ref_pt)
    flipped = bool(rho < 0)
    if flipped:
        pt_sub = pt_sub.max() + pt_sub.min() - pt_sub
    pt_norm = (pt_sub - pt_sub.min()) / (pt_sub.max() - pt_sub.min())

    X_sub = X_ref[rows]
    df_res = sliding_window_scan(X_sub, pt_norm, step_ratio=0.02,
                                 safe_margin_ratio=0.02, min_cells_ratio=0.025,
                                 random_state=42)
    df_res, _, _ = compute_combined_score(df_res)
    peaks = find_cliff_peaks(df_res, prominence=0.15, distance=3)

    n_peaks = len(peaks)
    if n_peaks:
        rank1 = peaks.iloc[0]
        rank1_t = float(rank1['t'])
        rank1_conf = float(rank1['CPI'])
        all_peaks_t = peaks['t'].tolist()
    else:
        rank1_t = rank1_conf = np.nan
        all_peaks_t = []

    recovered_r1 = (not np.isnan(rank1_t)) and abs(rank1_t - REF_T_NORM) <= TOL
    recovered_any = any(abs(t - REF_T_NORM) <= TOL for t in all_peaks_t)
    rank1_near_table4 = (not np.isnan(rank1_t)) and any(
        abs(rank1_t - p) <= TOL for p in REF_PEAKS_NORM)

    return dict(
        subset_id=f'subset_{sid}', n_cells=int(keep.sum()),
        spearman_rho=round(float(rho), 3), flipped=int(flipped),
        n_peaks=n_peaks,
        rank1_norm_t=round(rank1_t, 4) if n_peaks else None,
        rank1_conf=round(rank1_conf, 4) if n_peaks else None,
        all_peaks_norm_t=';'.join(f'{t:.3f}' for t in all_peaks_t),
        recovered_rank1=int(recovered_r1), recovered_any=int(recovered_any),
        rank1_near_table4=int(rank1_near_table4),
    )


def finalize(ds, res_dir, csv_out, res):
    comp = pd.read_csv(os.path.join(res_dir, 'subsets_summary.csv'))
    overlap = [c for c in comp.columns if c in res.columns and c != 'subset_id']
    res = res.merge(comp.drop(columns=overlap), on='subset_id', how='left')
    res = res.sort_values('subset_id', key=lambda s: s.str.split('_').str[1].astype(int))
    res.to_csv(csv_out, index=False)
    n = len(res)
    n_rec = int(res.recovered_rank1.sum())
    n_near = int(res.rank1_near_table4.sum())
    n_any = int(res.recovered_any.sum())
    print(f'\n[{ds}] sample-LOO n={n}  rank-1@rank-1={n_rec} ({n_rec/n:.0%})  '
          f'any-peak@rank-1={n_any} ({n_any/n:.0%})  rank1@any-Table4-peak={n_near} '
          f'({n_near/n:.0%})\nsaved {csv_out}')
    return res


def main(ds, fig_only):
    cfg = CONFIG[ds]
    res_dir = cfg['res_dir']
    csv_out = f'{OUT}/{ds}_sample_resample_monocle.csv'

    if fig_only:
        res = pd.read_csv(csv_out)
        res = finalize(ds, res_dir, csv_out, res)
        _, _, _, _, _, r1, r2, rps = load_globals(ds)
        make_figure(ds, res, r1, rps)
        return

    X, PT, meta, bc2row, ref_pt_by_bc, r1, r2, rps = load_globals(ds)
    global X_ref, PT_REF, RES_DIR, BC2ROW, REF_PT_BY_BC, REF_T_NORM, REF_PEAKS_NORM
    X_ref, PT_REF = X, PT
    RES_DIR, BC2ROW, REF_PT_BY_BC, REF_T_NORM, REF_PEAKS_NORM = (
        res_dir, bc2row, ref_pt_by_bc, r1, rps)

    csvs = sorted(n for n in os.listdir(res_dir) if re.fullmatch(r'pseudo_(\d+)\.csv', n))
    print(f'{len(csvs)} resample pseudotime csvs found', flush=True)
    ctx = get_context('fork')
    rows = []
    with ctx.Pool(min(12, len(csvs))) as pool:
        for row in pool.map(process_subset, csvs):
            rows.append(row)
            print(f"[{row['subset_id']}] cells={row['n_cells']} "
                  f"rho={row['spearman_rho']} flip={row['flipped']} "
                  f"peaks={row['n_peaks']} rank1_norm_t={row['rank1_norm_t']} "
                  f"rec={row['recovered_rank1']}", flush=True)
    res = pd.DataFrame(rows)
    res = finalize(ds, res_dir, csv_out, res)
    make_figure(ds, res, r1, rps)


def draw_panel(ax, res, ref_t_norm, ref_peaks_norm,
               xlabel='Leave-one-sample-out subset (removed sample, anonymised)',
               title=None, panel_label=None):
    """Draw one sample-LOO panel into the given axes (reusable for 2x2).

    All drawing lives here so the single-dataset figures and the combined
    2x2 panel figure (74_combine_loo_panels.py) share identical styling.
    Lines: rank-1 black dashed, every other full-data peak plain gray dashed
    (rank-2 gets no special treatment). Points: uniform color.
    """
    from matplotlib.lines import Line2D

    C_PT, C_MAIN, C_MIN, INK = '#2E86C1', '#111111', '#B3B6B7', '#111111'
    n = len(res)
    n_rec = int(res.recovered_rank1.sum())
    n_any = int(res.recovered_any.sum())

    # reference lines: rank-1 black dashed; all other full peaks gray dashed
    ax.axhline(ref_t_norm, color=C_MAIN, ls='--', lw=1.3, zorder=2)
    for p in ref_peaks_norm:
        if abs(p - ref_t_norm) < 1e-9:
            continue
        ax.axhline(p, color=C_MIN, ls='--', lw=1.0, zorder=2)

    xpos = np.arange(n)
    for i, (_, r) in enumerate(res.iterrows()):
        t = r['rank1_norm_t']
        if pd.isna(t):
            continue
        # thin connector from the rank-1 point down/up to its nearest full peak
        yp = min(ref_peaks_norm, key=lambda p: abs(p - t))
        if abs(yp - t) <= 0.30:
            ax.plot([xpos[i], xpos[i]], [yp, t], color=C_MIN, lw=0.7,
                    alpha=0.6, zorder=2)
            ax.scatter([xpos[i]], [yp], marker='D', s=20, facecolors='none',
                       edgecolors=C_MIN, linewidths=0.8, zorder=3)
        ax.scatter([xpos[i]], [t], s=58, zorder=4, facecolors=C_PT,
                   edgecolors=INK, linewidths=0.9)

    ax.text(0.985, 0.04,
            f'peak at full rank-1 ({ref_t_norm:.2f}), any rank:  {n_any}/{n}'
            f'\nrank-1 at full rank-1:  {n_rec}/{n}',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, color=INK)

    ax.set_xlim(-0.62, n - 0.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f'sample{i+1}' for i in range(n)], rotation=45, ha='right',
                       fontsize=7.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Peak position')
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)

    handles = [
        Line2D([], [], ls='--', color=C_MAIN, lw=1.3, label='full rank-1'),
        Line2D([], [], ls='--', color=C_MIN, lw=1.0, label='other full ranks'),
    ]
    ax.legend(handles=handles, loc='upper left', frameon=False, fontsize=7.5)

    if title is not None:
        ax.set_title(title, fontsize=11, fontweight='bold', pad=6)
    if panel_label is not None:
        # panel letter sits in the top strip reserved by tight_layout(rect=[...]);
        # raised to 1.10 so it clears the title and never touches the plot frame
        ax.text(-0.10, 1.10, panel_label, transform=ax.transAxes,
                fontsize=13, fontweight='bold', va='bottom', ha='left')


def make_figure(ds, res, ref_t_norm, ref_peaks_norm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(res)
    fig_w = max(8.0, 0.5 * n + 2.6)
    fig, ax = plt.subplots(figsize=(fig_w, 4.4))
    draw_panel(ax, res, ref_t_norm, ref_peaks_norm)
    fig.tight_layout()
    fig.savefig(f'{OUT}/Figure_{ds}_loo_sample_peaks.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT}/Figure_{ds}_loo_sample_peaks.png', dpi=300, bbox_inches='tight')
    print(f'[{ds}] saved Figure_{ds}_loo_sample_peaks.pdf/.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=sorted(CONFIG))
    ap.add_argument('--fig-only', action='store_true')
    a = ap.parse_args()
    main(a.dataset, a.fig_only)
