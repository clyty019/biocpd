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

"""2x2 combined KEGG bubble plot: Row1=Periodontitis,DFU / Row2=CRC,GC — 300 DPI PDF."""
import warnings, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore')

BASE = f'{RESULTS}'

CONFIG = {
    'periodontitis': {
        'csv': f'{BASE}/periodontitis/periodontitis_rank1_KEGG_allDEG_4pct_enrichment.csv',
        'title': 'Periodontitis',
        'bubble_size': 14,
        'selected': [
            'Antigen processing and presentation',
            'Th1 and Th2 cell differentiation',
            'Hematopoietic cell lineage',
            'Th17 cell differentiation',
            'TNF signaling pathway',
            'Cellular senescence',
            'IL-17 signaling pathway',
            'Osteoclast differentiation',
        ],
    },
    'dfu': {
        'csv': f'{BASE}/dfu/dfu_rank1_KEGG_allDEG_4pct_enrichment.csv',
        'title': 'DFU',
        'bubble_size': 6,
        'selected': [
            'AGE-RAGE signaling pathway in diabetic complications',
            'HIF-1 signaling pathway',
            'TGF-beta signaling pathway',
            'Notch signaling pathway',
            'Wnt signaling pathway',
            'Cellular senescence',
            'Tight junction',
            'Focal adhesion',
        ],
    },
    'crc': {
        'csv': f'{BASE}/crc/crc_rank1_KEGG_allDEG_4pct_enrichment.csv',
        'title': 'CRC',
        'bubble_size': 3,
        'selected': [
            'Glycolysis / Gluconeogenesis',
            'HIF-1 signaling pathway',
            'TGF-beta signaling pathway',
            'p53 signaling pathway',
            'Proteoglycans in cancer',
            'Central carbon metabolism in cancer',
            'Pathways in cancer',
            'Focal adhesion',
        ],
    },
    'gc': {
        'csv': f'{BASE}/gc/gc_rank1_KEGG_allDEG_4pct_enrichment.csv',
        'title': 'GC',
        'bubble_size': 14,
        'selected': [
            'Epithelial cell signaling in Helicobacter pylori infection',
            'Bacterial invasion of epithelial cells',
            'p53 signaling pathway',
            'Apoptosis',
            'Cellular senescence',
            'Tight junction',
            'Choline metabolism in cancer',
            'Pathways in cancer',
        ],
    },
}

ORDER = ['periodontitis', 'dfu', 'crc', 'gc']


def prepare_data(cfg):
    df_all = pd.read_csv(cfg['csv'])
    df_plot = df_all[df_all['description'].isin(cfg['selected'])].copy()
    df_plot['description'] = pd.Categorical(df_plot['description'], categories=cfg['selected'], ordered=True)
    df_plot = df_plot.sort_values('description', ascending=True).reset_index(drop=True)
    df_plot['GeneRatio_num'] = df_plot['gene_ratio'].apply(lambda x: int(x.split('/')[0]) / int(x.split('/')[1]))
    df_plot['overlap_n'] = df_plot['gene_ratio'].apply(lambda x: int(x.split('/')[0]))
    return df_plot


fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

for idx, ds_name in enumerate(ORDER):
    cfg = CONFIG[ds_name]
    df_plot = prepare_data(cfg)
    n = len(df_plot)
    ax = axes[idx // 2][idx % 2]
    y = list(reversed(range(n)))

    scatter = ax.scatter(
        df_plot['GeneRatio_num'], y,
        s=df_plot['overlap_n'] * cfg['bubble_size'],
        c=df_plot['p_value'].values,
        cmap='Reds_r',
        norm=matplotlib.colors.LogNorm(
            vmin=df_plot['p_value'].min(),
            vmax=df_plot['p_value'].max()),
        edgecolors='#555555',
        linewidth=0.5,
        alpha=0.9,
        zorder=3,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(df_plot['description'].values, fontsize=8)
    ax.tick_params(axis='y', pad=4)

    ax.set_xlabel('Gene Ratio', fontsize=9)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:.2f}'))
    ax.set_xlim(0, df_plot['GeneRatio_num'].max() * 1.20)

    ax.grid(axis='y', alpha=0.12, linewidth=0.3, linestyle='--')
    ax.grid(axis='x', alpha=0.12, linewidth=0.3, linestyle='--')
    ax.set_axisbelow(True)
    for i in range(1, n):
        ax.axhline(y=i - 0.5, color='#DDDDDD', linewidth=0.3, zorder=0)

    ax.set_title(cfg['title'], fontsize=11, fontweight='bold', pad=6)

    # A/B/C/D label
    labels = 'ABCD'
    ax.text(-0.10, 1.02, labels[idx], transform=ax.transAxes,
            fontsize=13, fontweight='bold', va='bottom', ha='left')

    # Colorbar
    cbar = fig.colorbar(
        scatter, ax=ax, orientation='vertical', shrink=0.55, pad=0.03, aspect=18)
    cbar.set_label('p-value', fontsize=7, labelpad=2)
    cbar.ax.tick_params(labelsize=6)

    # Gene count legend
    legend_sizes = sorted(set(df_plot['overlap_n']))
    if len(legend_sizes) > 4:
        step = max(1, len(legend_sizes) // 4)
        legend_sizes = legend_sizes[::step][:4]
    handles = []
    for s in legend_sizes:
        handles.append(
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='#E03030', markersize=np.sqrt(s * cfg['bubble_size']),
                   label=str(s),
                   markeredgecolor='#555555', markeredgewidth=0.4))
    ax.legend(
        handles=handles, title='Gene Count', loc='upper left',
        frameon=True, framealpha=0.9,
        title_fontsize=6.5, fontsize=6,
        scatterpoints=1, handletextpad=0.6, borderpad=0.5, labelspacing=0.9,
        edgecolor='#CCCCCC',
    ).get_frame().set_linewidth(0.4)

fig.suptitle('KEGG Pathway Enrichment — Rank-1 Peak All DEGs (4% Window)',
             fontsize=13, fontweight='bold', y=0.99)
fig.tight_layout(pad=1.5, rect=[0, 0, 1, 0.96])

outpath = f'{BASE}/../combined_4datasets_KEGG_bubble_2x2.pdf'
fig.savefig(outpath, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f'Saved: {outpath}')
outpath_png = outpath.replace('.pdf', '.png')
fig.savefig(outpath_png, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f'Saved: {outpath_png}')
plt.close()
