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
"""2x2 combined sample-LOO figure, drawn into one figure via subplots.

Style follows combined_4datasets_KEGG_bubble_2x2.py: each dataset is drawn
directly into an equal-size subplot (plt.subplots(2,2)); a dataset title sits
above each panel and an A/B/C/D label at the top-left corner. No suptitle.

Layout: Row1 = Periodontitis, DFU / Row2 = CRC, GC.

Outputs:
  Figure_loo_sample_peaks_panel.pdf / .png
"""
import importlib.util
import os
import sys

os.environ.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = f'{RESULTS}/robustness/sample_loo'

# load 72_loo_sample_loop.py as a module (name starts with a digit, so use spec)
_spec = importlib.util.spec_from_file_location(
    'loo72', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample_loo_peaks.py'))
loo72 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loo72)

ORDER = ['periodontitis', 'dfu', 'crc', 'gc']
TITLE = {'periodontitis': 'Periodontitis', 'dfu': 'DFU',
         'crc': 'CRC', 'gc': 'GC'}

fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))

for idx, ds in enumerate(ORDER):
    res = pd.read_csv(f'{OUT}/{ds}_sample_resample_monocle.csv')
    _, _, _, _, _, r1, _, rps = loo72.load_globals(ds)
    ax = axes[idx // 2][idx % 2]
    loo72.draw_panel(ax, res, r1, rps,
                     title=TITLE[ds], panel_label='ABCD'[idx])

fig.tight_layout(pad=1.5, rect=[0, 0, 1, 0.92])
out_pdf = f'{OUT}/Figure_loo_sample_peaks_panel.pdf'
out_png = f'{OUT}/Figure_loo_sample_peaks_panel.png'
fig.savefig(out_pdf, dpi=300, bbox_inches='tight', facecolor='white',
            edgecolor='none')
fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white',
            edgecolor='none')
print(f'saved {out_pdf}\nsaved {out_png}')
