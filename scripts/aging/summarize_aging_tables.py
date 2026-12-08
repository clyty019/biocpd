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

"""Generate summary tables for aging cohort from existing JSON results."""
import os, json
import numpy as np
import pandas as pd

OUT_DIR = f'{RESULTS}/aging'

def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def extract_row(method_id, r, category, dataset):
    auroc_list = r.get('auroc_results', [])
    rank1 = auroc_list[0] if auroc_list else {}
    t_vals = [ar.get('pseudotime') for ar in auroc_list if ar.get('pseudotime') is not None]
    oa = r.get('overall_auroc')
    if oa is None:
        oa = float('nan')
    return {
        'method_id': method_id, 'dataset': dataset, 'method_category': category,
        'n_cliff_points': r.get('n_cliff_points', 0),
        'cp_t_min': min(t_vals) if t_vals else None,
        'cp_t_max': max(t_vals) if t_vals else None,
        'rank1_pseudotime': rank1.get('pseudotime', None),
        'rank1_auroc': rank1.get('auroc', None),
        'rank1_p': rank1.get('p_value', None),
        'rank1_grade': rank1.get('grade', 'N/A'),
        'overall_auroc': oa,
    }

# =============================================================================
# Part A: Method Comparison
# =============================================================================
print("=" * 70)
print("Part A: Method Comparison")
print("=" * 70)

part_a = [
    ('Bio-CPD v3', 'BioCPD_v3.json', 'Bio-CPD'),
    ('BCP', 'BCP.json', 'change_point'),
    ('WBS', 'WBS.json', 'change_point'),
    ('ECP', 'ECP.json', 'change_point'),
    ('Rbeast', 'Rbeast.json', 'change_point'),
    ('Random Baseline', 'Random_Baseline.json', 'random'),
]

comp_rows = []
for name, fname, cat in part_a:
    r = load_json(f'{OUT_DIR}/{fname}')
    if r is None:
        print(f"  WARNING: {name} ({fname}) not found!")
        continue
    if name == 'Random Baseline':
        row = {'method_id': name, 'dataset': 'aging', 'method_category': cat,
               'n_cliff_points': 0, 'cp_t_min': None, 'cp_t_max': None,
               'rank1_pseudotime': None, 'rank1_auroc': None,
               'rank1_p': None, 'rank1_grade': 'N/A',
               'overall_auroc': r.get('overall_auroc', 0.5)}
    else:
        row = extract_row(name, r, cat, 'aging')
    comp_rows.append(row)

comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv(f'{OUT_DIR}/table_comparison.csv', index=False)
print("  -> table_comparison.csv saved")

header = f"{'Method':<20s} {'CPs':>5s} {'CP Range (age)':>22s} {'Top-1 age':>10s} {'Top-1 AUROC':>12s} {'Overall AUROC':>14s} {'Grade':>10s}"
print(header)
print("-" * len(header))
for _, row in comp_df.iterrows():
    cp = int(row['n_cliff_points']) if pd.notna(row['n_cliff_points']) else 'N/A'
    cp_range = 'N/A'
    if pd.notna(row.get('cp_t_min')) and pd.notna(row.get('cp_t_max')):
        cp_range = f"{row['cp_t_min']:.1f} - {row['cp_t_max']:.1f} yr"
    t1 = f"{row['rank1_pseudotime']:.1f}" if pd.notna(row['rank1_pseudotime']) else 'N/A'
    a1 = f"{row['rank1_auroc']:.4f}" if pd.notna(row['rank1_auroc']) else 'N/A'
    grade = row['rank1_grade'] if pd.notna(row['rank1_grade']) else 'N/A'
    oa = f"{row['overall_auroc']:.4f}" if pd.notna(row['overall_auroc']) else 'N/A'
    print(f"{row['method_id']:<20s} {str(cp):>5s} {cp_range:>22s} {t1:>10s} {a1:>12s} {oa:>14s} {grade:>10s}")

# Detailed CP listing
print("\n--- Detected Cliff Points ---")
for name, fname, cat in part_a:
    if name == 'Random Baseline':
        continue
    r = load_json(f'{OUT_DIR}/{fname}')
    if r is None:
        continue
    auroc_list = r.get('auroc_results', [])
    if not auroc_list:
        print(f"  {name}: 0 CPs")
        continue
    oa = r.get('overall_auroc')
    oa_str = f"{oa:.4f}" if oa is not None else "N/A"
    print(f"  {name} (Overall AUROC={oa_str}):")
    for ar in auroc_list:
        print(f"    Rank {ar.get('rank','?')}: age={ar.get('pseudotime',0):.1f}, "
              f"AUROC={ar.get('auroc',0):.4f}, p={ar.get('p_value',1):.2e}, {ar.get('grade','N/A')}")

# =============================================================================
# Part B: Ablation
# =============================================================================
print("\n" + "=" * 70)
print("Part B: Ablation")
print("=" * 70)

ablation_groups = [
    ('Feature', [
        ('BioCPD_v3', 'Raw HVG (default)'),
        ('AB-F1', 'PCA top 50'),
        ('AB-F2', '1D ResNet [skipped]'),
    ]),
    ('Metric', [
        ('BioCPD_v3', 'BD+WD entropy (default)'),
        ('AB-M1', 'BD only'),
        ('AB-M2', 'WD only'),
    ]),
]

abl_rows = []
for group, items in ablation_groups:
    print(f"\n  [{group}]")
    print(f"  {'Condition':<30s} {'CPs':>5s} {'Top-1 AUROC':>12s} {'Overall AUROC':>14s} {'Grade':>10s}")
    print(f"  {'-'*28}  {'-'*5}  {'-'*12}  {'-'*14}  {'-'*10}")
    for ab_id, short_name in items:
        r = load_json(f'{OUT_DIR}/{ab_id}.json')
        if r is None:
            print(f"  {short_name:<30s}  MISSING")
            continue
        auroc_list = r.get('auroc_results', [])
        cp = r.get('n_cliff_points', 0)
        t1_auroc = f"{auroc_list[0]['auroc']:.4f}" if auroc_list else 'N/A'
        grade = auroc_list[0]['grade'] if auroc_list else 'N/A'
        oa = r.get('overall_auroc')
        oa_str = f"{oa:.4f}" if oa is not None else 'skipped'
        print(f"  {short_name:<30s} {cp:>5d}  {t1_auroc:>12s}  {oa_str:>14s}  {grade:>10s}")

        row = extract_row(ab_id, r, 'ablation', 'aging')
        row['ablation_group'] = group
        row['short_name'] = short_name
        abl_rows.append(row)

abl_df = pd.DataFrame(abl_rows)
abl_df.to_csv(f'{OUT_DIR}/table_ablation.csv', index=False)
print("  -> table_ablation.csv saved")

# =============================================================================
# Summary
# =============================================================================
all_rows = comp_rows + abl_rows
summary_df = pd.DataFrame(all_rows)
summary_df = summary_df.drop_duplicates(subset=['method_id'], keep='first')
summary_df.to_csv(f'{OUT_DIR}/phase3_summary.csv', index=False)
print(f"\n  -> phase3_summary.csv: {len(summary_df)} entries")

print("\n" + "=" * 70)
print("AGING TABLES GENERATED")
print("=" * 70)
