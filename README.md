# Biological Cliff Point Detector (Bio-CPD)

**Bio-CPD: A Distributional Divergence-based Framework for Single-cell Trajectory Analysis**

Reproduction code for the manuscript analyses: controlled simulations,
ablation, parameter sensitivity, robustness checks, benchmarking against
change-point / distributional / critical-transition methods, permutation-based
significance, GC spatial mapping, aging-cohort analysis, and exploratory
pathway characterization.

The method is the `biocpd` Python package (v0.3.1, included). API documentation
is in `docs/TUTORIAL.md`.

---

## Repository layout

```
Bio-CPD/
├── biocpd/                     # Bio-CPD package (v0.3.1)
├── config.py                   # BIOCPD_ROOT / BIOCPD_RESULTS
├── scripts/
│   ├── run_biocpd.py           # generic entry point (any AnnData + pseudotime)
│   ├── simulations/            # controlled simulations + Table S1 metrics
│   ├── ablation/               # feature / metric ablation (CRC, GC runners)
│   ├── sensitivity/            # δ, scan step, ε, Ledoit–Wolf, PCA dimension, window
│   ├── robustness/             # Slingshot, sample-grouped AUROC
│   ├── benchmarks/             # CP methods, MVD, ED; biotip/ subfolder
│   ├── permutation/            # permutation null + BH-FDR
│   ├── spatial_mapping/        # GC RCTD spatial mapping (Figure 5)
│   ├── aging/                  # cell-level + donor pseudobulk + peak-location
│   └── exploratory_kegg/       # rank-1 DE + KEGG enrichment (Figure 4)
├── data/README.md
├── results/README.md
├── requirements.txt
├── R_packages.md
├── SETUP.md
├── LICENSE
└── docs/
```

Data are read from `$BIOCPD_ROOT` (default `./workspace`); outputs go to
`$BIOCPD_RESULTS` (default `./results`). See `SETUP.md`.

---

## Installation

```bash
pip install -r requirements.txt
pip install -e .        # installs the biocpd package

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

R packages: `R_packages.md`.

---

## Quick start

```bash
python scripts/run_biocpd.py \
  --h5ad "$BIOCPD_ROOT/periodontitis/expression.h5ad" \
  --time-col Pseudotime --n-hvg 2000 \
  --out "$BIOCPD_RESULTS/periodontitis"
# or a CSV matrix + metadata:
python scripts/run_biocpd.py \
  --csv  "$BIOCPD_ROOT/simulated/expression.csv" \
  --meta "$BIOCPD_ROOT/simulated/metadata.csv" \
  --time-col Step --out "$BIOCPD_RESULTS/simulated"
```

Outputs: `BioCPD_results.json`, `BioCPD_peaks.csv`,
`cliff_point_<i>_barcodes.csv`, `cpi_curve.pdf`, plus `X_hvg.npy` and
`pseudotime.npy` for downstream scripts.

---

## Analysis index

`$ROOT` = `$BIOCPD_ROOT`; `$RES` = `$BIOCPD_RESULTS`.

### Simulations — Figure S1, Table S1
| Analysis | Script | Outputs |
|---|---|---|
| Single abrupt transition (GT Steps 40–45) | `scripts/simulations/simulate_single_transition.R` | `$ROOT/simulated/{expression,metadata}.csv` |
| Smooth control (no transition) | `scripts/simulations/simulate_smooth_control.R` | `$ROOT/simulated/{smooth_expression,smooth_metadata}.csv` |
| Three abrupt transitions (GT 17/42/72) | `scripts/simulations/simulate_multiple_transitions.R` | `$ROOT/simulated/{multiple_expression,multiple_metadata}.csv` |
| Derived 1D signal / PCA for CP baselines | `scripts/simulations/prep_signal_1d.py` | `$RES/simulated/*` |
| Abrupt vs smooth CPI / absolute BD-WD (Figure S1) | `scripts/simulations/run_transition_comparison.py`, `plot_absolute_bd_wd.py` | figures, summary |
| Precision/recall/location error (Table S1) | `scripts/simulations/scan_multiple_transitions.py` | `$RES/simulated/multiple_transition_*` |
| BioTIP input formatting | `scripts/simulations/prep_biotip_input.py` | `$ROOT/derived/*` |

### Ablation — Figure 1, Tables 1–2
| Analysis | Script |
|---|---|
| Feature (raw HVG vs PCA-50) and metric (BD+WD entropy / equal / BD / WD) ablation, any dataset | `scripts/ablation/run_dataset_ablation.py` |
| Dataset-specific runners (benchmark + ablation) for CRC / GC | `scripts/ablation/run_crc_ablation.py`, `run_gc_ablation.py` |
| Figure 1 heatmaps | `scripts/ablation/plot_ablation_figure.py` (+ `scripts/ablation/ablation_values.csv`) |

### Parameter sensitivity — Figures S2–S5, Tables S2–S4
| Analysis | Script |
|---|---|
| AUROC neighbourhood δ (5–15%) | `scripts/sensitivity/delta_sensitivity.py` |
| Scan step r (0.01–0.05) | `scripts/sensitivity/scan_step_sensitivity.py` |
| Covariance ridge ε (10⁻⁶–10⁻²) | `scripts/sensitivity/covariance_epsilon.py` |
| Ledoit–Wolf covariance | `scripts/sensitivity/ledoit_wolf.py` |
| PCA dimensionality (20–500) | `scripts/sensitivity/pca_dimension.py` |

### Robustness — Figures S6–S8, Tables S5–S6
| Analysis | Script |
|---|---|
| Alternative trajectory (Slingshot) — Figure S6, Table S5 | `scripts/robustness/run_slingshot.R`, `run_biocpd_slingshot.py` |
| Sample composition along pseudotime — Figure S7 | `scripts/robustness/sample_composition.py` |
| Leave-one-sample-out trajectory reconstruction — Figure S8 | `scripts/robustness/prep_sample_loo.py`, `sample_loo_monocle.R`, `sample_loo_peaks.py`, `combine_loo_panels.py` |
| Sample-grouped AUROC — Table S6 | `scripts/robustness/grouped_auroc.py` |

### Benchmarking — Figures 2–3, Tables 3–4
| Analysis | Script |
|---|---|
| Change-point baselines (BCP, WBS, ECP, Rbeast) | `scripts/benchmarks/run_cp_methods.R` |
| Score CP outputs (AUROC JSON) | `scripts/benchmarks/assemble_cp_results.py` |
| Mean-vector-distance baseline | `scripts/benchmarks/run_mvd_baseline.py` |
| Energy-distance baseline | `scripts/benchmarks/run_energy_distance_baseline.py` |
| BioTIP / Ic on simulated data | `scripts/benchmarks/biotip/run_biotip_simulated.R`, `run_ioc_simulated.R` |
| BioTIP / Ic on real datasets | `scripts/benchmarks/biotip/run_biotip_generic.R`, `run_ioc_cor_generic.R` |
| BioTIP–Bio-CPD exact interval geometry | `scripts/benchmarks/biotip/biotip_geometry.py` |
| BioTIP vs Bio-CPD figure | `scripts/benchmarks/biotip/figure_biotip_vs_biocpd.py` |

### Permutation — Table 5
| Analysis | Script |
|---|---|
| Peak-level permutation null + BH-FDR | `scripts/permutation/permutation_null.py` (or `biocpd.permutation_peak_pvalues`) |

### Spatial mapping — Figure 5 (GC only)
RCTD deconvolution of the **gastric cancer** scRNA atlas (GSE167297) onto GC
Visium sections (GSE251950), using ±3%, ±4% and ±5% pseudotime neighbourhoods.

| Analysis | Script |
|---|---|
| Extract cliff-point cells (±3%, ±5%) | `scripts/spatial_mapping/extract_cliff_cells_pct.py` |
| RCTD, default ±4% | `scripts/spatial_mapping/rank1_rctd_analysis.R` |
| RCTD, ±3% / ±5% | `scripts/spatial_mapping/run_rctd_3pct.R`, `run_rctd_5pct.R` |
| Re-plot spatial weights | `scripts/spatial_mapping/replot_rctd.R` |

### Aging cohort — Figure 6
| Analysis | Script |
|---|---|
| Cell-level cliff detection | `scripts/aging/run_aging.py` |
| Donor pseudobulk AUROC + bootstrap CI | `scripts/aging/run_aging_pseudobulk.py` |
| Donor peak-location bootstrap | `scripts/aging/run_aging_peakloc.py` |
| Cohort metadata / composition | `scripts/aging/run_aging_metadata.py` |

### Exploratory pathway characterization — Figure 4, Figure S9
| Analysis | Script |
|---|---|
| Rank-1 DE + KEGG (four disease datasets) | `scripts/exploratory_kegg/rank1_de_kegg.py` |
| DFU Bio-CPD-only cliff points + KEGG (Figure S9) | `scripts/exploratory_kegg/dfu_biocpd_only_de_kegg.py` |
| Combined 2×2 KEGG bubble figure | `scripts/exploratory_kegg/plot_combined_2x2_bubble.py` |

---

## Reproduction order

```bash
# 0. environment
export BIOCPD_ROOT=/path/to/workspace BIOCPD_RESULTS=/path/to/results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. simulations
Rscript scripts/simulations/simulate_single_transition.R
Rscript scripts/simulations/simulate_smooth_control.R
Rscript scripts/simulations/simulate_multiple_transitions.R
python  scripts/simulations/prep_signal_1d.py
python  scripts/simulations/scan_multiple_transitions.py
python  scripts/simulations/run_transition_comparison.py

# 2. benchmark baselines (simulated)
Rscript scripts/benchmarks/run_cp_methods.R
python  scripts/benchmarks/assemble_cp_results.py
python  scripts/benchmarks/run_mvd_baseline.py
python  scripts/benchmarks/run_energy_distance_baseline.py
Rscript scripts/benchmarks/biotip/run_biotip_simulated.R
Rscript scripts/benchmarks/biotip/run_ioc_simulated.R

# 3. real datasets (Bio-CPD side)
for ds in periodontitis dfu; do
  python scripts/run_biocpd.py --h5ad "$BIOCPD_ROOT/${ds}/expression.h5ad" \
      --time-col Pseudotime --out "$BIOCPD_RESULTS/$ds"
done
# feature/metric ablation (Tables 1-2)
python scripts/ablation/run_dataset_ablation.py --dataset simulated \
  --csv "$BIOCPD_ROOT/simulated/expression.csv" --meta "$BIOCPD_ROOT/simulated/metadata.csv" --time-col Step
for ds in periodontitis dfu crc gastric; do
  python scripts/ablation/run_dataset_ablation.py --dataset "$ds" \
    --h5ad "$BIOCPD_ROOT/$ds/expression.h5ad" --time-col Pseudotime
done
python scripts/ablation/plot_ablation_figure.py --out "$BIOCPD_RESULTS/ablation/Figure1.pdf"

# 4. permutation
python scripts/permutation/permutation_null.py

# 5. sensitivity
python scripts/sensitivity/delta_sensitivity.py
python scripts/sensitivity/scan_step_sensitivity.py
python scripts/sensitivity/covariance_epsilon.py
python scripts/sensitivity/ledoit_wolf.py
python scripts/sensitivity/pca_dimension.py

# 6. robustness
python scripts/robustness/grouped_auroc.py
python scripts/robustness/sample_composition.py
# leave-one-sample-out (Figure S8): prep -> per-subset Monocle2 -> peaks -> combined panel
for ds in periodontitis dfu crc gc; do
  python scripts/robustness/prep_sample_loo.py --dataset "$ds"
done
# re-infer Monocle2 for each subset; pass the dataset's full-data CellDataSet:
#   Rscript scripts/robustness/sample_loo_monocle.R <subset_id> \
#     "$BIOCPD_RESULTS/robustness/sample_loo/resample_sample/<ds>" <full_cds.RDS> RDS
for ds in periodontitis dfu crc gc; do
  python scripts/robustness/sample_loo_peaks.py --dataset "$ds"
done
python scripts/robustness/combine_loo_panels.py

# 7. spatial mapping (GC)
python scripts/spatial_mapping/extract_cliff_cells_pct.py
Rscript scripts/spatial_mapping/rank1_rctd_analysis.R
Rscript scripts/spatial_mapping/run_rctd_3pct.R
Rscript scripts/spatial_mapping/run_rctd_5pct.R

# 8. aging
python scripts/aging/run_aging.py
python scripts/aging/run_aging_pseudobulk.py
python scripts/aging/run_aging_peakloc.py
python scripts/aging/run_aging_metadata.py
```

Individual scripts document their own arguments in the module docstring.

---

## Reproducibility notes

- Fixed parameters: `step_ratio=0.02`, `safe_margin_ratio=0.02`,
  `min_cells_ratio=0.025` (k = max(10, floor(0.025N)) cells per side),
  `prominence=0.15`, `distance=3`, AUROC neighbourhood δ = 0.10 × span,
  200 null permutations, random seed 42.
- Features: raw top-2000 HVG expression; PCA-50 only in the feature ablation.
- Set `OPENBLAS/OMP/MKL/NUMEXPR` thread counts to 1 before running.
- `$RES/plot_data/<dataset>/{X_hvg.npy,pseudotime.npy,BioCPD_results.json}` is
  produced by `scripts/run_biocpd.py` and read by the sensitivity/permutation
  scripts.

## Data availability

See `SETUP.md` and `data/README.md`. Public accessions: periodontitis
GSE164241, DFU GSE165816, CRC GSE225857, GC scRNA GSE167297, GC Visium
GSE251950; the aging cohort is the CIMA resource.

## License

MIT — see `LICENSE`.
