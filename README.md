# Biological Cliff Point Detector (Bio-CPD)

**Bio-CPD: A Distributional Divergence-based Framework for Single-cell Trajectory Analysis**

Code and instructions to reproduce the main analyses of the Bio-CPD manuscript:

1. **Simulations** — splatter trajectory with an abrupt ground-truth transition,
   plus the smooth (no-transition) control.
2. **Benchmark comparisons** — Bio-CPD vs. change-point methods (BCP, WBS, ECP,
   Rbeast), distributional baselines (MVD, Hotelling T², energy distance),
   BioTIP / Index-of-Criticality, and an alternative trajectory method
   (Slingshot).
3. **Permutation analyses** — peak-level permutation null with BH-FDR
   (`biocpd.null.permutation_peak_pvalues`) and the random-position AUROC null.
4. **Spatial mapping** — RCTD deconvolution of cliff-point cells and
   `SpatialDimPlot` / `SpatialFeaturePlot` on CRC (GSE225857) and gastric cancer
   (GSE251950) Visium sections.
5. **Aging-cohort analyses** — cell-level cliff detection on the CIMA aging
   cohort, donor-level pseudobulk AUROC, and donor-level peak-location bootstrap.

The method itself is the `biocpd` Python package (**v0.3.1**, included in this
repository). See `docs/TUTORIAL.md` for the package API.

---

## Repository layout

```
Bio-CPD/
├── biocpd/                     # Bio-CPD v0.3.1 package (the method)
├── config.py                   # data/output roots (BIOCPD_ROOT, BIOCPD_RESULTS)
├── scripts/
│   ├── run_biocpd.py           # generic entry point: dataset -> peaks/AUROC/export
│   ├── simulations/            # data generation + simulated-system analyses
│   ├── benchmarks/             # change-point / distributional / BioTIP / Slingshot
│   ├── permutation/            # permutation null + random-position baseline
│   ├── spatial_mapping/        # CRC and GC RCTD spatial mapping (R + Python)
│   ├── aging/                  # cell-level, pseudobulk and peak-location analyses
│   └── revision_r2/            # BioTIP–Bio-CPD geometry / sensitivity analyses
├── data/README.md              # expected input files and accessions
├── results/README.md           # where outputs are written
├── requirements.txt            # Python dependencies
├── R_packages.md               # R dependencies
├── SETUP.md                    # data layout + data availability
├── LICENSE
└── docs/
    ├── PACKAGE_README.md       # biocpd package overview
    └── TUTORIAL.md             # biocpd API tutorial
```

All scripts read data from `$BIOCPD_ROOT` (default `./workspace`) and write to
`$BIOCPD_RESULTS` (default `./results`). `SETUP.md` defines the expected
workspace tree.

---

## Installation

```bash
# Python (>=3.9)
pip install -r requirements.txt
pip install -e .            # installs the biocpd package from this repo

# R (see R_packages.md)
#   changepoint, bcp, ecp, Rbeast, wbs, BioTIP, igraph,
#   Seurat, spacexr, ggplot2, jsonlite, splatter, scater
```

Set single-threaded BLAS before running to avoid oversubscription on many-core
machines:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

---

## Quick start

```bash
# Run Bio-CPD on an AnnData object with a pseudotime column
python scripts/run_biocpd.py \
  --h5ad "$BIOCPD_ROOT/periodontitis/expression.h5ad" \
  --time-col Pseudotime \
  --n-hvg 2000 \
  --out results/periodontitis

# Or on a CSV matrix + metadata table
python scripts/run_biocpd.py \
  --csv  "$BIOCPD_ROOT/simulated/expression.csv" \
  --meta "$BIOCPD_ROOT/simulated/metadata.csv" \
  --time-col Step --out results/simulated
```

Outputs: `BioCPD_results.json`, `BioCPD_peaks.csv`,
`cliff_point_<i>_barcodes.csv`, `cpi_curve.pdf`, plus `X_hvg.npy`,
`pseudotime.npy` and `BioCPD_results.json` (manuscript-compatible names used by
the permutation and revision scripts).

---

## Reproduction order

```bash
# 0. environment
export BIOCPD_ROOT=/path/to/workspace BIOCPD_RESULTS=/path/to/results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. simulations
Rscript scripts/simulations/simulate_data.R
Rscript scripts/simulations/simulate_smooth_vs_abrupt.R
python  scripts/simulations/prep_signal_1d.py
python  scripts/simulations/prep_simulation_biotip.py
python  scripts/simulations/run_transition_arms.py

# 2. benchmark comparisons
Rscript scripts/benchmarks/run_cp_methods.R
python  scripts/benchmarks/assemble_cp_results.py
python  scripts/benchmarks/run_mvd_baseline.py
python  scripts/benchmarks/run_hotelling_baseline.py
python  scripts/benchmarks/run_energy_distance_baseline.py
Rscript scripts/benchmarks/run_biotip_simulated.R
Rscript scripts/benchmarks/run_ioc_simulated.R
# real datasets (Bio-CPD side):
for ds in periodontitis dfu; do
  python scripts/run_biocpd.py --h5ad "$BIOCPD_ROOT/${ds}/expression.h5ad" \
      --time-col Pseudotime --out "$BIOCPD_RESULTS/$ds"
done
# (CRC/GC use the original per-dataset runners or the generic driver)

# 3. permutation analyses
python scripts/permutation/permutation_null.py
python scripts/permutation/random_position_baseline.py
python scripts/permutation/per_cliff_empirical_p.py

# 4. spatial mapping
python scripts/spatial_mapping/crc/run_biocpd_crc.py
Rscript scripts/spatial_mapping/crc/rank1_rctd_analysis.R
Rscript scripts/spatial_mapping/crc/plot_rctd_spatial.R
python scripts/spatial_mapping/gc/extract_cliff_cells_pct.py
Rscript scripts/spatial_mapping/gc/rank1_rctd_analysis.R

# 5. aging cohort
python scripts/aging/run_aging.py
python scripts/aging/run_aging_pseudobulk.py
python scripts/aging/run_aging_peakloc.py
python scripts/aging/run_aging_metadata.py

# 6. revision (R2) analyses
python scripts/revision_r2/biotip_geometry.py
python scripts/revision_r2/recompute_cpi_curves.py
python scripts/revision_r2/prep_biotip_binsens.py
Rscript scripts/revision_r2/run_biotip_binsens.R
python scripts/revision_r2/biotip_binsens_summary.py
python scripts/revision_r2/window_sensitivity.py
python scripts/revision_r2/figure_biotip_vs_biocpd.py
```

Individual scripts in `scripts/benchmarks/`, `scripts/aging/` and
`scripts/revision_r2/` document their own arguments in the module docstring.

---

## Analysis index

Each row maps a main analysis to its script, required inputs and outputs.
`$ROOT` = `$BIOCPD_ROOT`, `$RES` = `$BIOCPD_RESULTS`.

### 1. Simulations

| Analysis | Script | Inputs | Outputs |
|---|---|---|---|
| Abrupt-transition simulation (ground truth Steps 40–45) | `scripts/simulations/simulate_data.R` | — | `$ROOT/simulated/{expression.csv,metadata.csv}` |
| Smooth control (no abrupt transition) | `scripts/simulations/simulate_smooth_vs_abrupt.R` | — | `$ROOT/simulated/{smooth_expression.csv,smooth_metadata.csv}` |
| BioTIP input formatting (10/20 bins) | `scripts/simulations/prep_simulation_biotip.py` | simulated CSVs | `$ROOT/derived/{counts.csv.gz,samplesL.csv,meta_info.json}` |
| Derived arrays for the benchmark scripts | `scripts/simulations/prep_signal_1d.py` | simulated CSVs | `$RES/simulated/{X_hvg.npy, pseudotime_sim.npy, signal_1d.csv, bin_centers.csv, X_pca_top50.csv, meta.json}` |
| Abrupt vs smooth Bio-CPD comparison | `scripts/simulations/run_transition_arms.py` | simulated + smooth CSVs | CPI curves, AUROC summary |
| Absolute (un-normalised) BD/WD curves | `scripts/simulations/plot_absolute_bd_wd.py` | same | `$RES/.../abrupt_vs_smooth_BD_WD.pdf` |

### 2. Benchmark comparisons

| Analysis | Script | Notes |
|---|---|---|
| Change-point baselines (BCP, WBS, ECP, Rbeast, changepoint) | `scripts/benchmarks/run_cp_methods.R` | reads `$RES/simulated/signal_1d.csv`; writes `<method>_cp.csv` |
| Score change-point peaks (AUROC JSON) | `scripts/benchmarks/assemble_cp_results.py` | reads `<method>_cp.csv`; writes `<method>.json` |
| Mean-vector-distance baseline | `scripts/benchmarks/run_mvd_baseline.py` | |
| Hotelling T² baseline | `scripts/benchmarks/run_hotelling_baseline.py` | |
| Energy-distance baseline | `scripts/benchmarks/run_energy_distance_baseline.py` | |
| BioTIP (shrinkage Ic) on simulated data | `scripts/benchmarks/run_biotip_simulated.R` | |
| Index of Criticality (Pearson) on simulated data | `scripts/benchmarks/run_ioc_simulated.R` | |
| BioTIP / IoC on real datasets | `scripts/benchmarks/run_biotip_generic.R`, `run_ioc_cor_generic.R` | |
| Slingshot trajectory + Bio-CPD on its pseudotime | `scripts/benchmarks/run_slingshot.R`, `run_biocpd_slingshot.py` | |
| Original CRC / GC per-dataset runners (Part A + BD/WD ablation) | `scripts/benchmarks/run_biocpd_crc_original.py`, `run_biocpd_gc_original.py` | retain the exact original scripts |
| Generic per-dataset runner | `scripts/run_biocpd.py` | use for periodontitis / DFU / any AnnData |

### 3. Permutation analyses

| Analysis | Script | Notes |
|---|---|---|
| Peak-level permutation null + BH-FDR | `scripts/permutation/permutation_null.py` | 5 datasets; reproduces Table 4 status |
| Package API (recommended) | `biocpd.null.permutation_peak_pvalues` | see `docs/TUTORIAL.md` |
| Random-position AUROC null (1000 trials) | `scripts/permutation/random_position_baseline.py` | |
| Per-cliff-point empirical p | `scripts/permutation/per_cliff_empirical_p.py` | |

### 4. Spatial mapping

| Analysis | Script | Notes |
|---|---|---|
| CRC cliff-cell extraction + CPI plot | `scripts/spatial_mapping/crc/run_biocpd_crc.py` | writes `cliff_point_*_barcodes.csv` |
| CRC RCTD (rank-1 / rank-2) + spatial plots | `crc/rank1_rctd_analysis.R`, `rank2_rctd_analysis.R`, `plot_rctd_spatial.R`, `rank2_rctd_visualization.R` | needs Seurat + spacexr |
| GC 3%/5% cliff-cell extraction | `scripts/spatial_mapping/gc/extract_cliff_cells_pct.py` | |
| GC RCTD + spatial plots | `gc/rank1_rctd_analysis.R`, `run_rctd_3pct.R`, `run_rctd_5pct.R`, `replot_rctd.R` | |

### 5. Aging cohort

| Analysis | Script | Notes |
|---|---|---|
| Cell-level cliff detection on CIMA cohort | `scripts/aging/run_aging.py` | 1000 cells/donor, top-2000 HVG |
| Donor-level pseudobulk AUROC + bootstrap CI | `scripts/aging/run_aging_pseudobulk.py` | CPs at 49.6 and 57.6 yr |
| Donor-level peak-location bootstrap | `scripts/aging/run_aging_peakloc.py` | |
| Cohort metadata / composition | `scripts/aging/run_aging_metadata.py` | |
| Summary tables | `scripts/aging/summarize_aging_tables.py` | |

### Revision analyses (R2)

`scripts/revision_r2/` contains the BioTIP–Bio-CPD geometry
(`biotip_geometry.py`), CPI-curve recomputation and verification
(`recompute_cpi_curves.py`), bin-phase sensitivity (`prep_biotip_binsens.py`,
`run_biotip_binsens.R`, `biotip_binsens_summary.py`), window-size sensitivity
(`window_sensitivity.py`) and the comparison figure
(`figure_biotip_vs_biocpd.py`).

---

## Reproducibility notes

- **Fixed pipeline parameters** (used throughout): `step_ratio=0.02`,
  `safe_margin_ratio=0.02`, `min_cells_ratio=0.025` (k = max(10, floor(0.025N))
  cells per side), `prominence=0.15`, `distance=3`, AUROC neighbourhood
  `δ = 0.10 × span`, 200 null permutations, random seed 42.
- **Features**: raw top-2000 HVG expression (`feature_type="raw"`); no
  Savitzky–Golay smoothing (v2/v3 configuration). PCA top-50 is used only in the
  feature ablation.
- **Ranking convention**: peaks are ranked by CPI. `distance=3` is the minimum
  inter-peak separation in scan positions (physical half-width =
  `distance × step_ratio × span`).
- **Aging cohort**: `run_aging.py` uses `distance=5` for the aging ablation
  (as in the original analysis); the main five-dataset analyses use
  `distance=3`. This is stated explicitly in the manuscript's sensitivity
  discussion.
- **Frozen intermediate arrays**: the permutation and revision scripts read
  `X_hvg.npy`, `pseudotime.npy` and `BioCPD_results.json` from
  `$RES/plot_data/<dataset>/`. These are derived files; regenerate them with
  `scripts/run_biocpd.py` or obtain them from the data archive (see
  `data/README.md`).
- **Determinism**: set `OPENBLAS/OMP/MKL/NUMEXPR` thread counts to 1 before
  running, to avoid oversubscription.

---

## Data availability

See `SETUP.md` and `data/README.md`. Datasets are public (GEO / atlas
resources); the simulated matrix is generated by `simulate_data.R`.

## License

MIT — see `LICENSE`.
