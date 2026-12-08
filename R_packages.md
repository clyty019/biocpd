# R dependencies

The R scripts were run with the system R (`/usr/bin/Rscript`). Install the
packages below before running the benchmark, simulation and spatial-mapping
scripts.

```r
# CRAN
install.packages(c(
  "splatter",      # simulations
  "scater",        # single-cell utilities for simulations
  "changepoint",   # PELT / BinSeg / AMOC baselines
  "bcp",           # Bayesian change-point baseline
  "ecp",           # energy change-point baseline
  "Rbeast",        # Bayesian time-series decomposition
  "wbs",           # wild binary segmentation
  "Seurat",        # spatial mapping / RCTD input objects
  "spacexr",       # RCTD deconvolution
  "ggplot2",
  "jsonlite",
  "igraph"
))

# Bioconductor
if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager")
}
BiocManager::install("BioTIP")   # BioTIP / Index of Criticality
```

Optional (Slingshot trajectory comparison):

```r
BiocManager::install(c("slingshot", "SingleCellExperiment", "SeuratWrappers"))
```

`spacexr` is distributed by the RCTD authors
(<https://github.com/dmcable/spacexr>); install it with
`devtools::install_github("dmcable/spacexr")` if it is not on CRAN.
