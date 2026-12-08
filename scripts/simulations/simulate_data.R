#!/usr/bin/env Rscript
# ============================================================
# Simulated trajectory with one strong (abrupt) transition.
#
# splatter "paths" trajectory (6,000 cells x 2,000 genes, 100 steps) plus
# three manually injected expression perturbations copied from the original
# analysis script:
#   weak 1 : 30 genes x1.3, 10 scattered steps in 10-30
#   weak 2 : 30 genes x1.4,  5 scattered steps in 65-70
#   strong : 50 genes x1.6,  5 steps in 40-45  <-- ground-truth cliff
#
# Outputs (under $BIOCPD_ROOT/datasets by default):
#   expression.csv   cells x genes (log-normalised)
#   metadata.csv     cell metadata incl. Step
#
# Usage:  Rscript scripts/simulations/simulate_data.R
# ============================================================
.biocpd_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
.biocpd_dir <- if (is.na(.biocpd_file)) getwd() else dirname(normalizePath(.biocpd_file))
while (!file.exists(file.path(.biocpd_dir, "config.py")) &&
       dirname(.biocpd_dir) != .biocpd_dir) {
  .biocpd_dir <- dirname(.biocpd_dir)
}
BASE <- Sys.getenv("BIOCPD_ROOT", unset = file.path(.biocpd_dir, "workspace"))
OUT <- file.path(BASE, "simulated")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

suppressPackageStartupMessages({
  library(splatter)
  library(scater)
})

set.seed(123)

# 1. Base trajectory ---------------------------------------------------------
params <- newSplatParams()
params <- setParams(params, nGenes = 2000, batchCells = 6000)
sim <- splatSimulate(
  params,
  method = "paths",
  group.prob = 1,
  path.from = 0,
  path.nSteps = 100,
  de.prob = 0.02,
  de.facLoc = 1.1
)
sim <- logNormCounts(sim)
sim <- runPCA(sim)

expr <- logcounts(sim)

# 2. Manual perturbations ----------------------------------------------------
# weak 1
steps_weak1 <- sample(seq(10, 30, by = 1), 10)
genes_weak1 <- sample(seq_len(nrow(expr)), 30)
expr[genes_weak1, sim$Step %in% steps_weak1] <-
  expr[genes_weak1, sim$Step %in% steps_weak1] * 1.3

# weak 2
steps_weak2 <- sample(seq(65, 70, by = 1), 5)
genes_weak2 <- sample(seq_len(nrow(expr)), 30)
expr[genes_weak2, sim$Step %in% steps_weak2] <-
  expr[genes_weak2, sim$Step %in% steps_weak2] * 1.4

# strong (ground-truth cliff at Steps 40-45)
steps_strong <- sample(seq(40, 45, by = 1), 5)
genes_strong <- sample(seq_len(nrow(expr)), 50)
expr[genes_strong, sim$Step %in% steps_strong] <-
  expr[genes_strong, sim$Step %in% steps_strong] * 1.6

logcounts(sim) <- expr

# 3. Export ------------------------------------------------------------------
expr_matrix <- t(as.matrix(logcounts(sim)))   # cells x genes
cell_meta <- as.data.frame(colData(sim))
write.csv(expr_matrix,
          file = file.path(OUT, "expression.csv"),
          row.names = TRUE)
write.csv(cell_meta,
          file = file.path(OUT, "metadata.csv"),
          row.names = TRUE)

message("Wrote simulated data to: ", OUT)
