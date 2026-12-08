#!/usr/bin/env Rscript
# ============================================================
# Simulated trajectory with THREE abrupt transitions (Figure S1B / Table S1).
#
# Same base splatter "paths" trajectory as the single-transition simulation
# (6,000 cells x 2,000 genes, 100 steps, set.seed(123)), with three independent
# strong perturbations (50 genes x1.6) at Steps 15-19, 40-44 and 70-74
# (centres 17, 42 and 72).
#
# Outputs (under $BIOCPD_ROOT/simulated by default):
#   multiple_expression.csv   cells x genes (log-normalised)
#   multiple_metadata.csv     cell metadata incl. Step
#
# Usage:  Rscript scripts/simulations/simulate_multiple_transitions.R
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

# Three strong perturbations, one per transition region.
n_genes_perturb <- 50
perturb_strength <- 1.6
regions <- list(15:19, 40:44, 70:74)
for (steps in regions) {
  genes <- sample(seq_len(nrow(expr)), n_genes_perturb)
  expr[genes, sim$Step %in% steps] <- expr[genes, sim$Step %in% steps] * perturb_strength
}

logcounts(sim) <- expr

expr_matrix <- t(as.matrix(logcounts(sim)))   # cells x genes
cell_meta <- as.data.frame(colData(sim))
write.csv(expr_matrix,
          file = file.path(OUT, "multiple_expression.csv"), row.names = TRUE)
write.csv(cell_meta,
          file = file.path(OUT, "multiple_metadata.csv"), row.names = TRUE)

message("Wrote multiple-transition simulation to: ", OUT)
