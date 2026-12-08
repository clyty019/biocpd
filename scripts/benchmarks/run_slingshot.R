#!/usr/bin/env Rscript
# --- resolve data/output roots (portable) ---
.biocpd_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
.biocpd_dir <- if (is.na(.biocpd_file)) getwd() else dirname(normalizePath(.biocpd_file))
while (!file.exists(file.path(.biocpd_dir, "config.py")) &&
       dirname(.biocpd_dir) != .biocpd_dir) {
  .biocpd_dir <- dirname(.biocpd_dir)
}
BASE <- Sys.getenv("BIOCPD_ROOT", unset = file.path(.biocpd_dir, "workspace"))
RESULTS <- Sys.getenv("BIOCPD_RESULTS", unset = file.path(.biocpd_dir, "results"))
# Run Slingshot and save ALL lineage pseudotimes (long format), plus the
# principal (most-covered) lineage as the default single-axis.
# Usage: Rscript 31b_run_slingshot_alllineages.R <dataset_dir>
args <- commandArgs(trailingOnly = TRUE)
ddir <- args[1]
suppressPackageStartupMessages(library(slingshot))

red <- as.matrix(read.csv(file.path(ddir, 'reduced_dims.csv'), row.names = 1, check.names = FALSE))
clu <- read.csv(file.path(ddir, 'clusters.csv'), stringsAsFactors = FALSE)
clusters <- as.character(clu$cluster)

set.seed(42)
sds <- slingshot(red, clusterLabels = clusters)

pt <- slingPseudotime(sds)             # cells x lineages
n_covered <- colSums(!is.na(pt))
best <- which.max(n_covered)

# full long-format matrix: one row per (cell, lineage) non-NA
long <- data.frame(barcode = rownames(red), stringsAsFactors = FALSE)
for (j in seq_len(ncol(pt))) {
  colnames(pt)[j] <- paste0('lineage', j)
  long[[paste0('lineage', j)]] <- pt[, j]
}
write.csv(long, file.path(ddir, 'slingshot_all_lineages.csv'), row.names = FALSE)

cat('lineages:', ncol(pt), '| covered:', paste(n_covered, collapse = ','),
    '| best:', best, '\n')
cat('saved slingshot_all_lineages.csv\n')
