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
# GC donor-level resampling: re-run Monocle2 trajectory from the full-GC cds,
# subset to a resample's barcodes, re-infer, save cds + pseudotime.
#
# Usage:
#   Rscript 63_run_monocle_gc.R <subset_id>        # e.g. 01 .. 25
#
# Recipe follows the Monocle2 comparison workflow (negbinomial.size ->
# estimateSizeFactors -> estimateDispersions -> disp.genes ordering filter ->
# reduceDimension(DDRTree) -> orderCells).
#
# Outputs (under gc_resample/):
#   cds_<id>.rds   : subset CellDataSet (kept for inspection / reuse)
#   pseudo_<id>.csv: pData Pseudotime (colname 'Pseudotime', rownames=barcodes)

suppressMessages(library(monocle))

args    <- commandArgs(trailingOnly = TRUE)
sid     <- if (length(args) >= 1) args[1] else "01"
res_dir <- if (length(args) >= 2) args[2] else file.path(RESULTS, "robustness/sample_loo/resample_sample/gc")
src_path <- if (length(args) >= 3) args[3] else file.path(BASE, "derived/gc_rds.RDS")
src_type <- if (length(args) >= 4) args[4] else "RDS"   # "RDS" or "RData"
objname  <- if (length(args) >= 5) args[5] else ""      # object name if src_type=="RData"
sub_file <- sprintf("%s/subsets/subset_%s_barcodes.txt", res_dir, sid)
out_rds  <- sprintf("%s/cds_%s.rds", res_dir, sid)
out_csv  <- sprintf("%s/pseudo_%s.csv", res_dir, sid)
ncores   <- min(16, parallel::detectCores() - 1)

stopifnot(file.exists(sub_file))
barcodes <- readLines(sub_file)
cat(sprintf("[%s] loading source cds: %s (%s)\n", sid, src_path, src_type))
if (src_type == "RData") {
    e <- new.env()
    load(src_path, envir = e)
    cds_full <- get(objname, envir = e)
} else {
    cds_full <- readRDS(src_path)
}
barcodes <- intersect(barcodes, colnames(cds_full))
if (length(barcodes) < 200) stop(sprintf("subset %s too small: %d cells", sid, length(barcodes)))
cat(sprintf("[%s] subset to %d cells, cores=%d\n", sid, length(barcodes), ncores))

cds_sub <- cds_full[, barcodes]
cds_sub <- estimateSizeFactors(cds_sub)
cds_sub <- estimateDispersions(cds_sub, cores = ncores, relative_expr = TRUE)

disp_table <- dispersionTable(cds_sub)
disp.genes <- subset(disp_table, mean_expression >= 0.1 &
                     dispersion_empirical >= 1 * dispersion_fit)$gene_id
if (length(disp.genes) < 100) {           # robustness fallback for small subsets
    disp.genes <- disp_table[order(-disp_table$dispersion_empirical),
                             "gene_id"][seq_len(min(500, nrow(disp_table)))]
    cat(sprintf("[%s] fallback disp.genes -> %d\n", sid, length(disp.genes)))
}
cat(sprintf("[%s] disp.genes = %d\n", sid, length(disp.genes)))

cds_sub <- setOrderingFilter(cds_sub, disp.genes)
cds_sub <- reduceDimension(cds_sub, max_components = 2, method = "DDRTree")
cds_sub <- orderCells(cds_sub)

saveRDS(cds_sub, out_rds)
write.csv(pData(cds_sub)[, "Pseudotime", drop = FALSE], out_csv)
cat(sprintf("[%s] saved %s (%d cells) and %s\n", sid, out_rds, ncol(cds_sub), out_csv))
