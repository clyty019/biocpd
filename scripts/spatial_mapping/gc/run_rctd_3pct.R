# --- resolve data/output roots (portable) ---
.biocpd_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
.biocpd_dir <- if (is.na(.biocpd_file)) getwd() else dirname(normalizePath(.biocpd_file))
while (!file.exists(file.path(.biocpd_dir, "config.py")) &&
       dirname(.biocpd_dir) != .biocpd_dir) {
  .biocpd_dir <- dirname(.biocpd_dir)
}
BASE <- Sys.getenv("BIOCPD_ROOT", unset = file.path(.biocpd_dir, "workspace"))
RESULTS <- Sys.getenv("BIOCPD_RESULTS", unset = file.path(.biocpd_dir, "results"))
# ============================================================
# GC: BioCPD v3 rank1 cells (3% window) -> RCTD deconvolution
# Adapted from rank1_rctd_analysis.R
# ============================================================
library(Seurat)
library(spacexr)
library(ggplot2)

gc_rdata_path  <- file.path(BASE, "gastric/reference_scRNA.RData")
rank1_csv_path <- file.path(RESULTS, "gc/barcodes_3pct/cliff_point_1_barcodes.csv")
st1_rds_path   <- file.path(BASE, "gastric/visium_S1.RDS")
st3_rds_path   <- file.path(BASE, "gastric/visium_S3.RDS")
out_dir        <- file.path(BASE, "gastric/rank1_rctd_results_3pct")

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cns_red_gradient <- c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D")

# ============================================================
# Step 1: Load scRNA and annotate rank1 cells
# ============================================================
cat("\n========== Step 1: Updating celltype annotations ==========\n")
load(gc_rdata_path)
rank1_df <- read.csv(rank1_csv_path, stringsAsFactors = FALSE)
rank1_barcodes <- rank1_df$Barcode

cat("Total cells in scRNA:", ncol(scRNA), "\n")
cat("Rank1 barcodes:", length(rank1_barcodes), "\n")

overlap <- intersect(rank1_barcodes, colnames(scRNA))
cat("Rank1 barcodes overlapping with scRNA:", length(overlap), "\n")

scRNA$celltype_rank1 <- as.character(scRNA$celltype)
scRNA$celltype_rank1[colnames(scRNA) %in% overlap] <- "TippingPeak1_Cells"
scRNA$celltype_rank1 <- gsub("/", "_", scRNA$celltype_rank1)

cat("celltype_rank1 distribution:\n")
print(table(scRNA$celltype_rank1))

saveRDS(scRNA, file.path(out_dir, "gc_rank1_annotated.rds"))
cat("Saved annotated Seurat object.\n")

# ============================================================
# Step 2: RCTD deconvolution
# ============================================================
cat("\n========== Step 2: RCTD deconvolution ==========\n")

cat("Building RCTD reference...\n")
ref_counts <- GetAssayData(scRNA, assay = "RNA", layer = "counts")
ref_cell_types <- factor(scRNA$celltype_rank1)
names(ref_cell_types) <- colnames(scRNA)
reference <- Reference(ref_counts, ref_cell_types)
cat("Reference built:", nrow(ref_counts), "genes,", ncol(ref_counts), "cells\n")
cat("Reference cell types:", paste(levels(ref_cell_types), collapse=", "), "\n")

process_spatial <- function(st_rds_path, sample_name, reference, out_dir) {
  cat("\n--- Processing", sample_name, "---\n")
  st <- readRDS(st_rds_path)
  cat("Spatial object:", ncol(st), "spots,", nrow(st), "features\n")

  spat_counts <- GetAssayData(st, assay = "Spatial", layer = "counts")
  coords <- GetTissueCoordinates(st, which = list("tissue_lowres"))
  colnames(coords) <- c("x", "y")
  spat_nUMI <- colSums(spat_counts)
  spatialRNA_obj <- SpatialRNA(coords, spat_counts, spat_nUMI)

  myRCTD <- create.RCTD(spatialRNA_obj, reference, max_cores = 4,
                         CELL_MIN_INSTANCE = 10)
  myRCTD <- run.RCTD(myRCTD, doublet_mode = "full")

  rctd_file <- file.path(out_dir, paste0("RCTD_", sample_name, ".Rdata"))
  save(myRCTD, file = rctd_file)
  cat("Saved RCTD result to", rctd_file, "\n")

  weights <- as.matrix(myRCTD@results$weights)
  weight_csv <- file.path(out_dir, paste0("weight_RCTD_", sample_name, ".csv"))
  write.csv(weights, weight_csv)
  cat("Saved weight matrix:", nrow(weights), "spots x", ncol(weights), "cell types\n")

  first_type <- apply(weights, 1, function(x) names(which.max(x)))
  spot_first <- data.frame(
    barcode = rownames(weights),
    RCTD_first_type = first_type,
    RCTD_first_weight = apply(weights, 1, max),
    stringsAsFactors = FALSE
  )
  match_idx <- match(colnames(st), spot_first$barcode)
  st$RCTD_first_type <- spot_first$RCTD_first_type[match_idx]
  st$RCTD_first_weight <- spot_first$RCTD_first_weight[match_idx]

  st_file <- file.path(out_dir, paste0("st_", sample_name, "_RCTD.rds"))
  saveRDS(st, st_file)
  return(st)
}

st1 <- process_spatial(st1_rds_path, "sample1_21_01675", reference, out_dir)
st3 <- process_spatial(st3_rds_path, "sample3_20_00331", reference, out_dir)

# ============================================================
# Step 3: SpatialDimPlot visualizations
# ============================================================
cat("\n========== Step 3: SpatialDimPlot ==========\n")

plot_spatial_rank1 <- function(st_obj, sample_name, out_dir) {
  cat("Plotting", sample_name, "...\n")

  st_obj$rank1_highlight <- ifelse(
    st_obj$RCTD_first_type == "TippingPeak1_Cells",
    "TippingPeak1_Cells",
    "Other_cell_types"
  )
  highlight_cols <- c("TippingPeak1_Cells" = "#8B0000", "Other_cell_types" = "#D3D3D3")

  # Highlight plot
  pdf(file.path(out_dir, paste0("SpatialDimPlot_TippingPeak1_", sample_name, ".pdf")),
      width = 7, height = 6)
  print(SpatialDimPlot(st_obj, group.by = "rank1_highlight",
        cols = highlight_cols, pt.size.factor = 1.6, stroke = NA) +
    ggtitle(paste(sample_name, "- TippingPeak1_Cells Distribution (3% window)")) +
    theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
          legend.title = element_text(size = 10),
          legend.text  = element_text(size = 9)))
  dev.off()

  # Full cell type composition
  cell_types <- unique(st_obj$RCTD_first_type)
  n_types <- length(cell_types)
  sorted_colors <- colorRampPalette(
    c("#FFF5F0", "#FC9272", "#FB6A4A", "#DE2D26", "#A50F15", "#67000D"))(n_types)
  other_types <- setdiff(cell_types, "TippingPeak1_Cells")
  ordered_types <- c(other_types, "TippingPeak1_Cells")
  red_dominant_colors <- setNames(sorted_colors, ordered_types)

  pdf(file.path(out_dir, paste0("SpatialDimPlot_AllCellTypes_", sample_name, ".pdf")),
      width = 8, height = 6)
  print(SpatialDimPlot(st_obj, group.by = "RCTD_first_type",
        cols = red_dominant_colors, pt.size.factor = 1.6, stroke = NA) +
    ggtitle(paste(sample_name, "- RCTD Cell Type Composition (3% window)")) +
    theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
          legend.title = element_text(size = 10),
          legend.text  = element_text(size = 8)))
  dev.off()

  # TippingPeak1 weight feature plot
  pdf(file.path(out_dir, paste0("SpatialFeaturePlot_TippingPeak1Weight_", sample_name, ".pdf")),
      width = 7, height = 6)
  print(SpatialFeaturePlot(st_obj, features = "RCTD_first_weight",
        pt.size.factor = 1.6, stroke = NA) +
    scale_fill_gradientn(
      colors = c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D"),
      name = "TippingPeak1\nWeight") +
    ggtitle(paste(sample_name, "- TippingPeak1_Cells RCTD Weight (3% window)")) +
    theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5)))
  dev.off()
}

plot_spatial_rank1(st1, "Sample1_21_01675", out_dir)
plot_spatial_rank1(st3, "Sample3_20_00331", out_dir)

cat("\n========== GC 3% RCTD done! Results in", out_dir, "==========\n")
