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
# BioCPD v3 rank1 cells → RCTD deconvolution + SpatialDimPlot
# ============================================================
library(Seurat)
library(spacexr)
library(ggplot2)

# Paths
gc_rdata_path  <- file.path(BASE, "gastric/reference_scRNA.RData")
rank1_csv_path <- file.path(RESULTS, "gc/cliff_point_1_barcodes.csv")
st1_rds_path   <- file.path(BASE, "gastric/visium_S1.RDS")
st3_rds_path   <- file.path(BASE, "gastric/visium_S3.RDS")
out_dir        <- file.path(BASE, "gastric/rank1_rctd_results")

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ---- CNS red palette ----
cns_red_dark  <- "#8B0000"
cns_red_mid   <- "#DC143C"
cns_red_light <- "#FF6347"
cns_gray      <- "#D3D3D3"
cns_red_gradient <- c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D")

# ============================================================
# Step 1: Load scRNA data and update celltype with rank1 cells
# ============================================================
cat("\n========== Step 1: Updating celltype annotations ==========\n")
load(gc_rdata_path)
rank1_df <- read.csv(rank1_csv_path, stringsAsFactors = FALSE)
rank1_barcodes <- rank1_df$Barcode

cat("Total cells in scRNA:", ncol(scRNA), "\n")
cat("Rank1 barcodes:", length(rank1_barcodes), "\n")

# Check overlap
overlap <- intersect(rank1_barcodes, colnames(scRNA))
cat("Rank1 barcodes overlapping with scRNA:", length(overlap), "\n")

# Create new celltype column
scRNA$celltype_rank1 <- as.character(scRNA$celltype)
scRNA$celltype_rank1[colnames(scRNA) %in% overlap] <- "TippingPeak1_Cells"
# RCTD forbids "/" in cell type names
scRNA$celltype_rank1 <- gsub("/", "_", scRNA$celltype_rank1)

cat("celltype_rank1 distribution:\n")
print(table(scRNA$celltype_rank1))

# Save updated Seurat object
saveRDS(scRNA, file.path(out_dir, "gc_rank1_annotated.rds"))
cat("Saved annotated Seurat object.\n")

# ============================================================
# Step 2: RCTD deconvolution
# ============================================================
cat("\n========== Step 2: RCTD deconvolution ==========\n")

# Build reference from scRNA
cat("Building RCTD reference...\n")
ref_counts <- GetAssayData(scRNA, assay = "RNA", layer = "counts")
ref_cell_types <- factor(scRNA$celltype_rank1)
names(ref_cell_types) <- colnames(scRNA)
reference <- Reference(ref_counts, ref_cell_types)
cat("Reference built:", nrow(ref_counts), "genes,", ncol(ref_counts), "cells\n")
cat("Reference cell types:", levels(ref_cell_types), "\n")

# Process each spatial sample
process_spatial <- function(st_rds_path, sample_name, reference, out_dir) {
  cat("\n--- Processing", sample_name, "---\n")

  st <- readRDS(st_rds_path)
  cat("Spatial object:", ncol(st), "spots,", nrow(st), "features\n")

  # Get spatial counts (Spatial assay)
  spat_counts <- GetAssayData(st, assay = "Spatial", layer = "counts")
  coords <- GetTissueCoordinates(st, which = list("tissue_lowres"))
  colnames(coords) <- c("x", "y")

  # Create SpatialRNA
  spat_nUMI <- colSums(spat_counts)
  spatialRNA_obj <- SpatialRNA(coords, spat_counts, spat_nUMI)

  # Create and run RCTD
  myRCTD <- create.RCTD(spatialRNA_obj, reference, max_cores = 4,
                         CELL_MIN_INSTANCE = 10)
  myRCTD <- run.RCTD(myRCTD, doublet_mode = "full")

  # Save RCTD result
  rctd_file <- file.path(out_dir, paste0("RCTD_", sample_name, ".Rdata"))
  save(myRCTD, file = rctd_file)
  cat("Saved RCTD result to", rctd_file, "\n")

  # Extract and save weights matrix
  weights <- as.matrix(myRCTD@results$weights)
  weight_csv <- file.path(out_dir, paste0("weight_RCTD_", sample_name, ".csv"))
  write.csv(weights, weight_csv)
  cat("Saved weight matrix:", nrow(weights), "spots x", ncol(weights), "cell types\n")

  # Add dominant cell type to Seurat object metadata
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

  # Save updated spatial Seurat object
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

plot_spatial_rank1 <- function(st_obj, sample_name, out_dir, palette) {
  cat("Plotting", sample_name, "...\n")

  # Focus on rank1 cells: highlight TippingPeak1_Cells vs others
  st_obj$rank1_highlight <- ifelse(
    st_obj$RCTD_first_type == "TippingPeak1_Cells",
    "TippingPeak1_Cells",
    "Other_cell_types"
  )

  # Set color palette
  highlight_cols <- c("TippingPeak1_Cells" = "#8B0000", "Other_cell_types" = "#D3D3D3")

  # Plot: highlight TippingPeak1_Cells in red, others in gray
  p_highlight <- SpatialDimPlot(st_obj,
                                group.by = "rank1_highlight",
                                cols = highlight_cols,
                                pt.size.factor = 1.6,
                                stroke = NA) +
    ggtitle(paste(sample_name, "- TippingPeak1_Cells Distribution")) +
    theme(
      plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
      legend.title = element_text(size = 10),
      legend.text  = element_text(size = 9)
    )

  pdf_file_hl <- file.path(out_dir, paste0("SpatialDimPlot_TippingPeak1_", sample_name, ".pdf"))
  ggsave(pdf_file_hl, plot = p_highlight, width = 7, height = 6,
         device = "pdf", dpi = 300)
  cat("Saved highlight plot to", pdf_file_hl, "\n")

  # Plot: full cell type composition with CNS red gradient
  cell_types <- unique(st_obj$RCTD_first_type)
  n_types <- length(cell_types)

  # Create red-dominant color palette scaled by number of types
  red_dominant_colors <- colorRampPalette(
    c("#FFF5F0", "#FC9272", "#FB6A4A", "#DE2D26", "#A50F15", "#67000D")
  )(n_types)

  # Ensure TippingPeak1_Cells gets the darkest red
  names(red_dominant_colors) <- cell_types
  tip_idx <- which(cell_types == "TippingPeak1_Cells")
  if (length(tip_idx) > 0) {
    # Move TippingPeak1 to the darkest red
    sorted_colors <- colorRampPalette(
      c("#FFF5F0", "#FC9272", "#FB6A4A", "#DE2D26", "#A50F15", "#67000D")
    )(n_types)
    # Sort cell types by some metric so TippingPeak1 gets the most intense color
    other_types <- setdiff(cell_types, "TippingPeak1_Cells")
    ordered_types <- c(other_types, "TippingPeak1_Cells")
    red_dominant_colors <- setNames(sorted_colors, ordered_types)
  }

  p_full <- SpatialDimPlot(st_obj,
                           group.by = "RCTD_first_type",
                           cols = red_dominant_colors,
                           pt.size.factor = 1.6,
                           stroke = NA) +
    ggtitle(paste(sample_name, "- RCTD Cell Type Composition")) +
    theme(
      plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
      legend.title = element_text(size = 10),
      legend.text  = element_text(size = 8)
    )

  pdf_file_full <- file.path(out_dir, paste0("SpatialDimPlot_AllCellTypes_", sample_name, ".pdf"))
  ggsave(pdf_file_full, plot = p_full, width = 8, height = 6,
         device = "pdf", dpi = 300)
  cat("Saved full composition plot to", pdf_file_full, "\n")

  # Plot: RCTD weight for TippingPeak1_Cells as continuous feature
  st_obj$TippingPeak1_weight <- 0
  if ("TippingPeak1_Cells" %in% colnames(st_obj@meta.data)) {
    # Already set by RCTD weight extraction; compute properly
    tp1_barcodes <- colnames(st_obj)[st_obj$RCTD_first_type == "TippingPeak1_Cells"]
    if (length(tp1_barcodes) > 0) {
      p_weight <- SpatialFeaturePlot(st_obj,
                                     features = "RCTD_first_weight",
                                     pt.size.factor = 1.6,
                                     stroke = NA) +
        scale_fill_gradientn(
          colors = c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D"),
          name = "TippingPeak1\nWeight"
        ) +
        ggtitle(paste(sample_name, "- TippingPeak1_Cells RCTD Weight")) +
        theme(
          plot.title = element_text(size = 14, face = "bold", hjust = 0.5)
        )

      pdf_file_wt <- file.path(out_dir, paste0("SpatialFeaturePlot_TippingPeak1Weight_", sample_name, ".pdf"))
      ggsave(pdf_file_wt, plot = p_weight, width = 7, height = 6,
             device = "pdf", dpi = 300)
      cat("Saved weight feature plot to", pdf_file_wt, "\n")
    }
  }
}

plot_spatial_rank1(st1, "Sample1_21_01675", out_dir)
plot_spatial_rank1(st3, "Sample3_20_00331", out_dir)

cat("\n========== All done! Results saved to", out_dir, "==========\n")
