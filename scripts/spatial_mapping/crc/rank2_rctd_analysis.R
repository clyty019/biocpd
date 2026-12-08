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
# CRC: BioCPD v3 rank2 cells → RCTD deconvolution + SpatialDimPlot
# 结果保存到 rank2_rctd_results/，不覆盖 rank1 结果
# ============================================================
library(Seurat)
library(spacexr)
library(ggplot2)

crc_rdata_path   <- file.path(BASE, "crc/reference_scRNA.RData")
rank2_csv_path   <- file.path(BASE, "crc/biocpd_results/cliff_point_2_barcodes.csv")
st_c1_rds_path   <- file.path(BASE, "crc/visium_C1.RDS")
st_c3_rds_path   <- file.path(BASE, "crc/visium_C3.RDS")
out_dir          <- file.path(BASE, "crc/rank2_rctd_results")

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ============================================================
# Step 1: 注释 rank2 细胞
# ============================================================
cat("\n========== Step 1: Updating celltype with rank2 cells ==========\n")
load(crc_rdata_path)
rank2_df <- read.csv(rank2_csv_path, stringsAsFactors = FALSE)
rank2_barcodes <- rank2_df$Barcode

overlap <- intersect(rank2_barcodes, colnames(scRNA))
cat("Rank2 barcodes overlapping with scRNA:", length(overlap), "/", length(rank2_barcodes), "\n")

scRNA$celltype_rank2 <- as.character(scRNA$celltype)
scRNA$celltype_rank2[colnames(scRNA) %in% overlap] <- "TippingPeak2_Cells"
scRNA$celltype_rank2 <- gsub("/", "_", scRNA$celltype_rank2)

cat("celltype_rank2 distribution:\n")
print(table(scRNA$celltype_rank2))

saveRDS(scRNA, file.path(out_dir, "crc_rank2_annotated.rds"))

# ============================================================
# Step 2: RCTD deconvolution
# ============================================================
cat("\n========== Step 2: RCTD deconvolution ==========\n")
cat("Building RCTD reference...\n")
ref_counts <- GetAssayData(scRNA, assay = "RNA", layer = "counts")
ref_cell_types <- factor(scRNA$celltype_rank2)
names(ref_cell_types) <- colnames(scRNA)
reference <- Reference(ref_counts, ref_cell_types)
cat("Reference:", nrow(ref_counts), "genes,", ncol(ref_counts), "cells\n")
cat("Cell types:", paste(levels(ref_cell_types), collapse=", "), "\n")

process_spatial <- function(st_rds_path, sample_name, reference, out_dir) {
  cat("\n--- Processing", sample_name, "---\n")
  st <- readRDS(st_rds_path)
  cat("Spots:", ncol(st), ", features:", nrow(st), "\n")

  spat_counts <- GetAssayData(st, assay = "Spatial", layer = "counts")
  coords <- GetTissueCoordinates(st, which = list("tissue_lowres"))
  colnames(coords) <- c("x", "y")
  spat_nUMI <- colSums(spat_counts)
  spatialRNA_obj <- SpatialRNA(coords, spat_counts, spat_nUMI)

  myRCTD <- create.RCTD(spatialRNA_obj, reference, max_cores = 4,
                         CELL_MIN_INSTANCE = 10)
  myRCTD <- run.RCTD(myRCTD, doublet_mode = "full")

  save(myRCTD, file = file.path(out_dir, paste0("RCTD_", sample_name, ".Rdata")))

  weights <- as.matrix(myRCTD@results$weights)
  write.csv(weights, file.path(out_dir, paste0("weight_RCTD_", sample_name, ".csv")))
  cat("Weight matrix:", nrow(weights), "x", ncol(weights), "\n")

  first_type <- apply(weights, 1, function(x) names(which.max(x)))
  st$RCTD_first_type <- first_type[match(colnames(st), rownames(weights))]
  st$RCTD_first_weight <- apply(weights, 1, max)[match(colnames(st), rownames(weights))]

  saveRDS(st, file.path(out_dir, paste0("st_", sample_name, "_RCTD.rds")))
  return(st)
}

st_c1 <- process_spatial(st_c1_rds_path, "C1", reference, out_dir)
st_c3 <- process_spatial(st_c3_rds_path, "C3", reference, out_dir)

# ============================================================
# Step 3: SpatialDimPlot visualizations
# ============================================================
cat("\n========== Step 3: SpatialDimPlot ==========\n")

plot_spatial_rank2 <- function(st_obj, sample_name, out_dir) {
  cat("Plotting", sample_name, "...\n")

  w_path <- file.path(out_dir, paste0("weight_RCTD_", sample_name, ".csv"))
  weights <- as.matrix(read.csv(w_path, row.names = 1))
  if ("TippingPeak2_Cells" %in% colnames(weights)) {
    tp2_w <- weights[, "TippingPeak2_Cells"]
    names(tp2_w) <- rownames(weights)
    st_obj$TippingPeak2_weight <- tp2_w[colnames(st_obj)]
  }

  st_obj$rank2_highlight <- ifelse(
    st_obj$RCTD_first_type == "TippingPeak2_Cells",
    "TippingPeak2_Cells",
    "Other_cell_types"
  )

  # 图1: TippingPeak2 高亮
  pdf(file.path(out_dir, paste0("SpatialDimPlot_TippingPeak2_", sample_name, ".pdf")),
      width = 7, height = 6)
  print(SpatialDimPlot(st_obj, group.by = "rank2_highlight",
        cols = c("TippingPeak2_Cells" = "#8B0000", "Other_cell_types" = "#D3D3D3"),
        pt.size.factor = 1, stroke = 0) +
    ggtitle(paste(sample_name, "- TippingPeak2_Cells Distribution")) +
    theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
          legend.title = element_text(size = 10),
          legend.text  = element_text(size = 9)))
  dev.off()

  # 图2: 全细胞类型组成
  cell_types <- unique(st_obj$RCTD_first_type)
  n <- length(cell_types)
  pal <- colorRampPalette(
    c("#FFF5F0", "#FC9272", "#FB6A4A", "#DE2D26", "#A50F15", "#67000D"))(n)
  other_types <- setdiff(cell_types, "TippingPeak2_Cells")
  ordered_types <- c(other_types, "TippingPeak2_Cells")
  red_pal <- setNames(pal, ordered_types)

  pdf(file.path(out_dir, paste0("SpatialDimPlot_AllCellTypes_", sample_name, ".pdf")),
      width = 8, height = 6)
  print(SpatialDimPlot(st_obj, group.by = "RCTD_first_type", cols = red_pal,
        pt.size.factor = 1, stroke = 0) +
    ggtitle(paste(sample_name, "- RCTD Cell Type Composition")) +
    theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
          legend.title = element_text(size = 10),
          legend.text  = element_text(size = 8)))
  dev.off()

  # 图3: TippingPeak2 权重连续图
  pdf(file.path(out_dir, paste0("SpatialFeaturePlot_TippingPeak2Weight_", sample_name, ".pdf")),
      width = 7, height = 6)
  print(SpatialFeaturePlot(st_obj, features = "TippingPeak2_weight",
        pt.size.factor = 1, stroke = 0) +
    scale_fill_gradientn(
      colors = c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D"),
      name = "TippingPeak2\nWeight", limits = c(0, 1)) +
    ggtitle(paste(sample_name, "- TippingPeak2_Cells RCTD Weight")) +
    theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5)))
  dev.off()
}

plot_spatial_rank2(st_c1, "C1", out_dir)
plot_spatial_rank2(st_c3, "C3", out_dir)

cat("\n========== Done! Results in", out_dir, "==========\n")
