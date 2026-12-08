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
# CRC: rank2 RCTD visualization only
# 依赖 rank2_rctd_analysis.R 已跑完的结果文件
# 用法: Rscript rank2_rctd_visualization.R
# ============================================================
library(Seurat)
library(ggplot2)

out_dir <- file.path(BASE, "crc/rank2_rctd_results")

# ============================================================
# plot function
# ============================================================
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

# ============================================================
# load precomputed RCTD st objects and plot
# ============================================================
st_c1 <- readRDS(file.path(out_dir, "st_C1_RCTD.rds"))
st_c3 <- readRDS(file.path(out_dir, "st_C3_RCTD.rds"))

plot_spatial_rank2(st_c1, "C1", out_dir)
plot_spatial_rank2(st_c3, "C3", out_dir)

cat("\n========== Done! PDFs saved in", out_dir, "==========\n")
