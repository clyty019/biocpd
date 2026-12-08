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
# CRC RCTD 空间可视化 — 在 R/RStudio 中直接运行
# 前提：已运行 rank1_rctd_analysis.R 生成了 st_C1_RCTD.rds 等文件
# ============================================================
library(Seurat)
library(ggplot2)

out_dir <- file.path(BASE, "crc/rank1_rctd_results")

# ---- 加载已保存的 RCTD 结果 ----
st1 <- readRDS(file.path(out_dir, "st_C1_RCTD.rds"))
st3 <- readRDS(file.path(out_dir, "st_C3_RCTD.rds"))
w1  <- as.matrix(read.csv(file.path(out_dir, "weight_RCTD_C1.csv"), row.names = 1))
w3  <- as.matrix(read.csv(file.path(out_dir, "weight_RCTD_C3.csv"), row.names = 1))

# ---- 把 TippingPeak1_Cells 的 RCTD 权重写到 Seurat 对象的 meta.data ----
add_tipping_weight <- function(st_obj, weights) {
  if ("TippingPeak1_Cells" %in% colnames(weights)) {
    tp1_w <- weights[, "TippingPeak1_Cells"]
    names(tp1_w) <- rownames(weights)
    st_obj$TippingPeak1_weight <- tp1_w[colnames(st_obj)]
  }
  # highlight 分组
  st_obj$rank1_highlight <- ifelse(
    st_obj$RCTD_first_type == "TippingPeak1_Cells",
    "TippingPeak1_Cells",
    "Other_cell_types"
  )
  return(st_obj)
}

st1 <- add_tipping_weight(st1, w1)
st3 <- add_tipping_weight(st3, w3)

# ---- 配色 ----
highlight_cols <- c("TippingPeak1_Cells" = "#8B0000", "Other_cell_types" = "#D3D3D3")

make_red_palette <- function(st_obj) {
  cell_types <- unique(st_obj$RCTD_first_type)
  n <- length(cell_types)
  pal <- colorRampPalette(
    c("#FFF5F0", "#FC9272", "#FB6A4A", "#DE2D26", "#A50F15", "#67000D")
  )(n)
  other_types <- setdiff(cell_types, "TippingPeak1_Cells")
  ordered_types <- c(other_types, "TippingPeak1_Cells")
  setNames(pal, ordered_types)
}

# ============================================================
# C1 — 3 张图
# ============================================================

# 图1: TippingPeak1_Cells 高亮分布
pdf(file.path(out_dir, "SpatialDimPlot_TippingPeak1_C1.pdf"), width = 7, height = 6)
SpatialDimPlot(st1, group.by = "rank1_highlight", cols = highlight_cols,
               pt.size.factor = 1, stroke = 0) +
  ggtitle("C1 - TippingPeak1_Cells Distribution") +
  theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
        legend.title = element_text(size = 10),
        legend.text  = element_text(size = 9))
dev.off()

# 图2: 全细胞类型组成
pdf(file.path(out_dir, "SpatialDimPlot_AllCellTypes_C1.pdf"), width = 8, height = 6)
SpatialDimPlot(st1, group.by = "RCTD_first_type", cols = make_red_palette(st1),
               pt.size.factor = 1, stroke = 0) +
  ggtitle("C1 - RCTD Cell Type Composition") +
  theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
        legend.title = element_text(size = 10),
        legend.text  = element_text(size = 8))
dev.off()

# 图3: TippingPeak1_Cells 权重连续图
pdf(file.path(out_dir, "SpatialFeaturePlot_TippingPeak1Weight_C1.pdf"), width = 7, height = 6)
SpatialFeaturePlot(st1, features = "TippingPeak1_weight",
                   pt.size.factor = 1, stroke = 0) +
  scale_fill_gradientn(
    colors = c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D"),
    name = "TippingPeak1\nWeight", limits = c(0, 1)) +
  ggtitle("C1 - TippingPeak1_Cells RCTD Weight") +
  theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5))
dev.off()

# ============================================================
# C3 — 3 张图
# ============================================================

pdf(file.path(out_dir, "SpatialDimPlot_TippingPeak1_C3.pdf"), width = 7, height = 6)
SpatialDimPlot(st3, group.by = "rank1_highlight", cols = highlight_cols,
               pt.size.factor = 1, stroke = 0) +
  ggtitle("C3 - TippingPeak1_Cells Distribution") +
  theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
        legend.title = element_text(size = 10),
        legend.text  = element_text(size = 9))
dev.off()

pdf(file.path(out_dir, "SpatialDimPlot_AllCellTypes_C3.pdf"), width = 8, height = 6)
SpatialDimPlot(st3, group.by = "RCTD_first_type", cols = make_red_palette(st3),
               pt.size.factor = 1, stroke = 0) +
  ggtitle("C3 - RCTD Cell Type Composition") +
  theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
        legend.title = element_text(size = 10),
        legend.text  = element_text(size = 8))
dev.off()

pdf(file.path(out_dir, "SpatialFeaturePlot_TippingPeak1Weight_C3.pdf"), width = 7, height = 6)
SpatialFeaturePlot(st3, features = "TippingPeak1_weight",
                   pt.size.factor = 1, stroke = 0) +
  scale_fill_gradientn(
    colors = c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D"),
    name = "TippingPeak1\nWeight", limits = c(0, 1)) +
  ggtitle("C3 - TippingPeak1_Cells RCTD Weight") +
  theme(plot.title = element_text(size = 14, face = "bold", hjust = 0.5))
dev.off()

cat("All 6 plots saved to", out_dir, "\n")
