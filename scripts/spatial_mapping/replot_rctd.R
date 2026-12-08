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
# Re-plot with larger points + SpatialFeaturePlot for TippingPeak1
# ============================================================
library(Seurat)
library(ggplot2)

out_dir <- file.path(BASE, "gastric/rank1_rctd_results_5pct")

# CNS red palette
cns_red_gradient <- c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D")

plot_spatial_rank1 <- function(st_obj, weights, sample_name, out_dir) {
  cat("Plotting", sample_name, "...\n")

  # ---- Extract TippingPeak1_Cells weight for each spot ----
  if ("TippingPeak1_Cells" %in% colnames(weights)) {
    tp1_weights <- weights[, "TippingPeak1_Cells"]
    names(tp1_weights) <- rownames(weights)
    st_obj$TippingPeak1_weight <- tp1_weights[colnames(st_obj)]
  }

  # ---- Highlight plot: TippingPeak1 vs Others ----
  st_obj$rank1_highlight <- ifelse(
    st_obj$RCTD_first_type == "TippingPeak1_Cells",
    "TippingPeak1_Cells",
    "Other_cell_types"
  )
  highlight_cols <- c("TippingPeak1_Cells" = "#8B0000", "Other_cell_types" = "#D3D3D3")

  p_highlight <- SpatialDimPlot(st_obj,
                                group.by = "rank1_highlight",
                                cols = highlight_cols,
                                pt.size.factor = 1,
                                stroke = 0) +
    ggtitle(paste(sample_name, "- TippingPeak1_Cells Distribution")) +
    theme(
      plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
      legend.title = element_text(size = 10),
      legend.text  = element_text(size = 9)
    )

  pdf_file_hl <- file.path(out_dir, paste0("SpatialDimPlot_TippingPeak1_", sample_name, ".pdf"))
  ggsave(pdf_file_hl, plot = p_highlight, width = 7, height = 6,
         device = "pdf", dpi = 300)
  cat("Saved highlight plot.\n")

  # ---- Full cell type composition ----
  cell_types <- unique(st_obj$RCTD_first_type)
  n_types <- length(cell_types)
  sorted_colors <- colorRampPalette(
    c("#FFF5F0", "#FC9272", "#FB6A4A", "#DE2D26", "#A50F15", "#67000D")
  )(n_types)
  other_types <- setdiff(cell_types, "TippingPeak1_Cells")
  ordered_types <- c(other_types, "TippingPeak1_Cells")
  red_dominant_colors <- setNames(sorted_colors, ordered_types)

  p_full <- SpatialDimPlot(st_obj,
                           group.by = "RCTD_first_type",
                           cols = red_dominant_colors,
                           pt.size.factor = 1,
                           stroke =0) +
    ggtitle(paste(sample_name, "- RCTD Cell Type Composition")) +
    theme(
      plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
      legend.title = element_text(size = 10),
      legend.text  = element_text(size = 8)
    )

  pdf_file_full <- file.path(out_dir, paste0("SpatialDimPlot_AllCellTypes_", sample_name, ".pdf"))
  ggsave(pdf_file_full, plot = p_full, width = 8, height = 6,
         device = "pdf", dpi = 300)
  cat("Saved full composition plot.\n")

  # ---- SpatialFeaturePlot: TippingPeak1_Cells weight ----
  p_weight <- SpatialFeaturePlot(st_obj,
                                 features = "TippingPeak1_weight",
                                 pt.size.factor = 1,
                                 stroke = 0) +
    scale_fill_gradientn(
      colors = c("#FFF5F0", "#FCBBA1", "#FB6A4A", "#DE2D26", "#67000D"),
      name = "TippingPeak1\nWeight",
      limits = c(0, 1)
    ) +
    ggtitle(paste(sample_name, "- TippingPeak1_Cells RCTD Weight")) +
    theme(
      plot.title = element_text(size = 14, face = "bold", hjust = 0.5)
    )

  pdf_file_wt <- file.path(out_dir, paste0("SpatialFeaturePlot_TippingPeak1Weight_", sample_name, ".pdf"))
  ggsave(pdf_file_wt, plot = p_weight, width = 7, height = 6,
         device = "pdf", dpi = 300)
  cat("Saved weight feature plot.\n")
}

# ---- Reload results and re-plot ----
cat("Loading saved results...\n")

st1 <- readRDS(file.path(out_dir, "st_sample1_21_01675_RCTD.rds"))
st3 <- readRDS(file.path(out_dir, "st_sample3_20_00331_RCTD.rds"))
w1  <- as.matrix(read.csv(file.path(out_dir, "weight_RCTD_sample1_21_01675.csv"), row.names = 1))
w3  <- as.matrix(read.csv(file.path(out_dir, "weight_RCTD_sample3_20_00331.csv"), row.names = 1))

plot_spatial_rank1(st1, w1, "Sample1_21_01675", out_dir)
plot_spatial_rank1(st3, w3, "Sample3_20_00331", out_dir)

cat("\nAll plots regenerated with pt.size.factor=3.\n")
