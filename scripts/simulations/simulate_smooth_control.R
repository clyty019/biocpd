# --- resolve data/output roots (portable) ---
.biocpd_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
.biocpd_dir <- if (is.na(.biocpd_file)) getwd() else dirname(normalizePath(.biocpd_file))
while (!file.exists(file.path(.biocpd_dir, "config.py")) &&
       dirname(.biocpd_dir) != .biocpd_dir) {
  .biocpd_dir <- dirname(.biocpd_dir)
}
BASE <- Sys.getenv("BIOCPD_ROOT", unset = file.path(.biocpd_dir, "workspace"))
RESULTS <- Sys.getenv("BIOCPD_RESULTS", unset = file.path(.biocpd_dir, "results"))
# Smooth-fast vs abrupt-switch 对照模拟（Reviewer Comment 3）
# 严格复用 模拟数据.R 的生成流程（set.seed(123) + splatter paths + 手动扰动），
# 保证 base 轨迹、弱扰动 1/2、以及 50 个强扰动基因 genes_strong 与现有
# splatter_switch_expr_distinct.csv 完全一致；唯一区别是强扰动的包络形状：
#   - abrupt : 阶跃（steps 40-45 内 5 个 step 统一 x1.6，复现现有 simulated）
#   - smooth : 平滑三角包络（steps 35-50，峰值 x1.6 在 step 42.5）

library(splatter)
library(scater)

set.seed(123)

# 1. 基础参数（与 模拟数据.R 完全一致）
params <- newSplatParams()
params <- setParams(params, nGenes = 2000, batchCells = 6000)
sim <- splatSimulate(params,
                     method = "paths",
                     group.prob = 1,
                     path.from = 0,
                     path.nSteps = 100,
                     de.prob = 0.02,
                     de.facLoc = 1.1)
sim <- logNormCounts(sim)
sim <- runPCA(sim)

expr <- logcounts(sim)

# 2. 弱扰动 1（与 模拟数据.R 一致，消耗相同随机数）
steps_weak1 <- sample(seq(10, 30, by=1), 10)
genes_weak1 <- sample(1:nrow(expr), 30)
expr[genes_weak1, sim$Step %in% steps_weak1] <- expr[genes_weak1, sim$Step %in% steps_weak1] * 1.3

# 3. 弱扰动 2（与 模拟数据.R 一致）
steps_weak2 <- sample(seq(65, 70, by=1), 5)
genes_weak2 <- sample(1:nrow(expr), 30)
expr[genes_weak2, sim$Step %in% steps_weak2] <- expr[genes_weak2, sim$Step %in% steps_weak2] * 1.4

# 4. 强扰动基因/step（与 模拟数据.R 一致，消耗相同随机数 -> genes_strong 相同）
steps_strong <- sample(seq(40, 45, by=1), 5)
genes_strong <- sample(1:nrow(expr), 50)

# 保存 base（弱扰动后、强扰动前）
expr_base <- expr

# 5a. abrupt 版：阶跃 x1.6（复现现有 simulated）
expr_abrupt <- expr_base
expr_abrupt[genes_strong, sim$Step %in% steps_strong] <-
    expr_abrupt[genes_strong, sim$Step %in% steps_strong] * 1.6

# 5b. smooth 版：平滑三角包络 x1.0 -> x1.6 -> x1.0
expr_smooth <- expr_base
steps_smooth <- 35:50
mid <- 42.5
half <- (max(steps_smooth) - min(steps_smooth)) / 2
factors <- 1 + (1.6 - 1) * (1 - abs(steps_smooth - mid) / half)
for (i in seq_along(steps_smooth)) {
    idx <- sim$Step == steps_smooth[i]
    expr_smooth[genes_strong, idx] <- expr_smooth[genes_strong, idx] * factors[i]
}

# 6. 导出（cells x genes，与 模拟数据.R 的导出格式一致）
expr_abrupt_mat <- t(as.matrix(expr_abrupt))
expr_smooth_mat <- t(as.matrix(expr_smooth))
cell_meta <- as.data.frame(colData(sim))

OUT <- file.path(BASE, "simulated")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
write.csv(expr_abrupt_mat,
          file = file.path(OUT, "expression.csv"),
          row.names = TRUE)
write.csv(cell_meta,
          file = file.path(OUT, "metadata.csv"),
          row.names = TRUE)
write.csv(expr_smooth_mat,
          file = file.path(OUT, "smooth_expression.csv"),
          row.names = TRUE)
write.csv(cell_meta,
          file = file.path(OUT, "smooth_metadata.csv"),
          row.names = TRUE)

cat("steps_strong:", sort(steps_strong), "\n")
cat("n genes_strong:", length(genes_strong), "\n")
cat("smooth peak factors:", range(factors), "\n")
cat("done\n")
