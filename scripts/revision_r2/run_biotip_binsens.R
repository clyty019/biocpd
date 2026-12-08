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
# Native BioTIP + fixed-CTS Ic for one shifted-bin scheme.
# Usage:
#   Rscript 83_run_biotip_binsens.R --dir <scheme_dir> [--counts <csv.gz>]
#          [--baseline <biotip_results.RData>] [--tag <label>]

suppressPackageStartupMessages({
  library(BioTIP)
  library(igraph)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default = NULL) {
  i <- match(name, args)
  if (is.na(i) || i == length(args)) return(default)
  args[i + 1]
}
dir <- get_arg("--dir")
if (is.null(dir)) stop("--dir is required")
counts_path <- get_arg("--counts", file.path(BASE, "derived/counts.csv.gz"))
baseline <- get_arg("--baseline", file.path(BASE, "derived/biotip_results.RData"))
tag <- get_arg("--tag", basename(dir))

set.seed(42)
dir.create(dir, recursive = TRUE, showWarnings = FALSE)

cat("== scheme:", tag, "==\n")
cat("dir:", dir, "\n")
counts <- as.matrix(read.csv(gzfile(counts_path), row.names = 1, check.names = FALSE))
samples_df <- read.csv(file.path(dir, "samplesL.csv"), stringsAsFactors = FALSE)
edges_df <- read.csv(file.path(dir, "state_edges.csv"), stringsAsFactors = FALSE)

# order states numerically, not lexicographically
lev <- unique(samples_df[order(samples_df$state_index), c("state", "state_index")])
samplesL <- split(samples_df$cell, samples_df$state)
samplesL <- samplesL[lev$state]
cat("counts dim:", dim(counts), "\n")
cat("n states:", length(samplesL), " sizes:", paste(lengths(samplesL), collapse = ","), "\n")

if (!setequal(colnames(counts), unlist(samplesL))) {
  stop("cell names in counts and samplesL do not match")
}

write_status <- function(mode, status, error = "", extra = list()) {
  row <- data.frame(
    scheme_id = tag, mode = mode, status = status, error = error,
    n_states = length(samplesL), R_version = R.version.string,
    BioTIP_version = as.character(packageVersion("BioTIP")),
    stringsAsFactors = FALSE
  )
  for (k in names(extra)) row[[k]] <- extra[[k]]
  f <- file.path(dir, paste0("run_status_", mode, ".csv"))
  write.csv(row, f, row.names = FALSE)
}

# ---------------------------------------------------------------------------
# 1. Native BioTIP workflow
# ---------------------------------------------------------------------------
cat("== native BioTIP ==\n")
native <- tryCatch({
  subcounts <- sd_selection(counts, samplesL, cutoff = 0.01)
  cat("selected genes per state:",
      paste(range(lengths(subcounts)), collapse = "-"), "\n")
  igraphL <- getNetwork(subcounts, fdr = 0.1)
  clusterL <- getCluster_methods(igraphL)
  membersL <- getMCI(clusterL, subcounts, adjust.size = FALSE, fun = "BioTIP")
  topMCI <- getTopMCI(membersL[["members"]], membersL[["MCI"]],
                      membersL[["MCI"]], min = 10, n = 20)
  topMCI <- topMCI[!is.na(topMCI)]
  if (length(topMCI) == 0) stop("getTopMCI returned no module")
  maxMCIms <- getMaxMCImember(membersL[["members"]], membersL[["MCI"]],
                              minsize = 10, n = 3)
  maxMCI <- getMaxStats(membersL[["MCI"]], maxMCIms[["idx"]])
  keep_states <- names(topMCI)
  CTS <- getCTS(maxMCI[keep_states], maxMCIms[["members"]][keep_states])
  ic_scores <- lapply(seq_along(CTS), function(i) {
    getIc(counts, samplesL, CTS[[i]], fun = "BioTIP",
          PCC_sample.target = "average")
  })
  names(ic_scores) <- names(CTS)
  ic_mat <- do.call(rbind, lapply(names(ic_scores), function(nm) {
    v <- ic_scores[[nm]]
    data.frame(module = nm, state = names(v), Ic = as.numeric(v),
               stringsAsFactors = FALSE)
  }))
  write.csv(ic_mat, file.path(dir, "ic_scores.csv"), row.names = FALSE)
  best <- ic_mat[which.max(ic_mat$Ic), ]
  write.csv(data.frame(
    best_module = best$module, n_genes = length(CTS[[best$module]]),
    tipping_state = best$state, observed_Ic = best$Ic,
    permutation = "not_run_for_bin_phase_sensitivity",
    stringsAsFactors = FALSE
  ), file.path(dir, "p_value_results.csv"), row.names = FALSE)
  save(counts, samplesL, subcounts, igraphL, clusterL, membersL, topMCI,
       maxMCI, maxMCIms, CTS, ic_scores, file = file.path(dir, "biotip_results.RData"))
  write_status("native", "ok", "",
               list(n_selected_min = min(lengths(subcounts)),
                    n_selected_max = max(lengths(subcounts)),
                    best_module = best$module,
                    tipping_state = best$state,
                    observed_Ic = best$Ic,
                    n_genes = length(CTS[[best$module]])))
  cat("native ok: best module", best$module, "state", best$state,
      "Ic", round(best$Ic, 4), "\n")
  TRUE
}, error = function(e) {
  msg <- conditionMessage(e)
  cat("native FAILED:", msg, "\n")
  write_status("native", "failed", msg)
  FALSE
})

# ---------------------------------------------------------------------------
# 2. Fixed-CTS module Ic (isolates boundary effect)
# ---------------------------------------------------------------------------
cat("== fixed CTS module ==\n")
fixed <- tryCatch({
  benv <- new.env()
  load(baseline, envir = benv)
  gene_module <- benv$CTS[["S9_41_46"]]
  if (is.null(gene_module)) stop("baseline CTS[['S9_41_46']] not found")
  ic <- getIc(counts, samplesL, gene_module, fun = "BioTIP",
              PCC_sample.target = "average")
  out <- data.frame(state = names(ic), Ic = as.numeric(ic),
                    stringsAsFactors = FALSE)
  out <- merge(out, edges_df[, c("state_id", "state_index", "lo", "hi")],
               by.x = "state", by.y = "state_id", all.x = TRUE)
  out <- out[order(out$state_index), ]
  write.csv(out, file.path(dir, "fixed_module_ic.csv"), row.names = FALSE)
  best <- out[which.max(out$Ic), ]
  write_status("fixed_cts", "ok", "",
               list(best_module = "S9_41_46",
                    tipping_state = best$state,
                    observed_Ic = best$Ic,
                    n_genes = length(gene_module)))
  cat("fixed ok: max Ic", round(best$Ic, 4), "at", best$state, "\n")
  TRUE
}, error = function(e) {
  msg <- conditionMessage(e)
  cat("fixed FAILED:", msg, "\n")
  write_status("fixed_cts", "failed", msg)
  FALSE
})

writeLines(capture.output(sessionInfo()), file.path(dir, "sessionInfo.txt"))
cat("done:", tag, "native", native, "fixed", fixed, "\n")
