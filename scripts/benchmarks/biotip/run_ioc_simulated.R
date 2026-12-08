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
# BioTIP tipping-point detection on the splatter_switch simulated data.
# Follows the single-cell workflow of the BioTIP Bioconductor vignette
# (Yang et al., NAR 2022), with fun="BioTIP" (shrinkage Ic).
#
# Inputs (prepared by 00_prep_data.py):
#   counts.csv.gz   genes x cells, log2(x+1)
#   samplesL.csv    cell -> state (Step discretized into 10 bins)
#
# Outputs:
#   ic_scores_cor.csv           per-state Ic (BioTIP) score
#   biotip_results_cor.RData    full objects for reproducibility

suppressPackageStartupMessages({
  library(BioTIP)
  library(igraph)
})

setwd(file.path(BASE, "derived"))

cat("== load data ==\n")
counts <- as.matrix(read.csv(gzfile("counts.csv.gz"), row.names = 1, check.names = FALSE))
samples_df <- read.csv("samplesL.csv", stringsAsFactors = FALSE)
samplesL <- split(samples_df$cell, samples_df$state)
# ensure states are ordered along Step (S1..S10 sort lexicographically)
samplesL <- samplesL[sort(names(samplesL))]
cat("counts dim:", dim(counts), "\n")
cat("n states:", length(samplesL), " sizes:", paste(lengths(samplesL), collapse=","), "\n")

# 1) gene preselection by relative transcript fluctuation (RTF)
cat("== sd_selection ==\n")
subcounts <- sd_selection(counts, samplesL, cutoff = 0.01)
cat("n selected genes per state:\n")
print(lengths(subcounts))

# 2) co-expression network + module partition
cat("== getNetwork / getCluster_methods ==\n")
igraphL <- getNetwork(subcounts, fdr = 0.1)
clusterL <- getCluster_methods(igraphL)
cat("clusterL names:", paste(names(clusterL), collapse=", "), "\n")

# 3) module-criticality index (MCI) with shrinkage (BioTIP score)
cat("== getMCI (fun=BioTIP) ==\n")
membersL <- getMCI(clusterL, subcounts, adjust.size = FALSE, fun = "cor")
cat("membersL names:", paste(names(membersL), collapse=", "), "\n")

# 4) top MCI modules -> biomodule candidates
min.size <- 10
n.state.candidate <- 20
topMCI <- getTopMCI(membersL[["members"]], membersL[["MCI"]], membersL[["MCI"]],
                    min = min.size, n = n.state.candidate)
# keep only states that actually yielded a module >= min.size (NA otherwise)
topMCI <- topMCI[!is.na(topMCI)]
cat("topMCI (non-NA):\n"); print(unlist(topMCI))

maxMCIms <- getMaxMCImember(membersL[["members"]], membersL[["MCI"]],
                            minsize = min.size, n = 3)
maxMCI <- getMaxStats(membersL[["MCI"]], maxMCIms[["idx"]])
cat("maxMCI per state:\n"); print(unlist(maxMCI))

# 5) critical transition signal (CTS) gene modules
# align maxMCI and members to the qualifying states only
keep_states <- names(topMCI)
CTS <- getCTS(maxMCI[keep_states], maxMCIms[["members"]][keep_states])
cat("CTS module sizes:\n"); print(lengths(CTS))

# 6) Ic score per state -> tipping point = state with max Ic
cat("== getIc (fun=BioTIP) ==\n")
ic_scores <- lapply(seq_along(CTS), function(i) {
  ic <- getIc(counts, samplesL, CTS[[i]], fun = "cor", PCC_sample.target = "average")
  ic
})
names(ic_scores) <- names(CTS)

# save
save(counts, samplesL, subcounts, igraphL, clusterL, membersL, topMCI, maxMCI,
     maxMCIms, CTS, ic_scores,
     file = "biotip_results_cor.RData")

# flatten Ic scores: take the max Ic across CTS modules per state
# (each CTS module gives one Ic vector over states; report the module with the
#  max overall Ic as the tipping-point detector)
ic_mat <- do.call(rbind, lapply(names(ic_scores), function(nm) {
  v <- ic_scores[[nm]]
  data.frame(module = nm, state = names(v), Ic = as.numeric(v), stringsAsFactors = FALSE)
}))
write.csv(ic_mat, "ic_scores_cor.csv", row.names = FALSE)

best <- ic_mat[which.max(ic_mat$Ic), ]
cat("\n== RESULT ==\n")
cat("Best (max Ic) state:", best$state, " Ic =", round(best$Ic, 4),
    " from module", best$module, "\n")
cat("Ic by state (best module):\n")
bm <- ic_mat[ic_mat$module == best$module, ]
print(bm[order(bm$state), ])

# ground truth: Step 40-45 (center 42.5)
cat("\nGround truth switch: Step 40-45 (center 42.5)\n")
