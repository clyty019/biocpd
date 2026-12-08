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
# Generic BioTIP runner: reads counts.csv.gz + samplesL.csv in a working dir,
# runs the single-cell BioTIP workflow (fun="BioTIP"), writes ic_scores_cor.csv.
# Ic is computed per state's top-1 biomodule (getMaxMCImember), then the
# module with the highest Ic across states is the tipping-point detector.
# Usage: Rscript run_biotip_generic.R <dataset_dir>
args <- commandArgs(trailingOnly = TRUE)
ddir <- args[1]
setwd(ddir)
suppressPackageStartupMessages({ library(BioTIP); library(igraph) })

counts <- as.matrix(read.csv(gzfile("counts.csv.gz"), row.names = 1, check.names = FALSE))
samples_df <- read.csv("samplesL.csv", stringsAsFactors = FALSE)
samplesL <- split(samples_df$cell, samples_df$state)
ord <- order(as.integer(sub("^S([0-9]+).*", "\\1", names(samplesL))))
samplesL <- samplesL[ord]

cat("counts dim:", dim(counts), " n_states:", length(samplesL), "\n")

subcounts <- sd_selection(counts, samplesL, cutoff = 0.2)
igraphL <- getNetwork(subcounts, fdr = 0.1)
clusterL <- getCluster_methods(igraphL)
membersL <- getMCI(clusterL, subcounts, adjust.size = FALSE, fun = "cor")

# top-1 biomodule per state; lower minsize until some states yield a module
maxMCI <- NULL
for (min.size in c(10, 5, 3)) {
  maxMCIms <- getMaxMCImember(membersL[["members"]], membersL[["MCI"]],
                              minsize = min.size, n = 1)
  maxMCI <- getMaxStats(membersL[["MCI"]], maxMCIms[["idx"]])
  if (length(maxMCI) > 0) break
}

if (length(maxMCI) == 0) {
  write.csv(data.frame(module = character(0), state = character(0), Ic = numeric(0)),
            "ic_scores_cor.csv", row.names = FALSE)
  cat("NO_CTS\n")
  quit(save = "no", status = 0)
}

# Ic for each state's top biomodule
ic_list <- lapply(names(maxMCI), function(st) {
  g <- maxMCIms[["members"]][[st]]
  if (is.null(g) || length(g) < 2) return(NULL)
  tryCatch(getIc(counts, samplesL, g, fun = "cor", PCC_sample.target = "average"),
           error = function(e) NULL)
})
names(ic_list) <- names(maxMCI)
ic_list <- ic_list[!sapply(ic_list, is.null)]

if (length(ic_list) == 0) {
  write.csv(data.frame(module = character(0), state = character(0), Ic = numeric(0)),
            "ic_scores_cor.csv", row.names = FALSE)
  cat("NO_IC\n")
  quit(save = "no", status = 0)
}

ic_mat <- do.call(rbind, lapply(names(ic_list), function(nm) {
  v <- ic_list[[nm]]
  data.frame(module = nm, state = names(v), Ic = as.numeric(v), stringsAsFactors = FALSE)
}))
write.csv(ic_mat, "ic_scores_cor.csv", row.names = FALSE)

best <- ic_mat[which.max(ic_mat$Ic), ]
cat("BEST module=", best$module, " state=", best$state, " Ic=", round(best$Ic, 4),
    " n_modules=", length(ic_list), " min.size=", min.size, "\n")
save(counts, samplesL, subcounts, membersL, maxMCI, maxMCIms, ic_list, min.size,
     file = "biotip_results_cor.RData")
