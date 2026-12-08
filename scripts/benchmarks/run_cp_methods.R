# --- resolve data/output roots (portable) ---
.biocpd_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
.biocpd_dir <- if (is.na(.biocpd_file)) getwd() else dirname(normalizePath(.biocpd_file))
while (!file.exists(file.path(.biocpd_dir, "config.py")) &&
       dirname(.biocpd_dir) != .biocpd_dir) {
  .biocpd_dir <- dirname(.biocpd_dir)
}
BASE <- Sys.getenv("BIOCPD_ROOT", unset = file.path(.biocpd_dir, "workspace"))
RESULTS <- Sys.getenv("BIOCPD_RESULTS", unset = file.path(.biocpd_dir, "results"))

library(changepoint)
library(bcp)
library(ecp)
library(Rbeast)
library(wbs)

signal_1d <- scan(file.path(RESULTS, "/simulated/signal_1d.csv"), sep=",")
bin_centers <- scan(file.path(RESULTS, "/simulated/bin_centers.csv"), sep=",")
X_pca <- as.matrix(read.csv(file.path(RESULTS, "/simulated/X_pca_top50.csv"), header=FALSE))
n_bins <- length(signal_1d)
pseudotime <- scan(file.path(RESULTS, "/simulated/pseudotime_sim.csv"), sep=",")

results <- list()

# M1: PELT
tryCatch({
    fit_pelt <- cpt.mean(signal_1d, method="PELT", penalty="SIC")
    cp_pelt <- cpts(fit_pelt)
    cp_pelt <- cp_pelt[cp_pelt < n_bins]
    if(length(cp_pelt) > 0) {
        results[["PELT"]] <- data.frame(t=bin_centers[cp_pelt], confidence=1.0)
    } else {
        results[["PELT"]] <- data.frame(t=numeric(), confidence=numeric())
    }
}, error=function(e) { results[["PELT"]] <<- data.frame(t=numeric(), confidence=numeric()) })

# M2: BinSeg
tryCatch({
    fit_bs <- cpt.mean(signal_1d, method="BinSeg", Q=5, penalty="MBIC")
    cp_bs <- cpts(fit_bs)
    cp_bs <- cp_bs[cp_bs < n_bins]
    if(length(cp_bs) > 0) {
        results[["BinSeg"]] <- data.frame(t=bin_centers[cp_bs], confidence=seq(1, 0.5, length.out=length(cp_bs)))
    } else {
        results[["BinSeg"]] <- data.frame(t=numeric(), confidence=numeric())
    }
}, error=function(e) { results[["BinSeg"]] <<- data.frame(t=numeric(), confidence=numeric()) })

# M3: AMOC
tryCatch({
    fit_amoc <- cpt.mean(signal_1d, method="AMOC", penalty="Asymptotic")
    cp_amoc <- cpts(fit_amoc)
    cp_amoc <- cp_amoc[cp_amoc < n_bins]
    if(length(cp_amoc) > 0) {
        results[["AMOC"]] <- data.frame(t=bin_centers[cp_amoc], confidence=1.0)
    } else {
        results[["AMOC"]] <- data.frame(t=numeric(), confidence=numeric())
    }
}, error=function(e) { results[["AMOC"]] <<- data.frame(t=numeric(), confidence=numeric()) })

# M4: Bayesian CP
tryCatch({
    fit_bcp <- bcp(signal_1d)
    bcp_probs <- fit_bcp$posterior.prob
    cp_idx <- which(bcp_probs > 0.5)
    cp_idx <- cp_idx[cp_idx > 1 & cp_idx < n_bins]
    if(length(cp_idx) > 0) {
        results[["BCP"]] <- data.frame(t=bin_centers[cp_idx], confidence=bcp_probs[cp_idx])
    } else {
        results[["BCP"]] <- data.frame(t=numeric(), confidence=numeric())
    }
}, error=function(e) { results[["BCP"]] <<- data.frame(t=numeric(), confidence=numeric()) })

# M5: ECP (multidimensional)
tryCatch({
    set.seed(42)
    bin_labels <- cut(pseudotime, breaks=100, labels=FALSE)
    bin_pca <- t(sapply(1:100, function(b) {
        idx <- which(bin_labels == b)
        if(length(idx) > 0) colMeans(X_pca[idx, 1:min(50, ncol(X_pca))]) else rep(0, min(50, ncol(X_pca)))
    }))
    fit_ecp <- e.divisive(bin_pca, k=5, R=199)
    cp_ecp <- fit_ecp$estimates
    cp_ecp <- cp_ecp[cp_ecp > 1 & cp_ecp <= 100]
    if(length(cp_ecp) > 0) {
        results[["ECP"]] <- data.frame(t=bin_centers[cp_ecp-1], confidence=1.0)
    } else {
        results[["ECP"]] <- data.frame(t=numeric(), confidence=numeric())
    }
}, error=function(e) { results[["ECP"]] <<- data.frame(t=numeric(), confidence=numeric()) })

# M6: KCpRS (if available)
if("kcpRS" %in% rownames(installed.packages())) {
    tryCatch({
        set.seed(42)
        bin_labels <- cut(pseudotime, breaks=100, labels=FALSE)
        bin_pca <- t(sapply(1:100, function(b) {
            idx <- which(bin_labels == b)
            if(length(idx) > 0) colMeans(X_pca[idx, 1:min(50, ncol(X_pca))]) else rep(0, min(50, ncol(X_pca)))
        }))
        fit_kcp <- kcpRS::kcpRS(bin_pca, K=5)
        cp_kcp <- fit_kcp$CP
        if(length(cp_kcp) > 0) {
            results[["KCpRS"]] <- data.frame(t=bin_centers[cp_kcp], confidence=1.0)
        } else {
            results[["KCpRS"]] <- data.frame(t=numeric(), confidence=numeric())
        }
    }, error=function(e) { results[["KCpRS"]] <<- data.frame(t=numeric(), confidence=numeric()) })
} else {
    results[["KCpRS"]] <- data.frame(t=numeric(), confidence=numeric())
}

# M7: Rbeast
tryCatch({
    fit_beast <- beast(signal_1d, season="none", quiet=TRUE)
    cp_prob <- fit_beast$trend$cp
    cp_idx <- which(cp_prob > 0.5)
    if(length(cp_idx) > 0) {
        results[["Rbeast"]] <- data.frame(t=bin_centers[cp_idx], confidence=cp_prob[cp_idx])
    } else {
        results[["Rbeast"]] <- data.frame(t=numeric(), confidence=numeric())
    }
}, error=function(e) { results[["Rbeast"]] <<- data.frame(t=numeric(), confidence=numeric()) })

# M8: WBS
tryCatch({
    fit_wbs <- wbs(signal_1d)
    cp_wbs <- changepoints(fit_wbs)
    cp_wbs <- cp_wbs$cpt.th[[1]]
    cp_wbs <- cp_wbs[cp_wbs > 1 & cp_wbs < n_bins]
    if(length(cp_wbs) > 0) {
        results[["WBS"]] <- data.frame(t=bin_centers[cp_wbs], confidence=1.0)
    } else {
        results[["WBS"]] <- data.frame(t=numeric(), confidence=numeric())
    }
}, error=function(e) { results[["WBS"]] <<- data.frame(t=numeric(), confidence=numeric()) })

# Save results
for(nm in names(results)) {
    write.csv(results[[nm]], file=paste0(file.path(RESULTS, "/simulated/"), nm, "_cp.csv"), row.names=FALSE)
    cat(nm, ":", nrow(results[[nm]]), "changepoints\n")
}
