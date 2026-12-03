# Paper 3, described, not tested (predictions/paper3_habit.md; https://doi.org/10.17605/OSF.IO/HKAR9): the loss flip
# within person. Script 66d found that, summed over people, NOVA over-predicts staying after a loss early in the
# session and under-predicts it late. Is that each person changing, or different people sitting on different decks
# early and late?
# For each person with at least three losses on the trial before in both trials 2-34 and trials 68-100: NOVA's miss on
# staying after a loss (the share that stayed minus the mean predicted probability of staying) in the late third minus
# the early third. Then the mean across people, its SE (sd / sqrt(n)), z = mean / SE, and how many people show a rise.
# The same with NOVA + habit; the same for the raw share that stayed (no model); and, for contrast, all of it after
# gains. Predictions are held-out, each choice from the fold fit that never saw it (script 54 for NOVA, script 66b for
# NOVA + habit), recomputed and checked as in script 66d.
# The build sample now; Horstmann once T1's fits exist (the script refuses it before).
# Usage (from the project folder):
#   Rscript scripts/66h_flip_within.R <replication438|horstmann> > output/pooled/flip_within_<data>.txt
source("scripts/43_prereg_data.R")
source("scripts/66_nova_variants.R")
data_name <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(data_name %in% c("replication438", "horstmann"))
fold_file <- function(mn, f) sprintf("output/pooled/cv/%s/%s_fold%02d.rds", data_name, mn, f)
if (!all(file.exists(fold_file("nova_habit", 1:10)))) stop("NOVA + habit's ten fold fits are needed (for Horstmann: after T1)")
d <- load_kept(data_name)
n <- nrow(d$choice)
rows <- readRDS(sprintf("output/prereg/stacking_%s.rds", data_name))$rows   # trials 2-100

# Every deck's predicted probability (script 66d's model_probs)
model_probs <- function(par, choice, win, loss, habit = FALSE) {
  Arew <- par[1]; Apun <- par[2]; K <- 3^par[3] - 1
  betaF <- par[4]; betaP <- par[5]; alpha <- par[6]; Q0 <- par[7]; D <- par[8]
  betaH <- if (habit) par[9] else 0
  Ev <- rep(Q0, 4)
  EF <- PS <- H <- c(0, 0, 0, 0)
  P <- matrix(NA, length(choice), 4)
  for (t in seq_along(choice)) {
    j <- choice[t]
    V <- Ev + EF * betaF + PS * betaP + H * betaH
    P[t, ] <- exp(V - max(V)) / sum(exp(V - max(V)))
    x <- (win[t] + loss[t]) / 100
    sgn <- sign(x)
    u <- sgn * abs(x)^alpha
    if (x >= 0) { a_chosen <- Arew; a_unchosen <- Apun } else { a_chosen <- Apun; a_unchosen <- Arew }
    Ev[-j] <- D * Ev[-j]
    Ev[j] <- Ev[j] + a_chosen * (u - Ev[j])
    EF[j] <- EF[j] + a_chosen * (sgn - EF[j])
    EF[-j] <- EF[-j] + a_unchosen * (-sgn / 3 - EF[-j])
    PS <- PS / (1 + K)
    PS[j] <- 1 / (1 + K)
    H[j] <- H[j] + 1 / 100
  }
  P
}
specs <- list(nova = list(names = nova_names, habit = FALSE),
              nova_habit = list(names = nova_variants$nova_habit$names, habit = TRUE))
p_stay <- matrix(NA, nrow(rows), 2, dimnames = list(NULL, names(specs)))
worst <- c(nova = 0, nova_habit = 0)
for (mn in names(specs)) for (f in 1:10) {
  r <- readRDS(fold_file(mn, f))
  o <- order(r$fit$subj)
  fit <- r$fit[o, ]
  saved <- r$heldout_lp[o, , drop = FALSE]
  if (is.null(colnames(saved))) colnames(saved) <- test_trials(f)
  stopifnot(identical(as.integer(fit$subj), as.integer(d$kept)))
  for (i in 1:n) {
    P <- model_probs(unlist(fit[i, specs[[mn]]$names]), d$choice[i, ], d$win[i, ], d$loss[i, ], specs[[mn]]$habit)
    k <- which(rows$subj == i & rows$fold == f)
    t <- rows$trial[k]
    p_stay[k, mn] <- P[cbind(t, d$choice[i, t - 1])]
    worst[mn] <- max(worst[mn], abs(log(P[cbind(t, d$choice[i, t])]) - saved[i, as.character(t)]))
  }
}
cat("Paper 3, the loss flip within person,", data_name, format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
cat("check, recomputed held-out log-probabilities against the saved ones (largest difference):",
    paste(sprintf("%s %.1g", names(worst), worst), collapse = ", "), "\n")
stopifnot(all(worst < 1e-6))

prev_net <- d$win[cbind(rows$subj, rows$trial - 1)] + d$loss[cbind(rows$subj, rows$trial - 1)]
stayed <- d$choice[cbind(rows$subj, rows$trial)] == d$choice[cbind(rows$subj, rows$trial - 1)]
third <- ifelse(rows$trial <= 34, "early", ifelse(rows$trial >= 68, "late", "middle"))

flip <- function(after_loss, value, label) {
  sel <- if (after_loss) prev_net < 0 else prev_net >= 0
  out <- sapply(1:n, function(i) {
    e <- which(rows$subj == i & sel & third == "early")
    l <- which(rows$subj == i & sel & third == "late")
    if (length(e) < 3 || length(l) < 3) return(NA)
    mean(value[l]) - mean(value[e])
  })
  x <- out[!is.na(out)]
  se <- sd(x) / sqrt(length(x))
  cat(sprintf("  %-38s people %3d  mean %+.4f  SE %.4f  z %6.2f  rises for %3d (%2.0f%%)\n", label, length(x), mean(x), se,
              mean(x) / se, sum(x > 0), 100 * mean(x > 0)))
  invisible(out)
}
for (after_loss in c(TRUE, FALSE)) {
  cat(sprintf("\nAfter %s (late third minus early third, within each person with at least three in each):\n",
              if (after_loss) "a loss" else "a gain"))
  flip(after_loss, stayed, "share that stayed (no model)")
  flip(after_loss, stayed - p_stay[, "nova"], "NOVA's miss (stayed - predicted)")
  flip(after_loss, stayed - p_stay[, "nova_habit"], "NOVA + habit's miss (stayed - predicted)")
}
cat("\nA positive miss rise means the model under-predicts staying more late than early in the same people. If NOVA's\n",
    "rises after losses within people, the flip is people changing over the session, not who sits on which deck.\n", sep = "")
