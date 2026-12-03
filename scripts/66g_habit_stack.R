# Paper 3: habit in the stack (predictions/paper3_habit.md; registered in https://doi.org/10.17605/OSF.IO/HKAR9).
#   T1b (Horstmann; a test): the shrinkage mix of nine with NOVA + habit (group prior) added beats the same mix with
#        NOVA (group prior) added, on held-out choices, z > 1.645 (one-sided).
#   Described: the same comparison in the replication sample (the build sample, so not a test); in both samples, the
#        mix of ten (the nine and the student networks) with each added, and the students' shared weight in each (if
#        it falls when habit is in the mix, habit has taken over part of what only the networks carried); the shared
#        mixes in place of the shrinkage mixes; and each addition against the mix of nine alone.
# The mix of nine is H3DSB's: the eight models fit to each participant (script 46) and NOVA fit to each participant
# (scripts 50c and 50d), made as in script 64 (mix_score and shrink_mix below are script 64's, unchanged): stacking
# of held-out predictions, weights never fit on the fold being scored, the shrinkage lambda chosen for each fold on
# the other nine. Checked: the mixes of nine and ten made here equal script 64's (output/rnn/real_results.rds).
# The predictors added: NOVA with a group prior (script 54; output/pooled/score_<data>.rds) and NOVA + habit with a
# group prior (script 66b; output/pooled/cv/<data>/nova_habit_foldXX.rds), each held-out choice predicted by the fold
# fit that never saw it.
# Each comparison: d_i = participant i's summed log-probability under the first mix minus the second; the sum of d,
# SE = sd(d) x sqrt(N), z = sum / SE, and how many participants have d_i > 0.
# Usage (from the project folder):
#   Rscript scripts/66g_habit_stack.R <horstmann|replication438> > output/pooled/habit_stack_<data>.txt
library(loo)
source("scripts/43_prereg_data.R")
dn <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(dn %in% c("horstmann", "replication438"))
cores <- max(1, parallel::detectCores() - 1)             # for the mixes' personal weights (parallel::mclapply)

# ---------------------------------------------------------------------------------- script 64's helpers, unchanged
z_test <- function(d) {
  d <- d[!is.na(d)]
  se <- sd(d) * sqrt(length(d))
  c(sum = sum(d), se = se, z = sum(d) / se, n = length(d), better = sum(d > 0))
}
mix_score <- function(lp_rows, w) {
  ok <- w > 0
  a <- sweep(lp_rows[, ok, drop = FALSE], 2, log(w[ok]), "+")
  mx <- apply(a, 1, max)
  mx + log(rowSums(exp(a - mx)))
}
shrink_mix <- function(L, rows) {
  n <- max(rows$subj)
  w_grp_f <- t(sapply(1:10, function(f) as.numeric(stacking_weights(L[rows$fold != f, ]))))
  shared <- rep(NA, nrow(rows))
  for (f in 1:10) shared[rows$fold == f] <- mix_score(L[rows$fold == f, ], w_grp_f[f, ])
  own_rows <- split(seq_len(nrow(rows)), rows$subj)
  lambdas <- seq(0, 1, by = 0.1)
  one <- function(i) {
    k <- own_rows[[i]]
    sc <- matrix(NA, length(k), length(lambdas))
    fb <- 0
    for (f in 1:10) {
      w <- tryCatch(as.numeric(stacking_weights(L[k[rows$fold[k] != f], ])), error = function(e) NULL)
      if (is.null(w) || anyNA(w)) { w <- w_grp_f[f, ]; fb <- fb + 1 }
      te <- which(rows$fold[k] == f)
      for (j in seq_along(lambdas)) sc[te, j] <- mix_score(L[k[te], , drop = FALSE], lambdas[j] * w + (1 - lambdas[j]) * w_grp_f[f, ])
    }
    list(sc = sc, fb = fb)
  }
  out <- parallel::mclapply(1:n, one, mc.cores = cores)
  score <- matrix(NA, nrow(rows), length(lambdas))
  for (i in 1:n) score[own_rows[[i]], ] <- out[[i]]$sc
  fallbacks <- sum(sapply(out, `[[`, "fb"))
  fold_tot <- rowsum(score, rows$fold)
  best <- sapply(1:10, function(f) which.max(colSums(fold_tot[-f, ])))
  list(shared = shared, shrink = score[cbind(seq_len(nrow(rows)), best[rows$fold])], lambda = lambdas[best],
       fallbacks = fallbacks, w_shared = setNames(colMeans(w_grp_f), colnames(L)))
}

# ------------------------------------------------------------------------------------------------------ the inputs
cat("Paper 3, habit in the stack,", dn, format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
s <- readRDS(sprintf("output/prereg/stacking_%s.rds", dn))
rows <- s$rows
n <- max(rows$subj)
d <- load_kept(dn)
stopifnot(nrow(d$choice) == n, nrow(rows) == n * 99)
net <- read.csv(sprintf("output/rnn/real/%s_heldout.csv", dn))
net <- net[match(paste(rows$subj, rows$trial), paste(net$subj, net$trial)), ]
stopifnot(!anyNA(net$students), all(net$fold == rows$fold))
pooled <- readRDS(sprintf("output/pooled/score_%s.rds", dn))$pooled
nova_unpooled <- if (dn == "horstmann") readRDS("output/hybrid/score_horstmann.rds")$lpd_h[, "hybrid"] else
  readRDS(sprintf("output/hybrid/nova_%s.rds", dn))$nova
stopifnot(nrow(pooled) == nrow(rows), length(nova_unpooled) == nrow(rows))

# NOVA + habit's held-out log-probability of each choice, from the fold fit that never saw it
habit <- rep(NA, nrow(rows))
habit_per <- rep(0, n)
for (f in 1:10) {
  r <- readRDS(sprintf("output/pooled/cv/%s/nova_habit_fold%02d.rds", dn, f))
  o <- order(r$fit$subj)
  stopifnot(identical(as.integer(r$fit$subj[o]), as.integer(d$kept)), !is.null(colnames(r$heldout_lp)))
  lpm <- r$heldout_lp[o, , drop = FALSE]
  k <- which(rows$fold == f)
  habit[k] <- lpm[cbind(rows$subj[k], match(as.character(rows$trial[k]), colnames(lpm)))]
  habit_per <- habit_per + r$fit$heldout_ll[o]
}
stopifnot(!anyNA(habit))
cat(sprintf("check: NOVA + habit's held-out choices against the fits' own totals: largest difference %.2g\n",
            max(abs(rowsum(habit, rows$subj)[, 1] - habit_per))))

# ---------------------------------------------------------------------------------------------------------- mixes
t0 <- Sys.time()
L9 <- cbind(s$lpd, nova = nova_unpooled)
L10 <- cbind(L9, students = net$students)
mixes <- list(
  mix9            = shrink_mix(L9, rows),
  mix9_nova       = shrink_mix(cbind(L9, nova_pooled = pooled[, "nova"]), rows),
  mix9_habit      = shrink_mix(cbind(L9, nova_habit = habit), rows),
  mix10           = shrink_mix(L10, rows),
  mix10_nova      = shrink_mix(cbind(L10, nova_pooled = pooled[, "nova"]), rows),
  mix10_habit     = shrink_mix(cbind(L10, nova_habit = habit), rows))
cat(sprintf("mixes made (%.1f min)\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
per <- sapply(mixes, function(m) rowsum(m$shrink, rows$subj)[, 1])
per_shared <- sapply(mixes, function(m) rowsum(m$shared, rows$subj)[, 1])
if (file.exists("output/rnn/real_results.rds")) {
  r64 <- readRDS("output/rnn/real_results.rds")$res[[dn]]$per
  cat(sprintf("check: the mixes of nine and ten against script 64's: largest difference in a participant's total %.2g, %.2g\n",
              max(abs(per[, "mix9"] - r64[, "mix9"])), max(abs(per[, "mix10"] - r64[, "mix10"]))))
} else cat("check against script 64: output/rnn/real_results.rds not found (run script 64 first)\n")

line <- function(label, a, b, P = per) {
  r <- z_test(P[, a] - P[, b])
  cat(sprintf("  %-34s %+8.1f  SE %6.1f  z %6.2f  better for %3d of %3d\n", label, r[["sum"]], r[["se"]], r[["z"]],
              r[["better"]], r[["n"]]))
  r[["z"]]
}
cat("\nProbability given to the choice made (geometric mean, averaged over participants):\n")
cat(" ", paste(sprintf("%s %.4f", colnames(per), colMeans(exp(per / 99))), collapse = ", "), "\n")

cat("\nThe mix of nine, with NOVA (group prior) or NOVA + habit (group prior) added (shrinkage mixes):\n")
z <- line("nine + habit - nine + NOVA", "mix9_habit", "mix9_nova")
if (dn == "horstmann") {
  cat(sprintf("T1b  adding NOVA + habit beats adding NOVA, z > 1.645: %s (z %.2f)\n", if (z > 1.645) "MET" else "NOT MET", z))
} else cat("  (the build sample: described, not a test)\n")
line("nine + NOVA - nine", "mix9_nova", "mix9")
line("nine + habit - nine", "mix9_habit", "mix9")

cat("\nDescribed: the mix of ten (the nine and the students), with each added:\n")
line("ten + habit - ten + NOVA", "mix10_habit", "mix10_nova")
line("ten + NOVA - ten", "mix10_nova", "mix10")
line("ten + habit - ten", "mix10_habit", "mix10")
cat("  the students' shared weight: in the mix of ten", sprintf("%.3f", mixes$mix10$w_shared[["students"]]),
    "| with NOVA added", sprintf("%.3f", mixes$mix10_nova$w_shared[["students"]]),
    "| with NOVA + habit added", sprintf("%.3f", mixes$mix10_habit$w_shared[["students"]]), "\n")
for (mn in c("mix10_nova", "mix10_habit"))
  cat(sprintf("  shared weights, %s: %s\n", mn, paste(sprintf("%s %.3f", names(mixes[[mn]]$w_shared), mixes[[mn]]$w_shared), collapse = ", ")))

cat("\nDescribed: the shared mixes in place of the shrinkage mixes:\n")
line("nine + habit - nine + NOVA (shared)", "mix9_habit", "mix9_nova", per_shared)
line("ten + habit - ten + NOVA (shared)", "mix10_habit", "mix10_nova", per_shared)
cat("\nlambda chosen per fold:", paste(sprintf("%s %s", names(mixes), sapply(mixes, function(m) paste(m$lambda, collapse = " "))), collapse = "; "), "\n")
cat("person-folds using the shared weights:", paste(sprintf("%s %d", names(mixes), sapply(mixes, `[[`, "fallbacks")), collapse = ", "), "\n")
