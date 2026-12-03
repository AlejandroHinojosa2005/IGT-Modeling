# Paper 3, exploratory (not registered): a leaner Seldon. In the mix of ten (paper 2's eight models, NOVA and the
# student networks), six members share about a tenth of the weight (output/pooled/habit_stack_*.txt), and in paper 2 a
# mix of five with NOVA beat the mix of all eight. Does trimming the mix of ten help the same way, and how few members
# can it keep before it loses to the mix of ten, or to the old Seldon (the mix of nine: the eight and NOVA)?
# The ladder is fixed in the build sample (replication438) only: starting from the ten, the shared stacking weights are
# fit to all of its held-out choices, the member with the smallest weight is dropped, the weights are refit, and so on
# down to one member. Each step is then scored as a shrinkage mix (script 64's shrink_mix, unchanged: weights never fit
# on the fold being scored, the personal share chosen on the other nine folds). In the build sample the ladder saw the
# same choices, so it is described only; in Horstmann it is a check, since Horstmann's choices played no part in it.
# Also scored: paper 2's five (NOVA, the ORL variant + alpha, VSE-split, EEF, WSLS; chosen in advance, paper 2's P3)
# with the students; and the ladder's four with NOVA + habit (group prior, script 66b) in place of NOVA.
# Each comparison as in script 66g: d_i = participant i's summed log-probability under one mix minus the other; the sum
# of d, SE = sd(d) x sqrt(N), z = sum / SE, and how many participants have d_i > 0.
# Usage (from the project folder):
#   Rscript scripts/66j_lean_stack.R <horstmann|replication438> > output/pooled/lean_stack_<data>.txt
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
# Every member's held-out log-probability of each choice (trials 2-100), as in script 66g
inputs <- function(dn) {
  s <- readRDS(sprintf("output/prereg/stacking_%s.rds", dn))
  rows <- s$rows
  n <- max(rows$subj)
  d <- load_kept(dn)
  stopifnot(nrow(d$choice) == n, nrow(rows) == n * 99)
  net <- read.csv(sprintf("output/rnn/real/%s_heldout.csv", dn))
  net <- net[match(paste(rows$subj, rows$trial), paste(net$subj, net$trial)), ]
  stopifnot(!anyNA(net$students), all(net$fold == rows$fold))
  nova <- if (dn == "horstmann") readRDS("output/hybrid/score_horstmann.rds")$lpd_h[, "hybrid"] else
    readRDS(sprintf("output/hybrid/nova_%s.rds", dn))$nova
  stopifnot(length(nova) == nrow(rows))
  habit <- rep(NA, nrow(rows))
  for (f in 1:10) {
    r <- readRDS(sprintf("output/pooled/cv/%s/nova_habit_fold%02d.rds", dn, f))
    o <- order(r$fit$subj)
    stopifnot(identical(as.integer(r$fit$subj[o]), as.integer(d$kept)), !is.null(colnames(r$heldout_lp)))
    lpm <- r$heldout_lp[o, , drop = FALSE]
    k <- which(rows$fold == f)
    habit[k] <- lpm[cbind(rows$subj[k], match(as.character(rows$trial[k]), colnames(lpm)))]
  }
  stopifnot(!anyNA(habit))
  list(rows = rows, eight = colnames(s$lpd), L = cbind(s$lpd, nova = nova, students = net$students, nova_habit = habit))
}
cat("Paper 3, exploratory: a leaner Seldon,", dn, format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
X <- inputs(dn)
build <- if (dn == "replication438") X else inputs("replication438")
rows <- X$rows

# ------------------------------------------------------------------------------- the ladder, from the build sample
ten <- c(build$eight, "nova", "students")
sets <- list(); wts <- list()
keep <- ten
sets[[length(keep)]] <- keep
while (length(keep) > 1) {
  w <- setNames(as.numeric(stacking_weights(build$L[, keep])), keep)
  wts[[length(keep)]] <- w
  keep <- setdiff(keep, names(which.min(w)))
  sets[[length(keep)]] <- keep
}
cat("\nThe ladder (fixed in the build sample, replication438): shared weights fit to all of its held-out choices; at each\n",
    "step the member with the smallest weight is dropped and the weights refit.\n", sep = "")
for (k in length(ten):2) cat(sprintf("  %2d members: %s\n", k, paste(sprintf("%s %.3f", names(wts[[k]]), wts[[k]]), collapse = ", ")))
cat(sprintf("   1 member:  %s\n", sets[[1]]))

# ---------------------------------------------------------------------------------------------------------- mixes
single <- function(x) list(shared = x, shrink = x, lambda = rep(NA, 10), fallbacks = 0, w_shared = 1)
lad <- function(k) sprintf("ladder%02d", k)
t0 <- Sys.time()
mixes <- list()
for (k in length(ten):1) mixes[[lad(k)]] <- if (k == 1) single(X$L[, sets[[1]]]) else shrink_mix(X$L[, sets[[k]]], rows)
mixes$mix9 <- shrink_mix(X$L[, c(X$eight, "nova")], rows)
five <- c("nova", "variant_alpha", "vse_split", "eef", "wsls", "students")
stopifnot(all(five %in% colnames(X$L)))
mixes$paper2_five_students <- shrink_mix(X$L[, five], rows)
four_habit <- if ("nova" %in% sets[[4]]) replace(sets[[4]], sets[[4]] == "nova", "nova_habit") else NULL
if (!is.null(four_habit)) mixes$four_habit <- shrink_mix(X$L[, four_habit], rows)
cat(sprintf("\nmixes made (%.1f min)\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
per <- sapply(mixes, function(m) rowsum(m$shrink, rows$subj)[, 1])
per_shared <- sapply(mixes, function(m) rowsum(m$shared, rows$subj)[, 1])
if (file.exists("output/rnn/real_results.rds")) {
  r64 <- readRDS("output/rnn/real_results.rds")$res[[dn]]$per
  cat(sprintf("check: the mixes of nine and ten against script 64's: largest difference in a participant's total %.2g, %.2g\n",
              max(abs(per[, "mix9"] - r64[, "mix9"])), max(abs(per[, lad(10)] - r64[, "mix10"]))))
} else cat("check against script 64: output/rnn/real_results.rds not found\n")

# --------------------------------------------------------------------------------------------------------- results
line <- function(label, a, b, P = per) {
  r <- z_test(P[, a] - P[, b])
  cat(sprintf("  %-36s %+8.1f  SE %6.1f  z %6.2f  better for %3d of %3d\n", label, r[["sum"]], r[["se"]], r[["z"]],
              r[["better"]], r[["n"]]))
}
cat("\nProbability given to the choice made (geometric mean, averaged over participants):\n")
gm <- colMeans(exp(per / 99))
cat(paste(sprintf("  %-22s %.4f", names(gm), gm), collapse = "\n"), "\n")

cat("\nEach step of the ladder against the mix of ten (shrinkage mixes):\n")
for (k in 9:1) line(sprintf("%d members - ten", k), lad(k), lad(10))
cat("\nEach step against the old Seldon, the mix of nine (the eight and NOVA; shrinkage mixes):\n")
for (k in 10:1) line(sprintf("%d members - nine", k), lad(k), "mix9")

cat("\nPaper 2's five with the students (chosen in advance):\n")
line("five + students - ten", "paper2_five_students", lad(10))
line("five + students - nine", "paper2_five_students", "mix9")
if (!is.null(four_habit)) {
  cat(sprintf("\nThe ladder's four with NOVA + habit (group prior) in place of NOVA (%s):\n", paste(four_habit, collapse = ", ")))
  line("four with habit - four", "four_habit", lad(4))
  line("four with habit - ten", "four_habit", lad(10))
} else cat("\nThe ladder's four do not include NOVA, so no swap for NOVA + habit\n")

cat("\nThe same, shared mixes in place of the shrinkage mixes:\n")
for (k in 9:2) line(sprintf("%d members - ten (shared)", k), lad(k), lad(10), per_shared)
line("five + students - ten (shared)", "paper2_five_students", lad(10), per_shared)
if (!is.null(four_habit)) line("four with habit - four (shared)", "four_habit", lad(4), per_shared)

cat("\nShared weights (mean over the ten folds) in the smaller mixes:\n")
for (mn in c(lad(2:6), "paper2_five_students", if (!is.null(four_habit)) "four_habit"))
  cat(sprintf("  %-22s %s\n", mn, paste(sprintf("%s %.3f", names(mixes[[mn]]$w_shared), mixes[[mn]]$w_shared), collapse = ", ")))
cat("\nlambda chosen per fold:\n")
for (mn in names(mixes)) if (!all(is.na(mixes[[mn]]$lambda))) cat(sprintf("  %-22s %s\n", mn, paste(mixes[[mn]]$lambda, collapse = " ")))
cat("person-folds using the shared weights:", paste(sprintf("%s %d", names(mixes), sapply(mixes, `[[`, "fallbacks")), collapse = ", "), "\n")
