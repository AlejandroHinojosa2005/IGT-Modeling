# Paper 3, exploratory (not registered): do the networks do part of the personal weights' job? Script 66k's guess
# (better members leave the personal weights less to do) failed. Looking at its lists afterwards, the personal weights
# added least when the student networks were paired with an ORL-type model, and swapping the networks in for NOVA
# lowered what they added in the few pairs printed.
# The new guess, written down before this was run: the networks are shared across people but adapt to each person
# through their running state, so they already do part of what the personal weights do. The rival: the networks are
# just another good member, and the pairs looked at were a fluke.
# The data are not new: the same 165 mixes as script 66k (output/pooled/lambda_test_<data>.rds; no new mixing), and the
# guess came from a few of them. So this checks whether the pattern holds across all matched mixes in both samples; it
# is not a fresh test.
# Part 1, matched swaps (the check). Four members of about equal quality on their own: the students, NOVA, the ORL
# variant + alpha, ORL + alpha. For each pair (a, b): every mix with b and without a, against the same mix with a in
# b's place (36 matched mixes: 8 pairs and 28 triples). d_i = participant i's mean change in G (what the personal
# weights add: shrinkage mix minus shared mix, summed held-out log-probability) over the 36; the sum of d,
# SE = sd(d) x sqrt(N), z = sum / SE, and how many participants have d_i > 0. Also the mean change in lambda.
#   The guess predicts that the networks in place of each of the other three lower G (z < -1.645) in both samples,
#   and that the swaps among the three model-based members change G much less. The rival predicts that the network
#   swaps look like the others.
# Part 2, every member's effect on G: G ~ which members are in the mix + size over the 165 mixes, effects shown against
# the average member, 95% intervals from resampling participants (1,000 bootstrap samples, seed 6671).
# Part 3, described: how the four relate one by one, from each participant's held-out log-probability per choice under
# each alone: the share of participants the first predicts better, the median difference, and its spread across
# participants (median absolute deviation); and the share of participants for whom each of the ten is the best alone.
# Usage (from the project folder):
#   Rscript scripts/66l_network_swap.R <horstmann|replication438> > output/pooled/network_swap_<data>.txt
source("scripts/43_prereg_data.R")
dn <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(dn %in% c("horstmann", "replication438"))

z_test <- function(d) {                                    # script 64's
  d <- d[!is.na(d)]
  se <- sd(d) * sqrt(length(d))
  c(sum = sum(d), se = se, z = sum(d) / se, n = length(d), better = sum(d > 0))
}

# Every member's held-out log-probability of each choice (trials 2-100), as in script 66k
s <- readRDS(sprintf("output/prereg/stacking_%s.rds", dn))
rows <- s$rows
n <- max(rows$subj)
net <- read.csv(sprintf("output/rnn/real/%s_heldout.csv", dn))
net <- net[match(paste(rows$subj, rows$trial), paste(net$subj, net$trial)), ]
stopifnot(!anyNA(net$students), all(net$fold == rows$fold))
nova <- if (dn == "horstmann") readRDS("output/hybrid/score_horstmann.rds")$lpd_h[, "hybrid"] else
  readRDS(sprintf("output/hybrid/nova_%s.rds", dn))$nova
L <- cbind(s$lpd, nova = nova, students = net$students)
ten <- colnames(L)
A <- rowsum(L, rows$subj) / 99                           # participant x member: log-probability per choice

res <- readRDS(sprintf("output/pooled/lambda_test_%s.rds", dn))
stopifnot(length(res) == 165, all(sapply(res, function(r) length(r$g)) == n))
keys <- names(res)
gmat <- sapply(res, `[[`, "g")                           # participant x mix
lam <- sapply(res, function(r) mean(r$lambda))
cat("Paper 3, exploratory: do the networks do part of the personal weights' job?", dn, format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")

# ------------------------------------------------------------------------------------------ Part 1: matched swaps
key_of <- function(S) paste(ten[ten %in% S], collapse = " + ")
swap <- function(a, b) {
  base <- keys[sapply(res, function(r) b %in% r$members && !(a %in% r$members))]
  partner <- sapply(base, function(k) key_of(replace(res[[k]]$members, res[[k]]$members == b, a)))
  stopifnot(all(partner %in% keys))
  d <- rowMeans(gmat[, partner, drop = FALSE] - gmat[, base, drop = FALSE])
  r <- z_test(d)
  cat(sprintf("  %-14s in place of %-14s mixes %2d  change in G %+7.1f  SE %5.1f  z %6.2f  rises for %3d of %3d  lambda %+.3f\n",
              a, b, length(base), r[["sum"]], r[["se"]], r[["z"]], r[["better"]], r[["n"]], mean(lam[partner] - lam[base])))
  invisible(r[["z"]])
}
four <- c("students", "nova", "variant_alpha", "orl_alpha")
cat("\nPart 1. Matched swaps. Change in G summed over participants (log-probability); negative = the personal weights\n",
    "add less with the first member in the mix.\n", sep = "")
cat("The networks in place of each model-based member:\n")
zs <- sapply(four[-1], function(b) swap("students", b))
cat("The model-based members in place of one another (the comparison):\n")
for (p in combn(four[-1], 2, simplify = FALSE)) { swap(p[1], p[2]); swap(p[2], p[1]) }
cat(sprintf("Guess: the networks lower G against all three, z < -1.645: %s (z %s)\n",
            if (all(zs < -1.645)) "yes" else "no", paste(sprintf("%.2f", zs), collapse = ", ")))

# -------------------------------------------------------------------------------------- Part 2: member effects
M <- t(sapply(res, function(r) as.numeric(ten %in% r$members)))
colnames(M) <- ten
X <- cbind(1, size3 = as.numeric(rowSums(M) == 3), M[, -1])  # ORL as the reference member, then centered below
QR <- qr(X)
effects <- function(G) {
  b <- qr.coef(QR, G)
  e <- c(0, b[-(1:2)])
  setNames(e - mean(e), ten)
}
est <- effects(colMeans(gmat))
set.seed(6671)
boot <- t(sapply(1:1000, function(b) effects(colMeans(gmat[sample.int(n, n, replace = TRUE), , drop = FALSE]))))
ci <- apply(boot, 2, quantile, c(.025, .975))
cat("\nPart 2. Each member's effect on G (per participant, against the average member; G ~ members + size, 165 mixes):\n")
o <- order(est)
cat(paste(sprintf("  %-14s %+.3f  [%+.3f, %+.3f]", ten[o], est[o], ci[1, o], ci[2, o]), collapse = "\n"), "\n")
fitted <- X %*% qr.coef(QR, colMeans(gmat))
cat(sprintf("  R squared of the member effects: %.2f\n", 1 - sum((colMeans(gmat) - fitted)^2) / sum((colMeans(gmat) - mean(colMeans(gmat)))^2)))

# -------------------------------------------------------------------------------------- Part 3: the four, one by one
cat("\nPart 3. Each member alone, per participant (log-probability per choice):\n")
for (p in combn(four, 2, simplify = FALSE)) {
  x <- A[, p[1]] - A[, p[2]]
  cat(sprintf("  %-14s vs %-14s better for %5.1f%%  median difference %+.4f  spread (MAD) %.4f\n",
              p[1], p[2], 100 * mean(x > 0), median(x), mad(x)))
}
best <- ten[apply(A, 1, which.max)]
tb <- sort(table(best), decreasing = TRUE)
cat("  best of the ten alone, share of participants:", paste(sprintf("%s %.1f%%", names(tb), 100 * as.numeric(tb) / n), collapse = ", "), "\n")
