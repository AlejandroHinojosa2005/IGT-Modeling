# Paper 3, exploratory (not registered): why did the personal share fall as Seldon was trimmed? In script 66j the
# share of each person's own weights chosen by cross-validation (lambda) fell from .7 (ten members) to .6 (four) and
# .3-.5 (NOVA and the students).
# The guess, written down before this was run: the better each member already predicts each person, the less the
# personal weights have to do. The rival: personal weights help only as far as people differ in which member suits
# them, and the two strongest members happen to differ little in whom they suit; how good the members are adds nothing
# once that is known.
# Design: every mix of two and of three of the ten members of the mix of ten (45 + 120 mixes), each scored as a
# shrinkage mix (script 64's shrink_mix, unchanged). For each mix:
#   G = what the personal weights add: each participant's summed held-out log-probability under the shrinkage mix minus
#       under the shared mix, averaged over participants; and lambda, the personal share chosen (mean over the folds);
#   Q = how good the members are: each member's held-out log-probability per choice, averaged over participants, then
#       over the mix's members;
#   H = who suits whom: each participant's held-out log-probability per choice under each member, with the participant's
#       mean and the member's mean taken out; H is the root mean square of what is left (0 = every participant ranks the
#       members the same way, by the same margins).
# The guess predicts a negative coefficient for Q in G ~ Q + H + size (G falls as the members get better, with who
# suits whom and the number of members held fixed); the rival predicts none. Mixes share members, so the uncertainty
# of the coefficients comes from resampling participants (1,000 bootstrap samples, seed 6670; lambda kept as chosen).
# Each mix is saved as it finishes (output/pooled/lambda_test_<data>.rds), so a stopped run picks up where it left off.
# Usage (from the project folder):
#   Rscript scripts/66k_lambda_test.R <horstmann|replication438> > output/pooled/lambda_test_<data>.txt
library(loo)
source("scripts/43_prereg_data.R")
dn <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(dn %in% c("horstmann", "replication438"))
cores <- max(1, parallel::detectCores() - 1)             # for the mixes' personal weights (parallel::mclapply)

# ---------------------------------------------------------------------------------- script 64's helpers, unchanged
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
# Every member's held-out log-probability of each choice (trials 2-100), as in scripts 66g and 66j
s <- readRDS(sprintf("output/prereg/stacking_%s.rds", dn))
rows <- s$rows
n <- max(rows$subj)
stopifnot(nrow(rows) == n * 99)
net <- read.csv(sprintf("output/rnn/real/%s_heldout.csv", dn))
net <- net[match(paste(rows$subj, rows$trial), paste(net$subj, net$trial)), ]
stopifnot(!anyNA(net$students), all(net$fold == rows$fold))
nova <- if (dn == "horstmann") readRDS("output/hybrid/score_horstmann.rds")$lpd_h[, "hybrid"] else
  readRDS(sprintf("output/hybrid/nova_%s.rds", dn))$nova
stopifnot(length(nova) == nrow(rows))
L <- cbind(s$lpd, nova = nova, students = net$students)
ten <- colnames(L)
stopifnot(length(ten) == 10)
A <- rowsum(L, rows$subj) / 99                           # participant x member: log-probability per choice
cat("Paper 3, exploratory: why the personal share fell as Seldon was trimmed,", dn, format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")

# ---------------------------------------------------------------------------------------------------------- mixes
subsets <- c(combn(ten, 2, simplify = FALSE), combn(ten, 3, simplify = FALSE))
keys <- sapply(subsets, paste, collapse = " + ")
out_file <- sprintf("output/pooled/lambda_test_%s.rds", dn)
res <- if (file.exists(out_file)) readRDS(out_file) else list()
t0 <- Sys.time()
todo <- which(!keys %in% names(res))
cat(sprintf("mixes: %d (%d already saved)\n", length(keys), length(keys) - length(todo)))
for (j in todo) {
  m <- shrink_mix(L[, subsets[[j]]], rows)
  res[[keys[j]]] <- list(members = subsets[[j]], g = rowsum(m$shrink - m$shared, rows$subj)[, 1], lambda = m$lambda,
                         w_shared = m$w_shared, fallbacks = m$fallbacks)
  saveRDS(res, out_file)
}
cat(sprintf("mixes made (%.1f min)\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
res <- res[keys]

# ------------------------------------------------------------------------------------------------------- measures
QH <- function(S, who = seq_len(n)) {
  a <- A[who, S, drop = FALSE]
  r <- sweep(sweep(a, 1, rowMeans(a)), 2, colMeans(a)) + mean(a)
  c(Q = mean(a), H = sqrt(mean(r^2)))
}
gmat <- sapply(res, `[[`, "g")                           # participant x mix
qh <- t(sapply(res, function(r) QH(r$members)))
tab <- data.frame(mix = keys, size = sapply(res, function(r) length(r$members)), Q = qh[, "Q"], H = qh[, "H"],
                  G = colMeans(gmat), G_z = colSums(gmat) / (apply(gmat, 2, sd) * sqrt(n)),
                  lambda = sapply(res, function(r) mean(r$lambda)), row.names = NULL)

cat("\nEach member alone: held-out log-probability per choice, averaged over participants\n")
cat(paste(sprintf("  %-14s %.4f", ten, colMeans(A)), collapse = "\n"), "\n")

cat("\nSpearman correlations across mixes, within each size:\n")
for (k in 2:3) {
  t <- tab[tab$size == k, ]
  cat(sprintf("  %d members (%3d mixes): G with Q %+.2f, G with H %+.2f, lambda with Q %+.2f, lambda with H %+.2f, Q with H %+.2f\n",
              k, nrow(t), cor(t$G, t$Q, method = "spearman"), cor(t$G, t$H, method = "spearman"),
              cor(t$lambda, t$Q, method = "spearman"), cor(t$lambda, t$H, method = "spearman"),
              cor(t$Q, t$H, method = "spearman")))
}

fitG <- lm(G ~ Q + H + factor(size), data = tab)
fitL <- lm(lambda ~ Q + H + factor(size), data = tab)
set.seed(6670)
B <- 1000
boot <- t(sapply(1:B, function(b) {
  who <- sample.int(n, n, replace = TRUE)
  q <- t(sapply(res, function(r) QH(r$members, who)))
  coef(lm(colMeans(gmat[who, , drop = FALSE]) ~ q[, "Q"] + q[, "H"] + factor(tab$size)))[2:3]
}))
ci <- apply(boot, 2, quantile, c(.025, .975))
std <- function(b, x) b * sd(x) / sd(tab$G)
cat("\nG ~ Q + H + size (all 165 mixes). G is in log-probability per participant; Q and H per choice.\n")
cat(sprintf("  Q: %+.2f  bootstrap 95%% interval [%+.2f, %+.2f]  standardized %+.2f  share of bootstrap samples below 0: %.3f\n",
            coef(fitG)[["Q"]], ci[1, 1], ci[2, 1], std(coef(fitG)[["Q"]], tab$Q), mean(boot[, 1] < 0)))
cat(sprintf("  H: %+.2f  bootstrap 95%% interval [%+.2f, %+.2f]  standardized %+.2f  share of bootstrap samples above 0: %.3f\n",
            coef(fitG)[["H"]], ci[1, 2], ci[2, 2], std(coef(fitG)[["H"]], tab$H), mean(boot[, 2] > 0)))
cat(sprintf("  R squared: G ~ size %.2f | + H %.2f | + Q and H %.2f\n",
            summary(lm(G ~ factor(size), tab))$r.squared, summary(lm(G ~ H + factor(size), tab))$r.squared,
            summary(fitG)$r.squared))
cat(sprintf("lambda ~ Q + H + size (point estimates only; lambda is not resampled): Q %+.2f, H %+.2f, R squared %.2f\n",
            coef(fitL)[["Q"]], coef(fitL)[["H"]], summary(fitL)$r.squared))
cat("The guess predicts Q < 0 for G (better members, less for the personal weights to do, with H held fixed); the\n",
    "rival predicts Q near 0 and H > 0.\n", sep = "")

o <- order(-tab$G)
show <- function(idx, title) {
  cat(sprintf("\n%s\n", title))
  print(data.frame(tab[idx, c("mix", "Q", "H", "G", "G_z", "lambda")], row.names = NULL), digits = 3, right = FALSE)
}
show(head(o, 10), "The ten mixes where the personal weights add most:")
show(tail(o, 10), "The ten where they add least:")
show(which(tab$mix %in% c("nova + students", "vse_split + nova + students", "variant_alpha + vse_split", "vse_split + students",
                          "variant_alpha + nova", "vse_split + nova")), "Some mixes for reference:")
fb <- sum(sapply(res, `[[`, "fallbacks"))
cat(sprintf("\nperson-folds using the shared weights (all mixes): %d\n", fb))
