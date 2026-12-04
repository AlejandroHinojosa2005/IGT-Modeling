# Paper 3, outside data: the registered tests T2, S1 and S2 and the described results (predictions/paper3_outside.md;
# registered https://doi.org/10.17605/OSF.IO/KVMXS), on Ahn et al. (2014).
# Inputs, every one a held-out prediction (trials 2-100, each from the fold fit that never saw it):
#   the eight models fit to each participant: script 46 (output/prereg/stacking_ahn2014.rds)
#   NOVA fit to each participant: script 50b's fits, run again here as script 50d does
#   NOVA with a group prior: script 54 (output/pooled/cv/ahn2014/nova_foldXX.rds); NOVA + habit and NOVA refit the same
#     way: script 66b (nova_habit_foldXX.rds, nova_refit_foldXX.rds), each run again here as script 54b does
#   (every refit is checked against the totals saved with the fit)
#   the networks: rnn/run_outside.py (output/rnn/outside/ahn2014_heldout.csv: students, teacher, forward)
# Tests, as registered: d_i = participant i's summed held-out log-probability under the first predictor minus the
# second; the sum of d, SE = sd(d) x sqrt(N), z = sum / SE, and how many participants have d_i > 0. One-sided, each
# judged on its own: met if z > 1.645.
#   T2  NOVA + habit (group prior) vs NOVA with a group prior (script 54)
#   S1  the shrinkage mix of ten (the eight models, NOVA and the students) vs the shrinkage mix of nine (the eight and NOVA)
#   S2  the shrinkage mix of NOVA and the students vs the shrinkage mix of nine
# Mixes: script 64's mix_score and shrink_mix, unchanged (as copied into scripts 66g-66l): stacking of held-out
# predictions, weights never fit on the fold being scored, the shrinkage lambda chosen for each fold on the other nine.
# NOVA in the mixes is NOVA fit to each participant. A person and fold whose stacking weights cannot be fit use the
# shared weights; the number is printed.
# Described, not tested (as registered): each test within each group; each group's mean probability of the choice made
# under each predictor; the teacher, the pretrained network alone and the students against NOVA (group prior); the
# mixes' shared weights and lambda; the mix of ten with NOVA + habit added against it with NOVA (group prior) added;
# the mix of four (NOVA, the students, VSE-split, the ORL variant + alpha); NOVA + habit against NOVA refit the same way,
# and betaH's group mean in each fold. The network rounds themselves: python3 rnn/outside_summary.py ahn2014.
# Saves output/outside/ahn2014_results.rds (per-participant totals of every predictor and mix).
# Usage (from the project folder; script 46 first: Rscript scripts/46_prereg_stacking.R ahn2014):
#   mkdir -p output/outside && Rscript scripts/67b_outside_score.R > output/outside/ahn2014_results.txt
library(loo)
source("scripts/43_prereg_data.R")
source("scripts/66_nova_variants.R")                     # also loads scripts 50 and 43b
dn <- "ahn2014"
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
cat("Paper 3, outside data: Ahn et al. (2014)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
d <- load_kept(dn)
s <- readRDS(sprintf("output/prereg/stacking_%s.rds", dn))
rows <- s$rows
n <- max(rows$subj)
stopifnot(nrow(d$choice) == n, nrow(rows) == n * 99, identical(as.integer(d$kept), 1:n))
row_of <- function(i, trials) (i - 1) * 99 + trials - 1
cat(sprintf("participants: %d (%s)\n", n, paste(sprintf("%s %d", names(table(d$group)), as.vector(table(d$group))), collapse = ", ")))

# One model's held-out predictions in the rows of script 46, from the saved fold fits run again
heldout <- function(pattern, m, label) {
  out <- rep(NA, nrow(rows))
  check <- 0
  fits <- list()
  for (f in 1:10) {
    files <- Sys.glob(sprintf(pattern, f))
    files <- files[!grepl("_quick", files)]
    if (!length(files)) stop("no fits for ", label, ", fold ", f)
    rs <- lapply(files, readRDS)
    fit <- do.call(rbind, lapply(rs, `[[`, "fit"))
    fit <- fit[order(fit$subj), ]
    stopifnot(identical(as.integer(fit$subj), 1:n))
    fits[[f]] <- list(fit = fit, mu = rs[[1]]$mu)
    for (i in 1:n) {
      lp <- m$lp(unlist(fit[i, m$names]), d$choice[i, ], d$win[i, ], d$loss[i, ])
      k <- row_of(i, test_trials(f))
      out[k] <- lp[rows$trial[k]]
      check <- max(check, abs(sum(lp[rows$trial[k]]) - fit$heldout_ll[i]))
    }
  }
  cat(sprintf("check, %-34s refit held-out predictions against the saved totals: largest difference %.2g\n",
              paste0(label, ":"), check))
  stopifnot(check < 1e-6, !anyNA(out))
  list(lp = out, fits = fits)
}
nova_u <- heldout(sprintf("output/hybrid/cv/%s/hybrid_fold%%02d_part*.rds", dn), hybrid_models$hybrid, "NOVA, each participant")
nova_p <- heldout(sprintf("output/pooled/cv/%s/nova_fold%%02d.rds", dn), hybrid_models$hybrid, "NOVA, group prior")
habit <- heldout(sprintf("output/pooled/cv/%s/nova_habit_fold%%02d.rds", dn), nova_variants$nova_habit, "NOVA + habit, group prior")
refit <- heldout(sprintf("output/pooled/cv/%s/nova_refit_fold%%02d.rds", dn), nova_variants$nova_refit, "NOVA refit as the variants")
net <- read.csv(sprintf("output/rnn/outside/%s_heldout.csv", dn))
net <- net[match(paste(rows$subj, rows$trial), paste(net$subj, net$trial)), ]
stopifnot(!anyNA(net$students), !anyNA(net$teacher), !anyNA(net$forward), all(net$fold == rows$fold))

# ---------------------------------------------------------------------------------------------------------- mixes
t0 <- Sys.time()
L9 <- cbind(s$lpd, nova = nova_u$lp)
L10 <- cbind(L9, students = net$students)
mixes <- list(
  mix9        = shrink_mix(L9, rows),
  mix10       = shrink_mix(L10, rows),
  mix2        = shrink_mix(cbind(nova = nova_u$lp, students = net$students), rows),
  mix4        = shrink_mix(cbind(nova = nova_u$lp, students = net$students, vse_split = s$lpd[, "vse_split"],
                                 variant_alpha = s$lpd[, "variant_alpha"]), rows),
  mix10_nova  = shrink_mix(cbind(L10, nova_pooled = nova_p$lp), rows),
  mix10_habit = shrink_mix(cbind(L10, nova_habit = habit$lp), rows))
cat(sprintf("mixes made (%.1f min)\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))

tot <- function(v) rowsum(v, rows$subj)[, 1]
per <- cbind(sapply(mixes, function(m) tot(m$shrink)),
             nova = tot(nova_u$lp), nova_pooled = tot(nova_p$lp), nova_habit = tot(habit$lp), nova_refit = tot(refit$lp),
             students = tot(net$students), teacher = tot(net$teacher), forward = tot(net$forward),
             sapply(colnames(s$lpd), function(m) tot(s$lpd[, m])))
line <- function(label, a, b, who = rep(TRUE, n)) {
  r <- z_test(per[who, a] - per[who, b])
  cat(sprintf("  %-46s %+8.1f  SE %6.1f  z %6.2f  better for %3d of %3d\n", label, r[["sum"]], r[["se"]], r[["z"]],
              r[["better"]], r[["n"]]))
  r[["z"]]
}

# ------------------------------------------------------------------------------------------- the registered tests
cat("\nThe registered tests (predictions/paper3_outside.md):\n")
z <- c(T2 = line("T2  NOVA + habit - NOVA (group priors)", "nova_habit", "nova_pooled"),
       S1 = line("S1  mix of ten - mix of nine", "mix10", "mix9"),
       S2 = line("S2  NOVA and the students - mix of nine", "mix2", "mix9"))
for (k in names(z)) cat(sprintf("%s: %s (z %.2f)\n", k, if (z[[k]] > 1.645) "MET" else "NOT MET", z[[k]]))

# ---------------------------------------------------------------------------------------------------- described
cat("\nDescribed, not tested. The tests within each group:\n")
for (g in c("control", "amphetamine", "heroin")) {
  who <- d$group == g
  cat(sprintf(" %s (%d):\n", g, sum(who)))
  line("T2  NOVA + habit - NOVA (group priors)", "nova_habit", "nova_pooled", who)
  line("S1  mix of ten - mix of nine", "mix10", "mix9", who)
  line("S2  NOVA and the students - mix of nine", "mix2", "mix9", who)
}
cat("\nProbability given to the choice made (geometric mean, averaged over participants), all and by group:\n")
show <- c("mix9", "mix10", "mix2", "mix4", "nova", "nova_pooled", "nova_habit", "students", "teacher", "forward")
gm <- sapply(c(list(all = rep(TRUE, n)), lapply(c(control = "control", amphetamine = "amphetamine", heroin = "heroin"),
                                                  function(g) d$group == g)),
             function(who) colMeans(exp(per[who, show, drop = FALSE] / 99)))
print(round(gm, 4))

cat("\nThe networks against NOVA with a group prior:\n")
line("students - NOVA (group prior)", "students", "nova_pooled")
line("teacher - NOVA (group prior)", "teacher", "nova_pooled")
line("pretrained network alone - NOVA (group prior)", "forward", "nova_pooled")
line("teacher - pretrained network alone", "teacher", "forward")

cat("\nThe mixes:\n")
line("mix of four - mix of ten", "mix4", "mix10")
line("mix of four - mix of nine", "mix4", "mix9")
line("ten + NOVA + habit - ten + NOVA (group priors)", "mix10_habit", "mix10_nova")
for (mn in names(mixes))
  cat(sprintf("  %-12s lambda by fold %s | shared weights %s\n", mn, paste(mixes[[mn]]$lambda, collapse = " "),
              paste(sprintf("%s %.3f", names(mixes[[mn]]$w_shared), mixes[[mn]]$w_shared), collapse = ", ")))
cat("  person-folds using the shared weights:", paste(sprintf("%s %d", names(mixes), sapply(mixes, `[[`, "fallbacks")),
                                                        collapse = ", "), "\n")

cat("\nNOVA + habit against NOVA refit the same way, and betaH's group mean by fold:\n")
line("NOVA + habit - NOVA refit", "nova_habit", "nova_refit")
line("NOVA refit - NOVA (script 54)", "nova_refit", "nova_pooled")
m <- nova_variants$nova_habit
k <- which(m$names == "betaH")
cat("  betaH:", paste(sprintf("%.2f", sapply(habit$fits, function(f) m$lower[k] + (m$upper[k] - m$lower[k]) * plogis(f$mu[["betaH"]]))),
                      collapse = " "), "\n")

dir.create("output/outside", showWarnings = FALSE)
saveRDS(list(per = per, group = d$group, z = z, lambda = lapply(mixes, `[[`, "lambda"),
             w_shared = lapply(mixes, `[[`, "w_shared")), sprintf("output/outside/%s_results.rds", dn))
