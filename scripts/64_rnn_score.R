# Paper 3 (registration https://doi.org/10.17605/OSF.IO/H3DSB): the registered tests N1-N5, the robustness checks and
# the described results, from the networks' predictions (rnn/export_real.py) and paper 2's predictions, unchanged:
#   NOVA with a group prior, and ORL + alpha with one: script 54b's pooled held-out predictions (output/pooled)
#   the eight models fit to each participant: script 46 (output/prereg/stacking_<data>.rds); NOVA fit to each
#     participant: script 50c (Horstmann) and script 50d (replication438)
#   NOVA's forward predictions: script 57, refit after every choice under the other sample's group prior (Horstmann
#     participants: output/forward/horstmann_prior-replication438; replication participants: output/forward/replication,
#     without the two repeated records)
# Each test: d_i = participant i's summed log-probability under the first predictor minus the second; the sum of d,
# SE = sd(d) x sqrt(N), z = sum / SE, and how many participants have d_i > 0. One-sided, met if z > 1.645.
#   N1  students vs NOVA with a group prior (held-out)                                  met if met in both samples
#   N2  students vs the shrinkage mix of nine (held-out)                                both samples
#   N3  the shrinkage mix of ten (the nine and the students) vs the mix of nine         both samples
#   N4  the loss-stay index e_i, both samples pooled: z = sum(e) / (sd(e) x sqrt(n))
#   N5  the forward network vs NOVA's forward predictions, each sample scored by networks trained on the other
# The mixes are made as in script 46: stacking (loo) of held-out predictions, with weights never fit on the fold being
# scored. Shrinkage weights = lambda x the participant's own weights + (1 - lambda) x the shared weights, lambda in
# 0, 0.1, ..., 1 chosen for each fold on the other nine; a person-fold whose own weights cannot be fit uses the shared
# weights. As a check, the same code is run on the eight models alone and compared with script 46's shrinkage mix.
# Usage (from the project folder, with the project's renv, after python3 rnn/export_real.py):
#   Rscript scripts/64_rnn_score.R > output/rnn/real_results.txt        (results also in output/rnn/real_results.rds)
library(loo)
source("scripts/43_prereg_data.R")
versions <- c(R = R.version.string, loo = as.character(packageVersion("loo")), platform = R.version$platform)
cat("Paper 3: the registered tests on the real choices.", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
cat(paste(names(versions), versions, collapse = "; "), "\n")
data_sets <- c("horstmann", "replication438")
cores <- max(1, parallel::detectCores() - 1)             # for the mixes' personal weights (parallel::mclapply)
types <- c("plain1", "plain2", "plain3", "plain4", "plain8", "plain12", "plain20", "diagonal4",
           "deckwise1", "deckwise2", "deckwise3")
nets <- c(types, "plain50")

# --------------------------------------------------------------------------------------------------------- helpers
z_test <- function(d) {
  d <- d[!is.na(d)]
  se <- sd(d) * sqrt(length(d))
  c(sum = sum(d), se = se, z = sum(d) / se, n = length(d), better = sum(d > 0))
}
line <- function(label, r, sign = ">") {
  met <- if (sign == ">") r[["z"]] > 1.645 else NA
  cat(sprintf("  %-58s %+9.1f  SE %6.1f  z %6.2f  better for %3d of %3d%s\n", label, r[["sum"]], r[["se"]], r[["z"]],
              r[["better"]], r[["n"]], if (is.na(met)) "" else if (met) "  met" else "  not met"))
  invisible(met)
}
# Log of the weighted average probability, computed stably (script 46)
mix_score <- function(lp_rows, w) {
  ok <- w > 0
  a <- sweep(lp_rows[, ok, drop = FALSE], 2, log(w[ok]), "+")
  mx <- apply(a, 1, max)
  mx + log(rowSums(exp(a - mx)))
}
# The shared and shrinkage mixes of the columns of L (rows x members), as script 46 makes them
shrink_mix <- function(L, rows) {
  n <- max(rows$subj)
  w_grp_f <- t(sapply(1:10, function(f) as.numeric(stacking_weights(L[rows$fold != f, ]))))
  shared <- rep(NA, nrow(rows))
  for (f in 1:10) shared[rows$fold == f] <- mix_score(L[rows$fold == f, ], w_grp_f[f, ])
  own_rows <- split(seq_len(nrow(rows)), rows$subj)
  lambdas <- seq(0, 1, by = 0.1)
  # Each participant's own weights, fold by fold (participants run in parallel; each fit is the same as one at a time)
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
# NOVA's forward predictions for the participants of one sample (people x trials 2-100), in load_kept order
nova_forward <- function(data_name) {
  dir <- if (data_name == "horstmann") "horstmann_prior-replication438" else "replication"
  files <- Sys.glob(sprintf("output/forward/%s/nova_part*.rds", dir))
  files <- files[!grepl("_quick", files)]
  lp <- do.call(rbind, lapply(files, function(f) readRDS(f)$lp))
  lp <- lp[order(as.integer(rownames(lp))), ]
  keep <- load_kept(data_name)$kept
  stopifnot(all(as.character(keep) %in% rownames(lp)), identical(colnames(lp), as.character(2:100)))
  lp[as.character(keep), ]
}

# --------------------------------------------------------------------------------------------------------- per data set
res <- list()
for (dn in data_sets) {
  cat("\n================================================================ ", dn, "\n", sep = "")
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

  # Check: the mix code reproduces script 46's shrinkage mix of the eight models
  t0 <- Sys.time()
  m8 <- shrink_mix(s$lpd, rows)
  cat(sprintf("check: shrinkage mix of the eight against script 46: largest difference in a participant's total %.3g (%.1f min)\n",
              max(abs(rowsum(m8$shrink, rows$subj) - rowsum(s$cv_shrink, rows$subj))), as.numeric(difftime(Sys.time(), t0, units = "mins"))))

  L9 <- cbind(s$lpd, nova = nova_unpooled)
  m9 <- shrink_mix(L9, rows)
  m10 <- shrink_mix(cbind(L9, students = net$students), rows)
  cat(sprintf("mixes of nine and ten made (%.1f min so far)\n", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  cat(sprintf("lambda chosen per fold, mix of nine: %s; mix of ten: %s (person-folds using the shared weights: %d, %d)\n",
              paste(m9$lambda, collapse = " "), paste(m10$lambda, collapse = " "), m9$fallbacks, m10$fallbacks))
  cat("shared weights of the mix of ten (mean over folds):",
      paste(sprintf("%s %.3f", names(m10$w_shared), m10$w_shared), collapse = ", "), "\n")

  P <- data.frame(students = net$students, teacher = net$teacher, nova_pooled = pooled[, "nova"],
                  orl_alpha_pooled = pooled[, "orl_alpha"], nova_unpooled = nova_unpooled,
                  mix9 = m9$shrink, mix10 = m10$shrink, mix9_shared = m9$shared, mix10_shared = m10$shared,
                  net[, types])
  per <- rowsum(as.matrix(P), rows$subj)
  # Participants with a held-out fold below -100 under any predictor in the tests (robustness check 1)
  fold_tot <- rowsum(as.matrix(P[, c("students", "nova_pooled", "mix9", "mix10")]), paste(rows$subj, rows$fold))
  worst <- tapply(apply(fold_tot, 1, min), as.integer(sub(" .*", "", rownames(fold_tot))), min)
  excluded <- as.integer(names(worst)[worst < -100])

  # N4's situations: by the trial before; "stayed" = the same deck as on that trial
  prev_net <- d$win[cbind(rows$subj, rows$trial - 1)] + d$loss[cbind(rows$subj, rows$trial - 1)]
  stayed <- d$choice[cbind(rows$subj, rows$trial)] == d$choice[cbind(rows$subj, rows$trial - 1)]
  loss_stay_index <- function(diff) {
    a <- tapply(diff[prev_net < 0 & stayed], factor(rows$subj[prev_net < 0 & stayed], levels = 1:n), mean)
    b <- tapply(diff[prev_net >= 0 & stayed], factor(rows$subj[prev_net >= 0 & stayed], levels = 1:n), mean)
    a - b
  }

  # Forward
  fw <- read.csv(sprintf("output/rnn/forward/%s_forward.csv", dn))
  fw <- fw[order(fw$subj, fw$trial), ]
  stopifnot(nrow(fw) == n * 99)
  nova_fw <- nova_forward(dn)
  fw_per <- cbind(forward = rowsum(fw$forward, fw$subj)[, 1], nova = rowSums(nova_fw),
                  sapply(nets, function(k) rowsum(fw[[k]], fw$subj)[, 1]))

  res[[dn]] <- list(per = per, rows = rows, P = P, excluded = excluded, study = d$study, scheme = d$scheme,
                    e_nova = loss_stay_index(P$students - P$nova_pooled),
                    e_nova_unpooled = loss_stay_index(P$students - P$nova_unpooled),
                    e_orl_alpha = loss_stay_index(P$students - P$orl_alpha_pooled),
                    fw_per = fw_per, m9 = m9[c("lambda", "fallbacks", "w_shared")],
                    m10 = m10[c("lambda", "fallbacks", "w_shared")], check_m8 = m8$shrink - s$cv_shrink)
}

# --------------------------------------------------------------------------------------------------------- the tests
both <- function(label, f, sign = ">", who = NULL) {
  met <- sapply(data_sets, function(dn) {
    r <- res[[dn]]
    keep <- if (is.null(who)) rep(TRUE, nrow(r$per)) else !(seq_len(nrow(r$per)) %in% r$excluded)
    line(sprintf("%s, %s", label, dn), z_test(f(r)[keep]), sign)
  })
  if (sign == ">") cat(sprintf("  %s: %s in both samples\n", sub(" .*", "", label), if (all(met)) "MET" else "NOT MET"))
  invisible(all(met))
}
n4 <- function(field, who = NULL) {
  e <- unlist(lapply(data_sets, function(dn) {
    r <- res[[dn]]
    x <- r[[field]]
    if (!is.null(who)) x <- x[!(seq_along(x) %in% r$excluded)]
    x
  }))
  cat(sprintf("  (participants without choices in one of the two situations, left out: %d)\n", sum(is.na(e))))
  e
}
tests <- function(who = NULL) {
  cat("\nN1  students vs NOVA with a group prior (held-out)\n")
  both("N1 students - NOVA (group prior)", function(r) r$per[, "students"] - r$per[, "nova_pooled"], who = who)
  cat("\nN2  students vs the shrinkage mix of nine (held-out)\n")
  both("N2 students - mix of nine", function(r) r$per[, "students"] - r$per[, "mix9"], who = who)
  cat("\nN3  the mix of ten (the nine and the students) vs the mix of nine (held-out)\n")
  both("N3 mix of ten - mix of nine", function(r) r$per[, "mix10"] - r$per[, "mix9"], who = who)
  cat("\nN4  the loss-stay index, both samples pooled\n")
  met4 <- line("N4 loss-stay index (students - NOVA, group prior)", z_test(n4("e_nova", who)))
  cat(sprintf("  N4: %s\n", if (met4) "MET" else "NOT MET"))
  cat("\nN5  forward network vs NOVA's forward predictions (each sample scored by networks trained on the other)\n")
  both("N5 forward network - NOVA forward", function(r) r$fw_per[, "forward"] - r$fw_per[, "nova"], who = who)
}
cat("\n################################################################ REGISTERED TESTS\n")
tests()

cat("\n################################################################ ROBUSTNESS CHECKS (described as met or not)\n")
cat("\n1. Without participants who have a held-out fold below -100 under students, NOVA (group prior) or either mix:",
    paste(sprintf("%s %d", data_sets, sapply(res, function(r) length(r$excluded))), collapse = ", "), "left out\n")
tests(who = "robust")
cat("\n2. N1 for each student type held fixed across rounds (described, no pass mark)\n")
for (t in types) for (dn in data_sets) {
  r <- res[[dn]]$per
  x <- z_test(r[, t] - r[, "nova_pooled"])
  cat(sprintf("  %-10s %-15s %+9.1f  SE %6.1f  z %6.2f\n", t, dn, x[["sum"]], x[["se"]], x[["z"]]))
}
cat("\n3. N2 and N3 with the shared mix in place of the shrinkage mix\n")
both("N2 students - shared mix of nine", function(r) r$per[, "students"] - r$per[, "mix9_shared"])
both("N3 shared mix of ten - shared mix of nine", function(r) r$per[, "mix10_shared"] - r$per[, "mix9_shared"])
cat("\n4. N1 and N4 against NOVA fit to each participant separately, and against ORL + alpha with a group prior\n")
both("N1 students - NOVA (each person alone)", function(r) r$per[, "students"] - r$per[, "nova_unpooled"])
line("N4 loss-stay index vs NOVA (each person alone)", z_test(n4("e_nova_unpooled")))
both("N1 students - ORL + alpha (group prior)", function(r) r$per[, "students"] - r$per[, "orl_alpha_pooled"])
line("N4 loss-stay index vs ORL + alpha (group prior)", z_test(n4("e_orl_alpha")))
cat("\n5. N5 by payoff scheme (described)\n")
for (dn in data_sets) for (sc in sort(unique(res[[dn]]$scheme))) {
  r <- res[[dn]]
  x <- z_test((r$fw_per[, "forward"] - r$fw_per[, "nova"])[r$scheme == sc])
  cat(sprintf("  %-15s scheme %d  %+8.1f  SE %6.1f  z %6.2f  better for %d of %d\n", dn, sc, x[["sum"]], x[["se"]], x[["z"]],
              x[["better"]], x[["n"]]))
}
cat("\n6. By study (described): mean difference per participant\n")
for (dn in data_sets) {
  r <- res[[dn]]
  tab <- aggregate(data.frame(N1 = r$per[, "students"] - r$per[, "nova_pooled"], N2 = r$per[, "students"] - r$per[, "mix9"],
                              N5 = r$fw_per[, "forward"] - r$fw_per[, "nova"]), list(study = r$study), mean)
  tab$n <- as.vector(table(r$study)[tab$study])
  print(format(tab, digits = 3), row.names = FALSE)
}

cat("\n################################################################ DESCRIBED\n")
cat("\nProbability given to the choice made (geometric mean over each participant's 99 choices, averaged over participants)\n")
for (dn in data_sets) {
  r <- res[[dn]]
  gm <- colMeans(exp(r$per[, c("students", "teacher", "nova_pooled", "nova_unpooled", "orl_alpha_pooled", "mix9", "mix10")] / 99))
  cat(sprintf("  %-15s %s\n", dn, paste(sprintf("%s %.3f", names(gm), gm), collapse = ", ")))
  gf <- colMeans(exp(r$fw_per / 99))
  cat(sprintf("  %-15s forward: %s\n", "", paste(sprintf("%s %.3f", names(gf), gf), collapse = ", ")))
}
cat("\nThe teacher, as a rough ceiling for held-out choices (exploratory)\n")
both("teacher - students", function(r) r$per[, "teacher"] - r$per[, "students"], sign = "")
both("teacher - NOVA (group prior)", function(r) r$per[, "teacher"] - r$per[, "nova_pooled"], sign = "")

saveRDS(list(versions = versions, res = res), "output/rnn/real_results.rds")
cat("\nsaved: output/rnn/real_results.rds\n")
