# Paper 3: the checks on simulated data registered in the addendum to H3DSB (https://doi.org/10.17605/OSF.IO/HKAR9;
# predictions/paper3_habit.md, "Checks on simulated data"). Is habit's weight recoverable, and does NOVA + habit stay
# out of the way when the people simulated have no habit?
#   R1  simulated from NOVA + habit: NOVA + habit beats NOVA on held-out choices, z > 1.645
#   R2  the same sample: Spearman rho between each person's recovered beta_H (fold 1) and the beta_H that simulated
#       them >= .5, and the recovered group mean within 25% of the simulated one
#   R3  simulated from NOVA: NOVA + habit does not beat NOVA (z <= 1.645), and the recovered group mean of beta_H is
#       within +-0.25 of 0
# Group means are fold 1's (as in R2), on the parameters' own scale (lower + (upper - lower) x plogis(mu), the scale
# script 66c prints); the simulated group mean is the build fit's own, from the same file the people were drawn from.
# All ten folds' group means are printed too.
#
# The two samples, 438 people each, one per build-sample participant (replication438):
#   sim_habit  choices drawn trial by trial from NOVA + habit with that participant's fold-1 fit (script 66b,
#              output/pooled/cv/replication438/nova_habit_fold01.rds); seed 661
#   sim_nova   the same from NOVA with that participant's fold-1 fit (script 54, nova_fold01.rds); seed 662
# Each outcome is a (win, loss) pair drawn at random from the pairs observed on the chosen deck in that participant's
# own study, as scripts 02-06 draw each deck's outcomes from those observed. The simulator is checked against the
# models' own log-probabilities (scripts 50 and 66) on every simulated choice.
#
# Fitting: the same ten folds and the same expectation-maximization as scripts 54 and 66b (em_fit below is 66b's loop).
#   nova        Script 54 starts from each person's unpooled fit, which simulated people do not have. Here everyone
#               starts at the group mean of the build sample's pooled NOVA fit for the same fold (script 54), with that
#               fit's group prior as the starting prior. Saved as output/pooled/cv/<sample>/nova_foldXX.rds.
#   nova_habit  Exactly as script 66b: each person starts from their pooled NOVA fit (above) for the same fold with
#               beta_H = 0; starting prior for beta_H mean 0, sd 1 on the unbounded scale. Saved as nova_habit_foldXX.rds.
# Each fit saves its state after every round (output/sim/checkpoints/, which git ignores), so a fit stopped by Kodiak's
# time limit carries on from its last round when it is submitted again.
#
# Usage (from the project folder):
#   Rscript scripts/66e_recovery.R simulate                                   output/sim/sim_habit.rds, sim_nova.rds
#   Rscript scripts/66e_recovery.R fit <sim_habit|sim_nova> <nova|nova_habit> <fold> [quick]
#   Rscript scripts/66e_recovery.R score > output/pooled/recovery_checks.txt
#   quick: the first 12 people and 3 rounds, for testing (saved with _quick, which git ignores)
# On Kodiak, everything but the scoring: bash kodiak/recovery_submit.sh
args <- commandArgs(trailingOnly = TRUE)
mode <- args[1]
stopifnot(mode %in% c("simulate", "fit", "score"))
source("scripts/43_prereg_data.R")
source("scripts/66_nova_variants.R")                     # NOVA and NOVA + habit (also scripts 50 and 43b); checks them
build <- "replication438"
sims <- c(sim_habit = 661, sim_nova = 662)
specs <- list(nova = hybrid_models$hybrid, nova_habit = nova_variants$nova_habit)
fold_file <- function(data, model, f, quick = FALSE)
  sprintf("output/pooled/cv/%s/%s_fold%02d%s.rds", data, model, f, if (quick) "_quick" else "")
by_subj <- function(fit) fit[order(fit$subj), ]

# ------------------------------------------------------------------------------------------------------- simulate
# One simulated person: NOVA's updates (script 66's nova_plus_lp), with or without habit, choosing at random by the
# model's probabilities. Returns the choices, outcomes and the log-probability of each choice made.
sim_person <- function(par, pools, habit) {
  Arew <- par[1]; Apun <- par[2]; K <- 3^par[3] - 1
  betaF <- par[4]; betaP <- par[5]; alpha <- par[6]; Q0 <- par[7]; D <- par[8]
  betaH <- if (habit) par[9] else 0
  Ev <- rep(Q0, 4)
  EF <- PS <- H <- c(0, 0, 0, 0)
  choice <- win <- loss <- lp <- rep(NA, 100)
  for (t in 1:100) {
    V <- Ev + EF * betaF + PS * betaP + H * betaH
    lpv <- V - max(V) - log(sum(exp(V - max(V))))
    j <- sample.int(4, 1, prob = exp(lpv))
    k <- sample.int(nrow(pools[[j]]), 1)
    choice[t] <- j; win[t] <- pools[[j]][k, 1]; loss[t] <- pools[[j]][k, 2]; lp[t] <- lpv[j]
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
  list(choice = choice, win = win, loss = loss, lp = lp)
}

if (mode == "simulate") {
  d <- load_kept(build)
  n <- nrow(d$choice)
  # Each study's (win, loss) pairs on each deck
  pools <- lapply(setNames(unique(d$study), unique(d$study)), function(s) lapply(1:4, function(j) {
    r <- which(d$study == s)
    sel <- d$choice[r, , drop = FALSE] == j
    cbind(d$win[r, , drop = FALSE][sel], d$loss[r, , drop = FALSE][sel])
  }))
  stopifnot(all(sapply(pools, function(p) all(sapply(p, nrow) > 0))))
  dir.create("output/sim", showWarnings = FALSE)
  for (s in names(sims)) {
    model <- if (s == "sim_habit") "nova_habit" else "nova"
    src <- fold_file(build, model, 1)
    fit <- by_subj(readRDS(src)$fit)
    stopifnot(identical(as.integer(fit$subj), as.integer(d$kept)))
    true <- fit[, specs[[model]]$names]
    set.seed(sims[[s]])
    out <- list(choice = matrix(NA, n, 100), win = matrix(NA, n, 100), loss = matrix(NA, n, 100))
    worst <- 0
    for (i in 1:n) {
      p <- unlist(true[i, ])
      x <- sim_person(p, pools[[d$study[i]]], habit = model == "nova_habit")
      out$choice[i, ] <- x$choice; out$win[i, ] <- x$win; out$loss[i, ] <- x$loss
      worst <- max(worst, abs(specs[[model]]$lp(p, x$choice, x$win, x$loss) - x$lp))   # the simulator is the model
    }
    stopifnot(worst < 1e-10)
    out <- c(out, list(study = d$study, scheme = d$scheme, true = true, source_rows = d$kept, parameters_from = src,
                       seed = sims[[s]], made = format(Sys.time())))
    saveRDS(out, sprintf("output/sim/%s.rds", s))
    cat(sprintf("%s: %d people from %s (seed %d); simulator against the model's log-probabilities: largest difference %.1g\n",
                s, n, src, sims[[s]], worst))
    cat("  share of choices by deck:", paste(sprintf("%.3f", tabulate(out$choice, 4) / length(out$choice)), collapse = " "),
        "  (real:", paste(sprintf("%.3f", tabulate(d$choice, 4) / length(d$choice)), collapse = " "), ")\n")
  }
}

# ------------------------------------------------------------------------------------------------------------ fit
# Script 66b's expectation-maximization (each person's fit under the group prior, then the prior from everyone's fits,
# until the largest change is below 0.01), saving its state after every round.
em_fit <- function(m, d, X, mu, sig2, fold, rounds, ckpt) {
  lo <- m$lower; hi <- m$upper; K <- length(lo)
  to_p <- function(x) lo + (hi - lo) * plogis(x)
  test <- test_trials(fold)
  train <- !(1:100 %in% test)
  n <- nrow(d$choice)
  nll <- function(x, i) -sum(m$lp(to_p(x), d$choice[i, ], d$win[i, ], d$loss[i, ])[train])
  V <- matrix(NA, n, K)
  conv <- rep(NA, n)
  r <- 0
  change <- Inf
  if (file.exists(ckpt)) {
    s <- readRDS(ckpt)
    X <- s$X; mu <- s$mu; sig2 <- s$sig2; V <- s$V; conv <- s$conv; r <- s$r; change <- s$change
    cat(sprintf("resuming after round %d (largest change %.4f)\n", r, change))
  }
  t0 <- Sys.time()
  while (r < rounds && change >= 0.01) {
    r <- r + 1
    for (i in 1:n) {                                      # E-step: each person's best fit under the group prior
      obj <- function(x) nll(x, i) + sum((x - mu)^2 / (2 * sig2))
      f <- optim(X[i, ], obj, method = "BFGS", control = list(maxit = 500))
      X[i, ] <- f$par
      conv[i] <- f$convergence
      H <- tryCatch(optimHess(f$par, obj), error = function(e) diag(1 / sig2))
      v <- tryCatch(diag(solve(H)), error = function(e) 1 / pmax(diag(H), 1e-6))
      V[i, ] <- pmin(pmax(v, 0), 100)
    }
    mu_new <- colMeans(X)                                 # M-step: the group prior
    sig2_new <- pmax(colMeans(X^2 + V) - mu_new^2, 1e-4)
    change <- max(abs(mu_new - mu), abs(sqrt(sig2_new) - sqrt(sig2)))
    mu <- mu_new; sig2 <- sig2_new
    saveRDS(list(X = X, mu = mu, sig2 = sig2, V = V, conv = conv, r = r, change = change), ckpt)
    cat(sprintf("round %d: largest change %.4f (%.1f min)\n", r, change, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  }
  # Held-out predictions with the pooled fits
  res <- data.frame(subj = 1:n)
  res[c(m$names, "train_nll", "heldout_ll", "conv")] <- NA
  heldout_lp <- matrix(NA, n, length(test), dimnames = list(NULL, test))
  for (i in 1:n) {
    p <- to_p(X[i, ])
    lp <- m$lp(p, d$choice[i, ], d$win[i, ], d$loss[i, ])
    res[i, m$names] <- p
    res$train_nll[i] <- -sum(lp[train])
    res$heldout_ll[i] <- sum(lp[!train])
    res$conv[i] <- conv[i]
    heldout_lp[i, ] <- lp[test]
  }
  list(fit = res, heldout_lp = heldout_lp, mu = setNames(mu, m$names), sigma = setNames(sqrt(sig2), m$names),
       rounds = r, last_change = change)
}

if (mode == "fit") {
  s <- args[2]; model <- args[3]; fold <- as.integer(args[4]); quick <- "quick" %in% args
  stopifnot(s %in% names(sims), model %in% names(specs), fold %in% 1:10)
  out_file <- fold_file(s, model, fold, quick)
  if (file.exists(out_file)) { cat("already done:", out_file, "\n"); quit(save = "no") }
  d <- readRDS(sprintf("output/sim/%s.rds", s))
  if (quick) d[c("choice", "win", "loss")] <- lapply(d[c("choice", "win", "loss")], function(x) x[1:12, , drop = FALSE])
  n <- nrow(d$choice)
  m <- specs[[model]]
  lo <- m$lower; hi <- m$upper
  to_x <- function(p) qlogis(pmin(pmax((p - lo) / (hi - lo), 1e-4), 1 - 1e-4))
  if (model == "nova") {
    b <- readRDS(fold_file(build, "nova", fold))         # the build sample's pooled NOVA fit (script 54)
    stopifnot(identical(names(b$mu), m$names))
    mu <- b$mu
    sig2 <- b$sigma^2
    X <- matrix(mu, n, length(mu), byrow = TRUE)
  } else {
    nv <- fold_file(s, "nova", fold, quick)
    if (!file.exists(nv)) stop("fit NOVA to ", s, " fold ", fold, " first (", nv, ")")
    start <- by_subj(readRDS(nv)$fit)
    extras <- setdiff(m$names, nova_names)
    start[extras] <- 0
    X <- t(sapply(1:n, function(i) to_x(unlist(start[i, m$names]))))
    mu <- colMeans(X)
    sig2 <- pmax(apply(X, 2, var), 1e-4)
    sig2[m$names %in% extras] <- 1
  }
  dir.create("output/sim/checkpoints", recursive = TRUE, showWarnings = FALSE)
  ckpt <- sprintf("output/sim/checkpoints/%s_%s_fold%02d%s.rds", s, model, fold, if (quick) "_quick" else "")
  res <- em_fit(m, d, X, mu, sig2, fold, rounds = if (quick) 3 else 30, ckpt = ckpt)
  dir.create(dirname(out_file), recursive = TRUE, showWarnings = FALSE)
  saveRDS(c(res, list(data = s, model = model, fold = fold)), out_file)
  cat("saved", out_file, "\n")
  print(table(res$fit$conv))                              # optimizer codes (0 = converged)
  print(round(rbind(group_mean = lo + (hi - lo) * plogis(res$mu), sd_on_logit_scale = res$sigma), 3))
}

# ---------------------------------------------------------------------------------------------------------- score
if (mode == "score") {
  z_test <- function(x) {
    se <- sd(x) * sqrt(length(x))
    c(sum = sum(x), se = se, z = sum(x) / se, better = sum(x > 0), n = length(x))
  }
  per_ll <- function(s, model) {
    files <- fold_file(s, model, 1:10)
    if (!all(file.exists(files))) return(NULL)
    Reduce(`+`, lapply(files, function(f) { x <- by_subj(readRDS(f)$fit); setNames(x$heldout_ll, x$subj) }))
  }
  gmean <- function(r, p, m) { k <- match(p, m$names); m$lower[k] + (m$upper[k] - m$lower[k]) * plogis(r$mu[[p]]) }
  line <- function(label, r) cat(sprintf("  %-34s %+8.1f  SE %6.1f  z %6.2f  better for %3d of %3d\n", label, r[["sum"]],
                                         r[["se"]], r[["z"]], r[["better"]], r[["n"]]))
  verdict <- function(ok) if (isTRUE(ok)) "PASSES" else "FAILS"
  mh <- specs$nova_habit
  cat("Paper 3, checks on simulated data (HKAR9: R1-R3)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")

  # R1 and R2: simulated with habit
  a <- per_ll("sim_habit", "nova_habit"); b <- per_ll("sim_habit", "nova")
  if (is.null(a) || is.null(b)) cat("\nsim_habit: not all ten folds of both fits yet\n") else {
    sim <- readRDS("output/sim/sim_habit.rds")
    r1 <- z_test(a - b)
    cat("\nSimulated from NOVA + habit (sim_habit), held-out log-likelihood:\n")
    line("NOVA + habit - NOVA", r1)
    cat(sprintf("R1  NOVA + habit beats NOVA, z > 1.645: %s (z %.2f)\n", verdict(r1[["z"]] > 1.645), r1[["z"]]))
    f1 <- readRDS(fold_file("sim_habit", "nova_habit", 1))
    rec <- by_subj(f1$fit)
    rho <- cor(rec$betaH, sim$true$betaH, method = "spearman")
    gm_sim <- gmean(readRDS(sim$parameters_from), "betaH", mh)
    gm_rec <- gmean(f1, "betaH", mh)
    ok2 <- rho >= .5 && abs(gm_rec - gm_sim) <= .25 * abs(gm_sim)
    cat(sprintf("R2  recovered against simulated beta_H (fold 1): Spearman %.3f (needs >= .5); group mean %.3f against %.3f (needs within 25%%, %.3f to %.3f): %s\n",
                rho, gm_rec, gm_sim, gm_sim - .25 * abs(gm_sim), gm_sim + .25 * abs(gm_sim), verdict(ok2)))
    cat("  recovered group mean of beta_H, folds 1-10:",
        paste(sprintf("%.2f", sapply(1:10, function(f) gmean(readRDS(fold_file("sim_habit", "nova_habit", f)), "betaH", mh))), collapse = " "), "\n")
    cat("  every parameter, recovered (fold 1) against simulated, Spearman:",
        paste(sprintf("%s %.2f", mh$names, sapply(mh$names, function(p) cor(rec[[p]], sim$true[[p]], method = "spearman"))), collapse = ", "), "\n")
    cat(sprintf("  recovered beta_H against recovered beta_P (habit against NOVA's short-term perseverance), fold 1: Pearson %.2f, Spearman %.2f\n",
                cor(rec$betaH, rec$betaP), cor(rec$betaH, rec$betaP, method = "spearman")))
    real <- by_subj(readRDS(sim$parameters_from)$fit)
    cat(sprintf("  (the same in the build sample's own fit, fold 1: Pearson %.2f, Spearman %.2f)\n",
                cor(real$betaH, real$betaP), cor(real$betaH, real$betaP, method = "spearman")))
  }

  # R3: simulated without habit
  a <- per_ll("sim_nova", "nova_habit"); b <- per_ll("sim_nova", "nova")
  if (is.null(a) || is.null(b)) cat("\nsim_nova: not all ten folds of both fits yet\n") else {
    r3 <- z_test(a - b)
    cat("\nSimulated from NOVA (sim_nova), held-out log-likelihood:\n")
    line("NOVA + habit - NOVA", r3)
    f1 <- readRDS(fold_file("sim_nova", "nova_habit", 1))
    gm <- gmean(f1, "betaH", mh)
    ok3 <- r3[["z"]] <= 1.645 && abs(gm) <= .25
    cat(sprintf("R3  NOVA + habit does not beat NOVA (z %.2f, needs <= 1.645); group mean of beta_H %.3f (needs within +-0.25 of 0): %s\n",
                r3[["z"]], gm, verdict(ok3)))
    cat("  recovered group mean of beta_H, folds 1-10:",
        paste(sprintf("%.2f", sapply(1:10, function(f) gmean(readRDS(fold_file("sim_nova", "nova_habit", f)), "betaH", mh))), collapse = " "), "\n")
    sim <- readRDS("output/sim/sim_nova.rds")
    rec <- by_subj(readRDS(fold_file("sim_nova", "nova", 1))$fit)
    cat("  NOVA's parameters, recovered (fold 1) against simulated, Spearman:",
        paste(sprintf("%s %.2f", nova_names, sapply(nova_names, function(p) cor(rec[[p]], sim$true[[p]], method = "spearman"))), collapse = ", "), "\n")
  }
  cat("\nIf R3 fails, a win for NOVA + habit in T1 could come from the fitting procedure rather than from people, and T1\n",
      "is reported with that caveat. If R1 or R2 fails, beta_H is not interpreted person by person.\n", sep = "")
}
