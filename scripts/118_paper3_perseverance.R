# Paper 3, exploratory: why is habit added to NOVA, and not put in the place of perseverance? Set December 28, 2026, after
# every registered result was in. The rules below were written before any of the two new models was fit.
#
# Both terms follow past choices and ignore what the choices paid, so a reader will ask whether one can do the work of both.
# Four models, all from NOVA (script 50) with or without its perseverance (K', betaP) and with or without habit (betaH):
#   none    neither term                                   (6 parameters)   new
#   pers    perseverance only: NOVA itself                 (8)              saved by script 54 (forward: script 57)
#   swap    habit only, in the place of perseverance       (7)              new
#   both    NOVA + habit                                   (9)              saved by script 115, model "habit" (forward: 57)
#
# The rules:
#   1. The question: is perseverance still needed when habit is there? both - swap, the three samples' totals added up.
#      z > 1.645: yes, habit cannot take its place. z < -1.645: the model is better without it. Between: these data do not
#      show that perseverance is needed, and the paper says so.
#   2. Beside it, described: the same forward (two pool samples, each choice from the earlier ones only); swap - pers (which
#      of the two terms does more alone?); and what each term adds to none.
#   3. Controls on made-up players (one per person of the build sample): players without perseverance (from swap) must not
#      give both - swap z > 1.645; players with it (script 115's, from both) should.
#   4. Why, described: perseverance's weight can pull toward the last deck (positive) or away from it (negative). How many
#      people have each sign, how large are the weights, and does each kind lose when the term is taken out? For the last
#      question a person's sign in each fold comes from the choices that fold trained on, never from the scored ones.
#
# Fits: as script 115 (held out: group prior, ten folds; forward: refit after every choice), with its functions and its C
# code. The two new models get a second start in every round, the group's mean, because they start from fits made with a
# term they do not have. That can only help them, so it works against rule 1.
#
# Usage (from the project folder): Rscript scripts/118_paper3_perseverance.R <step> [cores=16] [quick]
#   steps, in order: check, fit, forward, fake, score        (quick: a few people, 2 folds, for testing; saved apart)
args118 <- commandArgs(trailingOnly = TRUE)
step118 <- args118[1]
stopifnot(step118 %in% c("check", "fit", "forward", "fake", "score"))
src <- readLines("scripts/115_paper3_rivals.R")
src <- src[1:(grep("^# -+ steps", src) - 1)]                # script 115's functions, not its steps
commandArgs <- function(...) args118
eval(parse(text = src))
rm(commandArgs)
root115 <- root
root <- if (quick) "output/pooled/swap_quick" else "output/pooled/swap"
old_file <- function(set, model, f) sprintf("%s/%s/%s_fold%02d.rds", root115, set, model, f)

off <- match(c("Kprime", "betaP"), nova_names)              # the parameters of perseverance
stopifnot(!anyNA(off), nova_lower[off[2]] == -nova_upper[off[2]])   # so that x = 0 is a weight of exactly 0
two <- list(none = mods$nova, swap = mods$habit)

fit_without <- function(m, d, start, fold) {                # script 115's fit_fold with perseverance held at 0
  n <- nrow(d$choice)
  K <- length(m$lo)
  free <- setdiff(seq_len(K), off)
  train <- !(1:100 %in% test_trials(fold))
  X <- t(apply(cbind(start, matrix(0, n, length(m$extras))), 1, function(p) to_x(m, p)))
  X[, off] <- 0
  mu <- colMeans(X)
  sig2 <- pmax(apply(X, 2, var), 1e-4)
  if (length(m$extras)) sig2[-(1:8)] <- 1
  sig2[off] <- 1
  V <- matrix(0, n, K)
  for (r in 1:30) {
    for (i in 1:n) {
      ch <- d$choice[i, ]; w <- d$win[i, ]; l <- d$loss[i, ]
      full <- numeric(K)
      obj <- function(z) { full[free] <- z; .Call(sym_obj, full, m$lo, m$hi, ch, w, l, train, m$flag, mu, sig2) }
      f <- optim(X[i, free], obj, method = "BFGS", control = list(maxit = 500))
      g <- tryCatch(optim(mu[free], obj, method = "BFGS", control = list(maxit = 500)), error = function(e) f)
      if (is.finite(g$value) && g$value < f$value) f <- g
      X[i, free] <- f$par
      H <- tryCatch(optimHess(f$par, obj), error = function(e) diag(1 / sig2[free]))
      v <- tryCatch(diag(solve(H)), error = function(e) 1 / pmax(diag(H), 1e-6))
      V[i, free] <- pmin(pmax(v, 0), 100)
    }
    mu_new <- colMeans(X)
    sig2_new <- pmax(colMeans(X^2 + V) - mu_new^2, 1e-4)
    sig2_new[off] <- 1
    change <- max(abs(mu_new - mu), abs(sqrt(sig2_new) - sqrt(sig2)))
    mu <- mu_new; sig2 <- sig2_new
    if (change < 0.01) break
  }
  P <- t(apply(X, 1, function(x) to_p(m, x)))
  colnames(P) <- m$names
  held <- sapply(1:n, function(i) sum(lp_of(m, P[i, ], d$choice[i, ], d$win[i, ], d$loss[i, ])[!train]))
  list(par = P, held = held, mu = setNames(mu, m$names), sig2 = setNames(sig2, m$names), rounds = r, last_change = change)
}

if (step118 == "check") {
  set.seed(118)
  worst <- c(0, 0, 0)
  for (k in 1:200) {
    ch <- sample(1:4, 100, TRUE); w <- sample(c(0, 50, 100), 100, TRUE); l <- -sample(c(0, 0, 50, 250, 1250), 100, TRUE)
    p <- runif(8, nova_lower, nova_upper); p[off[2]] <- 0; b <- runif(1, -10, 10)
    q <- p; q[off[1]] <- runif(1, nova_lower[off[1]], nova_upper[off[1]])       # with no weight, the decay must not matter
    worst[1] <- max(worst[1], abs(lp_of(two$none, p, ch, w, l) - hybrid_lp(q, ch, w, l)))
    worst[2] <- max(worst[2], abs(lp_of(two$swap, c(p, b), ch, w, l) - nova_variants$nova_habit$lp(c(q, b), ch, w, l)))
    worst[3] <- max(worst[3], abs(to_p(two$swap, rep(0, 9))[off[2]]))
  }
  cat(sprintf("the two models against scripts 50 and 66 with a perseverance weight of 0: largest difference %.1e, %.1e; the weight held at %.1e\n",
              worst[1], worst[2], worst[3]))
  stopifnot(worst < 1e-9)
  if (!quick) {                                             # the saved fits are the ones in the paper
    for (s in samples) {
      a <- sum(sapply(folds, function(f) sum(readRDS(old_file(s, "habit", f))$held)))
      b <- sum(sapply(folds, function(f) sum(readRDS(sprintf("output/pooled/cv/%s/nova_habit_fold%02d.rds", s, f))$fit$heldout_ll)))
      cat(sprintf("both, %s: script 115's fits %.1f, script 66b's %.1f\n", s, a, b))
      stopifnot(abs(a - b) < 3)
    }
  }
  cat("THE CHECK PASSED\n")
}

if (step118 == "fit") {
  tasks <- expand.grid(fold = folds, model = names(two), set = samples, stringsAsFactors = FALSE)
  tasks$file <- mapply(fold_file, tasks$set, tasks$model, tasks$fold)
  run_all(tasks, function(k) fit_without(two[[k$model]], few(people_of(k$set)), head(start_of(k$set, k$fold), if (quick) 14 else 1e6), k$fold),
          "held-out fits")
}

if (step118 == "forward") {                                 # as script 115's forward step, with perseverance held at 0
  parts <- if (quick) 1 else 8
  tasks <- expand.grid(part = 1:parts, model = names(two), set = c("horstmann", "replication438"), stringsAsFactors = FALSE)
  tasks$file <- sprintf("%s/forward_%s/%s_part%d.rds", root, tasks$set, tasks$model, tasks$part)
  one <- function(k) {
    m <- two[[k$model]]
    K <- length(m$lo); free <- setdiff(seq_len(K), off)
    d <- few(people_of(k$set), 3)
    other <- if (k$set == "horstmann") "replication438" else "horstmann"
    pri <- lapply(folds, function(f) readRDS(fold_file(other, k$model, f)))
    mu <- colMeans(do.call(rbind, lapply(pri, `[[`, "mu")))
    sig2 <- colMeans(do.call(rbind, lapply(pri, `[[`, "sig2")))
    stopifnot(mu[off] == 0)
    who <- which(rep(1:parts, length.out = nrow(d$choice)) == k$part)
    lp <- matrix(NA, length(who), 99)
    for (q in seq_along(who)) {
      i <- who[q]
      x <- mu
      for (t in 2:100) {
        s <- seq_len(t - 1)
        ch <- d$choice[i, s]; w <- d$win[i, s]; l <- d$loss[i, s]; all_on <- rep(TRUE, t - 1)
        full <- numeric(K)
        obj <- function(z) { full[free] <- z; .Call(sym_obj, full, m$lo, m$hi, ch, w, l, all_on, m$flag, mu, sig2) }
        f <- tryCatch(optim(x[free], obj, method = "BFGS", control = list(maxit = 500)), error = function(e) NULL)
        if (!is.null(f) && is.finite(f$value)) x[free] <- f$par
        lp[q, t - 1] <- lp_of(m, to_p(m, x), d$choice[i, 1:t], d$win[i, 1:t], d$loss[i, 1:t])[t]
      }
    }
    list(who = who, lp = rowSums(lp))
  }
  run_all(tasks, one, "forward predictions")
}

if (step118 == "fake") {
  f <- sprintf("%s/fake_swap/players.rds", root)
  if (!file.exists(f)) {                                    # made as script 115 made its players, from swap's fold-1 parameters
    set.seed(1180)
    real <- few(people_of("replication438"))
    par <- readRDS(fold_file("replication438", "swap", 1))$par
    m <- two$swap
    d <- real
    for (i in seq_len(nrow(d$choice))) {
      same <- real$study == real$study[i]
      pool <- lapply(1:4, function(j) { q <- which(real$choice == j & same); cbind(real$win[q], real$loss[q]) })
      for (t in 1:100) {
        pr <- exp(sapply(1:4, function(j) lp_of(m, par[i, ], c(d$choice[i, seq_len(t - 1)], j), c(d$win[i, seq_len(t - 1)], 0),
                                                c(d$loss[i, seq_len(t - 1)], 0))[t]))
        j <- sample(1:4, 1, prob = pr)
        o <- pool[[j]][sample.int(nrow(pool[[j]]), 1), ]
        d$choice[i, t] <- j; d$win[i, t] <- o[1]; d$loss[i, t] <- o[2]
      }
    }
    dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
    saveRDS(d, f)
  }
  tasks <- rbind(expand.grid(fold = folds, model = c("swap", "both"), set = "fake_swap", stringsAsFactors = FALSE),
                 expand.grid(fold = folds, model = "swap", set = "fake_habit", stringsAsFactors = FALSE))
  tasks$file <- mapply(fold_file, tasks$set, tasks$model, tasks$fold)
  run_all(tasks, function(k) {
    st <- head(start_of("replication438", k$fold), if (quick) 14 else 1e6)
    d <- readRDS(if (k$set == "fake_swap") f else sprintf("%s/fake_habit/players.rds", root115))
    if (k$model == "swap") fit_without(two$swap, d, st, k$fold) else fit_fold(mods$habit, d, st, k$fold)
  }, "fits to made-up players")
}

if (step118 == "score") {
  first <- function(x) if (quick) head(x, 14) else x
  held <- function(set, k) switch(k,
    pers = first(Reduce(`+`, lapply(folds, function(f) { a <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", set, f))$fit
      a$heldout_ll[order(a$subj)] }))),
    both = Reduce(`+`, lapply(folds, function(f) readRDS(old_file(set, "habit", f))$held)),
    Reduce(`+`, lapply(folds, function(f) readRDS(fold_file(set, k, f))$held)))
  forward <- function(set, k) {
    if (k %in% c("pers", "both")) {
      per <- readRDS(if (set == "horstmann") "output/forward/compare_horstmann_prior-replication438_habit.rds" else
        "output/forward/compare_replication438_habit.rds")$per
      return(per[, if (k == "pers") "nova" else "nova_habit"])
    }
    x <- lapply(Sys.glob(sprintf("%s/forward_%s/%s_part*.rds", root, set, k)), readRDS)
    unlist(lapply(x, `[[`, "lp"))[order(unlist(lapply(x, `[[`, "who")))]
  }
  z_of <- function(x) { se <- sd(x) * sqrt(length(x)); c(sum(x), se, sum(x) / se, sum(x > 0), length(x)) }
  show <- function(x) {
    r <- lapply(x, z_of)
    for (s in names(r)) cat(sprintf("    %-16s %+8.1f  SE %6.1f  z %6.2f  better for %3d of %3d\n", s, r[[s]][1], r[[s]][2], r[[s]][3], r[[s]][4], r[[s]][5]))
    a <- sum(sapply(r, `[`, 1)); b <- sqrt(sum(sapply(r, `[`, 2)^2))
    if (length(r) > 1) cat(sprintf("    %-16s %+8.1f  SE %6.1f  z %6.2f\n", "together", a, b, a / b))
    a / b
  }
  cat("Paper 3, exploratory: can habit take the place of perseverance? (scripts/118_paper3_perseverance.R)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
  cat("none: neither term. pers: perseverance only (NOVA). swap: habit only. both: NOVA + habit.\n")
  ways <- list(`HELD OUT (ten folds; three samples)` = list(sets = samples, get = held))
  if (!quick) ways[["FORWARD (each choice from the earlier ones only; the pool's two samples)"]] <- list(sets = samples[1:2], get = forward)
  z1 <- NULL
  for (w in names(ways)) {
    M <- lapply(setNames(ways[[w]]$sets, ways[[w]]$sets), function(s) sapply(c("none", "pers", "swap", "both"), function(k) ways[[w]]$get(s, k)))
    cat("\n================================================", w, "\n")
    for (s in names(M)) cat(sprintf("  totals, %-15s none %.1f, pers %.1f, swap %.1f, both %.1f; probability of the choice made %s\n", s, sum(M[[s]][, 1]),
      sum(M[[s]][, 2]), sum(M[[s]][, 3]), sum(M[[s]][, 4]), paste(sprintf("%.4f", exp(colSums(M[[s]]) / (99 * nrow(M[[s]])))), collapse = ", ")))
    d <- function(a, b) lapply(M, function(x) x[, a] - x[, b])
    cat("  Rule 1: is perseverance needed beside habit? both - swap\n"); z1 <- c(z1, show(d("both", "swap")))
    cat("  Which term does more alone? swap - pers\n"); show(d("swap", "pers"))
    cat("  What perseverance adds to neither: pers - none\n"); show(d("pers", "none"))
    cat("  What habit adds to neither: swap - none\n"); show(d("swap", "none"))
    cat("  What habit adds to perseverance: both - pers\n"); show(d("both", "pers"))
  }
  cat(sprintf("\nRULE 1, held out, all samples together: z = %.2f: %s\n", z1[1], if (z1[1] > 1.645) "perseverance is needed; habit cannot take its place" else
    if (z1[1] < -1.645) "the model is better without perseverance" else "these data do not show that perseverance is needed beside habit"))

  cat("\n================================================ WHY: PERSEVERANCE'S WEIGHT, PERSON BY PERSON\n")
  for (s in samples) {
    B <- sapply(folds, function(f) readRDS(old_file(s, "habit", f))$par[, "betaP"])
    N <- first(sapply(folds, function(f) { a <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", s, f))$fit; a$betaP[order(a$subj)] }))
    if (quick) N <- N[1:14, ]
    b <- rowMeans(B); a <- rowMeans(N)
    cat(sprintf("  %-15s in NOVA + habit: mean %.2f, SD %.2f, median %.2f; negative for %d of %d (%.0f%%), beyond 1 in size for %.0f%%; same sign in all folds for %.0f%%\n",
                s, mean(b), sd(b), median(b), sum(b < 0), length(b), 100 * mean(b < 0), 100 * mean(abs(b) > 1), 100 * mean(abs(rowSums(sign(B))) == length(folds))))
    cat(sprintf("  %-15s in NOVA:         mean %.2f, SD %.2f, median %.2f; negative for %d of %d (%.0f%%)\n", "", mean(a), sd(a), median(a), sum(a < 0), length(a), 100 * mean(a < 0)))
    H <- sapply(folds, function(f) readRDS(old_file(s, "habit", f))$held - readRDS(fold_file(s, "swap", f))$held)
    up <- rowSums(H * (B > 0)); down <- rowSums(H * (B < 0))
    cat("    both - swap, on the folds where the person's weight, fit to the other folds, was\n")
    for (k in c("above 0", "below 0")) { x <- z_of(if (k == "above 0") up else down)
      cat(sprintf("      %s  %+8.1f  SE %6.1f  z %6.2f  (%d of %d folds)\n", k, x[1], x[2], x[3], sum(if (k == "above 0") B > 0 else B < 0), length(B))) }
  }
  g <- function(s, k, f, n) unname(to_p(two[[k]], readRDS(fold_file(s, k, f))$mu)[match(n, two[[k]]$names)])
  for (s in samples) { x <- sapply(folds, function(f) g(s, "swap", f, "betaH")); cat(sprintf("  habit's group weight without perseverance, %-15s %.2f (%.2f to %.2f)\n", s, mean(x), min(x), max(x))) }
  kern <- sprintf("output/pooled/cv/replication438/nova_kernel_fold%02d.rds", folds)
  if (all(file.exists(kern))) {
    T <- sapply(kern, function(f) { a <- readRDS(f)$fit; a$betaT[order(a$subj)] }); b <- rowMeans(T)
    cat(sprintf("  the choice kernel's weight (script 68b; habit is in that model too), replication438: mean %.2f, SD %.2f; negative for %d of %d (%.0f%%)\n",
                mean(b), sd(b), sum(b < 0), length(b), 100 * mean(b < 0)))
  }

  cat("\n================================================ MADE-UP PLAYERS (rule 3; held out)\n")
  sum_of <- function(files) Reduce(`+`, lapply(files, function(f) readRDS(f)$held))
  a <- z_of(sum_of(fold_file("fake_swap", "both", folds)) - sum_of(fold_file("fake_swap", "swap", folds)))
  cat(sprintf("  players without perseverance: both - swap (must not win)  %+8.1f  SE %6.1f  z %6.2f  %s\n", a[1], a[2], a[3], if (a[3] <= 1.645) "PASS" else "FAILS"))
  a <- z_of(sum_of(old_file("fake_habit", "habit", folds)) - sum_of(fold_file("fake_habit", "swap", folds)))
  cat(sprintf("  players with both terms:      both - swap (should win)    %+8.1f  SE %6.1f  z %6.2f  %s\n", a[1], a[2], a[3], if (a[3] > 1.645) "PASS" else "FAILS"))
}
