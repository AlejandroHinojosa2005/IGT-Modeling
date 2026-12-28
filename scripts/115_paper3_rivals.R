# Paper 3, exploratory: is it habit, or something that looks like habit? Set December 28, 2026, after every registered
# result was in. The rules below were written before any of these models was fit.
#
# Habit adds to each deck's value a count of how often it was chosen. A count can also stand in for something else
# ("spurious state dependence", Heckman, 1981): a person who simply likes one deck chooses it often, so the count is high
# on the deck they like. Four rivals, each one addition to NOVA (script 50) that gives back NOVA when it is switched off:
#   like     fixed likings: a constant for decks B, C and D (deck A is 0), the same all session. It is fit to choices from
#            the whole session, so in the held-out test it even knows a person's later choices; the count knows only the
#            earlier ones.                                                                         (3 parameters, -10 to 10)
#   steady   choices that grow more consistent: NOVA's value is multiplied by (t / 10)^c, as in the expectancy-valence
#            model (Busemeyer & Stout, 2002). c = 0 is NOVA.                                          (1, -5 to 5)
#   record   a deck's record, not its count: (net gains so far - net losses so far) / 100. Habit counts every choice,
#            whatever it paid; this counts only what paid.                                            (1, -10 to 10)
#   average  a long memory for what a deck paid: the mean of all its bent outcomes so far, never fading. (1, -10 to 10)
# Models: habit, and each rival alone and with habit (like, like_habit, steady, ...).
#
# The rules:
#   1. Alone against alone (the main question): does habit predict better than the rival? z of habit - rival, with the
#      samples' totals added up. Above 1.645: habit is the better account. Below -1.645: the rival is. Between: the two
#      cannot be told apart, and the paper says so. Held out (three samples) and forward (the pool's two samples, each
#      choice predicted from the earlier ones only). A fixed liking is fit to choices from the whole session, so held out
#      it knows a person's later choices and has an advantage; forward it does not, so for "like" the forward test counts.
#   2. Beside it: does habit still help when the rival is in the model? rival + habit against the rival, z > 1.645, AND the
#      group's habit weight above 0 in every sample, AND the made-up players below do not win the same way.
#   3. Made-up players (one per person of the build sample). From each rival, with no habit: rival + habit must not beat
#      the rival, and habit must not beat the rival alone. From habit: habit should beat each rival alone, or the real
#      comparison says little.
#   Why the sign in rule 2: a first version of this script, run on made-up data only (December 28, before any real fit),
#   showed that with fixed likings in the model the count can win with a NEGATIVE weight although there is no habit. A
#   constant fit to the whole session already holds how often each deck was chosen, so a deck chosen often so far must be
#   chosen less later (the bias of fixed effects in short panels; Nickell, 1981).
#
# Fits: exactly as scripts 66b (held out: group prior, ten folds, each person starting from their NOVA fit of the same
# fold with every extra at 0, its starting prior sd 1) and 57 (forward: refit after every choice, prior from the other
# sample). The likelihood is in C (115_paper3_rivals.c), checked against scripts 50 and 66.
#
# Usage (from the project folder): Rscript scripts/115_paper3_rivals.R <step> [cores=16] [quick]
#   steps, in order: check, fit, forward, fake, score     (quick: a few people, 2 folds, for testing; saved apart)
# Every fit is saved as it finishes (output/pooled/rivals), so a stopped run goes on where it was.
args <- commandArgs(trailingOnly = TRUE)
step <- args[1]
stopifnot(step %in% c("check", "fit", "forward", "fake", "score"))
cores <- as.integer(sub("cores=", "", c(grep("^cores=", args, value = TRUE), "cores=16")[1]))
quick <- "quick" %in% args
root <- if (quick) "output/pooled/rivals_quick" else "output/pooled/rivals"
dir.create(root, recursive = TRUE, showWarnings = FALSE)
folds <- if (quick) 1:2 else 1:10

source("scripts/43_prereg_data.R")
source("scripts/66_nova_variants.R")                      # also loads scripts 50 and 43b
suppressWarnings(rm(d))
build <- file.path(tempdir(), "rivals")
dir.create(build, showWarnings = FALSE)
invisible(file.copy("scripts/115_paper3_rivals.c", file.path(build, "rivals.c"), overwrite = TRUE))
so <- file.path(build, paste0("rivals", .Platform$dynlib.ext))
if (system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(so), shQuote(file.path(build, "rivals.c"))),
            stdout = FALSE, stderr = FALSE) != 0) stop("the C file did not compile")
dyn.load(so)
sym_lp <- getNativeSymbolInfo("rivals_lp")$address
sym_obj <- getNativeSymbolInfo("rivals_obj")$address

# ---------------------------------------------------------------------------------------------------------- the models
part <- list(habit = list(names = "betaH", lo = -10, hi = 10),
             like = list(names = c("likeB", "likeC", "likeD"), lo = rep(-10, 3), hi = rep(10, 3)),
             steady = list(names = "grow", lo = -5, hi = 5),
             record = list(names = "betaR", lo = -10, hi = 10),
             average = list(names = "betaM", lo = -10, hi = 10))
rivals <- c("like", "steady", "record", "average")
make <- function(on) {
  on <- names(part)[names(part) %in% on]
  list(flag = as.integer(names(part) %in% on), extras = unlist(lapply(part[on], `[[`, "names"), use.names = FALSE),
       names = c(nova_names, unlist(lapply(part[on], `[[`, "names"), use.names = FALSE)),
       lo = as.numeric(c(nova_lower, unlist(lapply(part[on], `[[`, "lo")))),
       hi = as.numeric(c(nova_upper, unlist(lapply(part[on], `[[`, "hi")))))
}
mods <- c(list(nova = make(character(0)), habit = make("habit")), setNames(lapply(rivals, make), rivals),
          setNames(lapply(rivals, function(r) make(c(r, "habit"))), paste0(rivals, "_habit")))
lp_of <- function(m, p, ch, w, l) .Call(sym_lp, as.numeric(p), as.integer(ch), as.numeric(w), as.numeric(l), m$flag)
to_x <- function(m, p) qlogis(pmin(pmax((p - m$lo) / (m$hi - m$lo), 1e-4), 1 - 1e-4))
to_p <- function(m, x) m$lo + (m$hi - m$lo) * plogis(x)

people_of <- function(name) {                              # choices, wins and losses of a sample, as its analyses use them
  d <- load_kept(name)
  list(choice = matrix(as.integer(d$choice), nrow(d$choice)), win = matrix(as.numeric(d$win), nrow(d$win)),
       loss = matrix(as.numeric(d$loss), nrow(d$loss)), study = d$study)
}
start_of <- function(name, fold) {                         # each person's NOVA fit with a group prior (script 54)
  f <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", name, fold))$fit
  f <- f[order(f$subj), ]
  as.matrix(f[, nova_names])
}

# ----------------------------------------------------------------------------------------- one fold, as script 66b fits
fit_fold <- function(m, d, start, fold) {
  n <- nrow(d$choice)
  K <- length(m$lo)
  train <- !(1:100 %in% test_trials(fold))
  P <- cbind(start, matrix(0, n, length(m$extras)))
  X <- t(apply(P, 1, function(p) to_x(m, p)))
  mu <- colMeans(X)
  sig2 <- pmax(apply(X, 2, var), 1e-4)
  if (length(m$extras)) sig2[-(1:8)] <- 1
  V <- matrix(NA, n, K)
  for (r in 1:30) {
    for (i in 1:n) {
      ch <- d$choice[i, ]; w <- d$win[i, ]; l <- d$loss[i, ]
      obj <- function(x) .Call(sym_obj, x, m$lo, m$hi, ch, w, l, train, m$flag, mu, sig2)
      f <- optim(X[i, ], obj, method = "BFGS", control = list(maxit = 500))
      X[i, ] <- f$par
      H <- tryCatch(optimHess(f$par, obj), error = function(e) diag(1 / sig2, K))
      v <- tryCatch(diag(solve(H)), error = function(e) 1 / pmax(diag(H), 1e-6))
      V[i, ] <- pmin(pmax(v, 0), 100)
    }
    mu_new <- colMeans(X)
    sig2_new <- pmax(colMeans(X^2 + V) - mu_new^2, 1e-4)
    change <- max(abs(mu_new - mu), abs(sqrt(sig2_new) - sqrt(sig2)))
    mu <- mu_new; sig2 <- sig2_new
    if (change < 0.01) break
  }
  P <- t(apply(X, 1, function(x) to_p(m, x)))
  colnames(P) <- m$names
  held <- sapply(1:n, function(i) sum(lp_of(m, P[i, ], d$choice[i, ], d$win[i, ], d$loss[i, ])[!train]))
  list(par = P, held = held, mu = setNames(mu, m$names), sig2 = setNames(sig2, m$names), rounds = r, last_change = change)
}

run_all <- function(tasks, one, what) {                    # tasks: a data frame with a column file; skips what is saved
  todo <- tasks[!file.exists(tasks$file), , drop = FALSE]
  cat(sprintf("%s: %d of %d still to do\n", what, nrow(todo), nrow(tasks)))
  if (!nrow(todo)) return(invisible())
  t0 <- Sys.time()
  out <- parallel::mclapply(seq_len(nrow(todo)), function(k) {
    r <- one(todo[k, ])
    dir.create(dirname(todo$file[k]), recursive = TRUE, showWarnings = FALSE)
    saveRDS(r, paste0(todo$file[k], ".part")); file.rename(paste0(todo$file[k], ".part"), todo$file[k])
    cat(sprintf("  %s  (%.1f min so far)\n", todo$file[k], as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    TRUE
  }, mc.cores = cores, mc.preschedule = FALSE)
  bad <- !sapply(out, isTRUE)
  if (any(bad)) stop(sum(bad), " fits failed; the first: ", conditionMessage(attr(out[[which(bad)[1]]], "condition")))
}
samples <- c("replication438", "horstmann", "ahn2014")
fold_file <- function(set, model, f) sprintf("%s/%s/%s_fold%02d.rds", root, set, model, f)
few <- function(d, n = 14) if (quick) lapply(d, function(x) if (is.matrix(x)) x[1:n, ] else x[1:n]) else d
new_models <- setdiff(names(mods), "nova")

# --------------------------------------------------------------------------------------------------------------- steps
if (step == "check") {
  set.seed(115)
  worst <- c(0, 0)
  for (k in 1:200) {
    ch <- sample(1:4, 100, TRUE); w <- sample(c(0, 50, 100), 100, TRUE); l <- -sample(c(0, 0, 50, 250, 1250), 100, TRUE)
    p <- runif(8, nova_lower, nova_upper); b <- runif(1, -10, 10)
    worst[1] <- max(worst[1], abs(lp_of(mods$nova, p, ch, w, l) - hybrid_lp(p, ch, w, l)))
    worst[2] <- max(worst[2], abs(lp_of(mods$habit, c(p, b), ch, w, l) - nova_variants$nova_habit$lp(c(p, b), ch, w, l)))
    for (r in rivals) {                                    # every rival at 0 is NOVA, and with habit it is NOVA + habit
      z <- rep(0, length(mods[[r]]$extras))
      worst[1] <- max(worst[1], abs(lp_of(mods[[r]], c(p, z), ch, w, l) - hybrid_lp(p, ch, w, l)))
      worst[2] <- max(worst[2], abs(lp_of(mods[[paste0(r, "_habit")]], c(p, b, z), ch, w, l) -
                                      nova_variants$nova_habit$lp(c(p, b), ch, w, l)))
    }
  }
  cat(sprintf("the C code against scripts 50 and 66, every rival switched off: largest difference %.1e, %.1e\n", worst[1], worst[2]))
  stopifnot(worst < 1e-9)
  # each rival against its definition, written out in R
  ch <- sample(1:4, 100, TRUE); w <- sample(c(0, 50, 100), 100, TRUE); l <- -sample(c(0, 0, 50, 250, 1250), 100, TRUE)
  p <- c(.3, .2, .5, 1, -.5, .5, 1, .9)
  x <- (w + l) / 100; u <- sign(x) * abs(x)^p[6]
  base <- function(t) {                                    # NOVA's four values before trial t, from its choice probabilities
    sapply(1:4, function(j) { c2 <- ch; c2[t] <- j; lp_of(mods$nova, p, c2, w, l)[t] })
  }
  soft <- function(v) v - max(v) - log(sum(exp(v - max(v))))
  far <- 0
  for (t in c(1, 2, 7, 40, 100)) {
    v <- base(t); past <- seq_len(t - 1)
    rec <- sapply(1:4, function(j) sum(sign(x[past])[ch[past] == j]) / 100)
    avg <- sapply(1:4, function(j) { q <- u[past][ch[past] == j]; if (length(q)) mean(q) else 0 })
    far <- max(far, abs(soft(v + c(0, 1, -2, .5))[ch[t]] - lp_of(mods$like, c(p, 1, -2, .5), ch, w, l)[t]),
               abs(soft(v * (t / 10)^.7)[ch[t]] - lp_of(mods$steady, c(p, .7), ch, w, l)[t]),
               abs(soft(v + 3 * rec)[ch[t]] - lp_of(mods$record, c(p, 3), ch, w, l)[t]),
               abs(soft(v + 1.5 * avg)[ch[t]] - lp_of(mods$average, c(p, 1.5), ch, w, l)[t]))
  }
  cat(sprintf("each rival against its definition written out in R: largest difference %.1e\n", far))
  stopifnot(far < 1e-9)
  if (file.exists("output/pooled/cv/horstmann/nova_habit_fold01.rds")) {     # script 66b's fit, made again
    old <- readRDS("output/pooled/cv/horstmann/nova_habit_fold01.rds")$fit
    new <- fit_fold(mods$habit, people_of("horstmann"), start_of("horstmann", 1), 1)
    cat(sprintf("NOVA + habit, Horstmann, fold 1, fit again: held-out total %.2f, script 66b's %.2f; largest difference in a person %.3f\n",
                sum(new$held), sum(old$heldout_ll), max(abs(new$held - old$heldout_ll[order(old$subj)]))))
    stopifnot(abs(sum(new$held) - sum(old$heldout_ll)) < 1)
  }
  cat("THE CHECK PASSED\n")
}

if (step == "fit") {
  tasks <- expand.grid(fold = folds, model = new_models, set = samples, stringsAsFactors = FALSE)
  tasks$file <- mapply(fold_file, tasks$set, tasks$model, tasks$fold)
  run_all(tasks, function(k) fit_fold(mods[[k$model]], few(people_of(k$set)), head(start_of(k$set, k$fold), if (quick) 14 else 1e6), k$fold),
          "held-out fits")
}

if (step == "forward") {
  parts <- if (quick) 1 else 8
  tasks <- expand.grid(part = 1:parts, model = new_models, set = c("horstmann", "replication438"), stringsAsFactors = FALSE)
  tasks$file <- sprintf("%s/forward_%s/%s_part%d.rds", root, tasks$set, tasks$model, tasks$part)
  one <- function(k) {                                     # as script 57
    m <- mods[[k$model]]
    d <- few(people_of(k$set), 3)
    other <- if (k$set == "horstmann") "replication438" else "horstmann"
    pri <- lapply(folds, function(f) readRDS(fold_file(other, k$model, f)))
    mu <- colMeans(do.call(rbind, lapply(pri, `[[`, "mu")))
    sig2 <- colMeans(do.call(rbind, lapply(pri, `[[`, "sig2")))
    who <- which(rep(1:parts, length.out = nrow(d$choice)) == k$part)
    lp <- matrix(NA, length(who), 99)
    for (q in seq_along(who)) {
      i <- who[q]
      x <- mu
      for (t in 2:100) {
        s <- seq_len(t - 1)
        ch <- d$choice[i, s]; w <- d$win[i, s]; l <- d$loss[i, s]; all_on <- rep(TRUE, t - 1)
        obj <- function(z) .Call(sym_obj, z, m$lo, m$hi, ch, w, l, all_on, m$flag, mu, sig2)
        f <- tryCatch(optim(x, obj, method = "BFGS", control = list(maxit = 500)), error = function(e) NULL)
        if (!is.null(f) && is.finite(f$value)) x <- f$par
        lp[q, t - 1] <- lp_of(m, to_p(m, x), d$choice[i, 1:t], d$win[i, 1:t], d$loss[i, 1:t])[t]
      }
    }
    list(who = who, lp = rowSums(lp))
  }
  run_all(tasks, one, "forward predictions")
}

if (step == "fake") {
  # One made-up player per person of the build sample, from the fold-1 parameters of habit or of a rival (no habit); each
  # outcome is drawn from those that people in the same study got on that deck (as script 66e did for R1 to R3)
  real <- few(people_of("replication438"))
  for (r in c("habit", rivals)) {
    f <- sprintf("%s/fake_%s/players.rds", root, r)
    if (file.exists(f)) next
    set.seed(1150 + match(r, c("habit", rivals)))
    par <- readRDS(fold_file("replication438", r, 1))$par
    m <- mods[[r]]
    d <- real
    for (i in seq_len(nrow(d$choice))) {
      same <- real$study == real$study[i]
      pool <- lapply(1:4, function(j) { q <- which(real$choice == j & same); cbind(real$win[q], real$loss[q]) })
      for (t in 1:100) {
        pr <- exp(sapply(1:4, function(j) { c2 <- c(d$choice[i, seq_len(t - 1)], j)
          lp_of(m, par[i, ], c2, c(d$win[i, seq_len(t - 1)], 0), c(d$loss[i, seq_len(t - 1)], 0))[t] }))
        j <- sample(1:4, 1, prob = pr)
        o <- pool[[j]][sample.int(nrow(pool[[j]]), 1), ]
        d$choice[i, t] <- j; d$win[i, t] <- o[1]; d$loss[i, t] <- o[2]
      }
    }
    dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
    saveRDS(d, f)
  }
  tasks <- rbind(expand.grid(fold = folds, model = c("nova", "habit", rivals), set = "fake_habit", stringsAsFactors = FALSE),
                 do.call(rbind, lapply(rivals, function(r) expand.grid(fold = folds, model = c("nova", "habit", r, paste0(r, "_habit")),
                                                                       set = paste0("fake_", r), stringsAsFactors = FALSE))))
  tasks$file <- mapply(fold_file, tasks$set, tasks$model, tasks$fold)
  run_all(tasks, function(k) {
    st <- head(start_of("replication438", k$fold), if (quick) 14 else 1e6)
    fit_fold(mods[[k$model]], readRDS(sprintf("%s/%s/players.rds", root, k$set)), st, k$fold)
  }, "fits to made-up players")
}

if (step == "score") {
  total <- function(set, model) {
    if (model == "nova" && set %in% samples) {
      x <- lapply(folds, function(f) { a <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", set, f))$fit
        a$heldout_ll[order(a$subj)] })
      x <- Reduce(`+`, x)
      return(if (quick) head(x, 14) else x)
    }
    Reduce(`+`, lapply(folds, function(f) readRDS(fold_file(set, model, f))$held))
  }
  forward <- function(set, model) {
    fs <- Sys.glob(sprintf("%s/forward_%s/%s_part*.rds", root, set, model))
    x <- lapply(fs, readRDS)
    unlist(lapply(x, `[[`, "lp"))[order(unlist(lapply(x, `[[`, "who")))]
  }
  z_of <- function(x) { se <- sd(x) * sqrt(length(x)); c(sum(x), se, sum(x) / se, sum(x > 0), length(x)) }
  show <- function(label, x) {                             # x: a list of per-person differences, one per sample
    r <- lapply(x, z_of)
    for (s in names(r)) cat(sprintf("    %-16s %+8.1f  SE %6.1f  z %6.2f  better for %3d of %3d\n", s, r[[s]][1], r[[s]][2], r[[s]][3], r[[s]][4], r[[s]][5]))
    a <- sum(sapply(r, `[`, 1)); b <- sqrt(sum(sapply(r, `[`, 2)^2))
    if (length(r) > 1) cat(sprintf("    %-16s %+8.1f  SE %6.1f  z %6.2f   %s\n", "together", a, b, a / b, label))
    a / b
  }
  cat("Paper 3, exploratory: habit against four rivals (scripts/115_paper3_rivals.R)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n\n")
  weight <- function(k) sapply(samples, function(s) to_p(mods[[k]], rowMeans(sapply(folds, function(f) readRDS(fold_file(s, k, f))$mu)))[9])
  verdict <- NULL
  for (way in c("held out", "forward")) {
    sets <- if (way == "held out") samples else c("replication438", "horstmann")
    get <- if (way == "held out") total else forward
    M <- lapply(setNames(sets, sets), function(s) sapply(setdiff(names(mods), if (way == "forward") "nova"), function(k) get(s, k)))
    d <- function(a, b) lapply(M, function(x) x[, a] - x[, b])
    cat("================================================", if (way == "held out") "HELD OUT (ten folds; three samples)" else
      "FORWARD (each choice from the earlier ones only; the pool's two samples)", "\n")
    if (way == "held out") {
      cat("\nEach addition to NOVA, alone, against NOVA:\n")
      for (k in c("habit", rivals)) { cat("  ", k, "- NOVA\n"); show("", d(k, "nova")) }
      if (!quick) {
        old <- lapply(sets, function(s) Reduce(`+`, lapply(folds, function(f) {
          a <- readRDS(sprintf("output/pooled/cv/%s/nova_habit_fold%02d.rds", s, f))$fit
          a$heldout_ll[order(a$subj)] })))
        cat(sprintf("  check: NOVA + habit fit again against script 66b's fits, difference in the total: %s\n",
                              paste(sprintf("%+.2f", mapply(function(s, o) sum(M[[s]][, "habit"]) - sum(o), sets, old)), collapse = ", ")))
      }
    }
    for (r in rivals) {
      b <- paste0(r, "_habit")
      cat("\nRival:", r, "\n   rule 1, alone against alone: habit -", r, "\n")
      z1 <- show("", d("habit", r))
      cat("   rule 2, beside it:", r, "+ habit -", r, "\n")
      z2 <- show("", d(b, r))
      cat("   what the rival adds to habit:", r, "+ habit - habit\n")
      z3 <- show("", d(b, "habit"))
      verdict <- rbind(verdict, data.frame(way = way, rival = r, z_alone = z1, alone = if (z1 > 1.645) "habit better" else if (z1 < -1.645)
        "rival better" else "cannot tell", z_beside = z2, habit_weight_above_0 = all(weight(b) > 0), z_rival_adds = z3))
    }
    cat("\n")
  }
  cat("================================================ THE WEIGHTS (group means over the folds)\n")
  for (s in samples) for (k in setdiff(names(mods), "nova")) {
    m <- mods[[k]]
    g <- sapply(folds, function(f) to_p(m, readRDS(fold_file(s, k, f))$mu))[-(1:8), , drop = FALSE]
    cat(sprintf("  %-15s %-14s %s\n", s, k, paste(sprintf("%s %.2f (%.2f to %.2f)", m$extras, rowMeans(g), apply(g, 1, min), apply(g, 1, max)), collapse = ", ")))
  }
  if (all(file.exists(sprintf("%s/fake_%s/players.rds", root, c("habit", rivals))))) {
    cat("\n================================================ MADE-UP PLAYERS (rule 3; held out)\n")
    one <- function(label, x, pass = NULL) { a <- z_of(x)
      cat(sprintf("    %-44s %+8.1f  SE %6.1f  z %6.2f  %s\n", label, a[1], a[2], a[3], if (is.null(pass)) "" else if (pass(a[3])) "PASS" else "FAILS")) }
    for (r in rivals) {
      s <- paste0("fake_", r)
      cat("  players from", r, "(no habit)\n")
      one(paste0(r, " + habit - ", r, " (must not win)"), total(s, paste0(r, "_habit")) - total(s, r), function(z) z <= 1.645)
      one(paste0("habit - ", r, " (must not win)"), total(s, "habit") - total(s, r), function(z) z <= 1.645)
      one("habit - NOVA (does the rival pass for habit?)", total(s, "habit") - total(s, "nova"))
      g <- to_p(mods[[paste0(r, "_habit")]], rowMeans(sapply(folds, function(f) readRDS(fold_file(s, paste0(r, "_habit"), f))$mu)))[9]
      cat(sprintf("    habit's group weight beside %s: %.2f\n", r, g))
    }
    cat("  players from habit\n")
    one("habit - NOVA", total("fake_habit", "habit") - total("fake_habit", "nova"))
    for (r in rivals) one(paste0("habit - ", r, " (should win)"), total("fake_habit", "habit") - total("fake_habit", r), function(z) z > 1.645)
  }
  cat("\n================================================ IN SHORT (z over all samples together)\n")
  options(width = 160)
  print(verdict, digits = 3, row.names = FALSE)
}
