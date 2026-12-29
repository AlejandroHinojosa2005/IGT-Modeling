# Paper 3, exploratory: were the models with a new term held back by where their fits started? Set December 29, 2026, after
# every registered result was in. Alejandro found the problem.
#
# A fit with a group prior estimates how far people spread around the group's mean. That spread has two parts: how far the
# people's own best values lie apart, and how uncertain each value is (v, in @eq-eb-sigma). Script 54, which fit NOVA, ends
# with both parts. Scripts 66b, 66e and 68b, which fit NOVA with a new term, started from script 54's people but computed the
# starting spread from their best values alone, without v. So they started with a spread that was too narrow (for alpha, .45
# instead of .79 in the replication sample), and stopped before it had grown back (.61 for NOVA refit). NOVA itself was not
# held back in this way. Two signs of it: NOVA refit did worse than NOVA (Ahn et al.: -29.9, z = -2.24), and in made-up
# players without habit, NOVA + habit, which contains NOVA, did worse than NOVA (-20.9, z = -2.21).
#
# Here every model starts from the whole solution of the model that it extends: its people, its group means and its spreads.
# Nothing else differs from scripts 66b and 68b: the same folds, people, limits, optimizer, rounds and stopping rule, and a
# new parameter starts at 0 (rho at .5) with a mean of 0 and a standard deviation of 1.
#   refit          NOVA, from script 54's NOVA. It starts where it should end, so it must give NOVA's numbers back
#   habit, chase, both     from script 54's NOVA
#   kernel, pingpong       from habit, as fit here
# Samples: replication438 (all six), horstmann and ahn2014 (refit and habit), and the made-up players of script 66e, with
# habit (sim_habit) and without (sim_nova): habit, from script 66e's NOVA fits.
#
# What is reported, whatever comes out (the registered results stay the registered results; this stands beside them):
#   1. refit - NOVA: near 0 if the start was the problem.
#   2. habit - NOVA in the three samples, beside T1 and T2; and with the starts of script 66b.
#   3. The choices made in the build sample, by the paper's own rules: does habit help, does the loss chaser, do both together
#      beat the better one, does the choice kernel or Ping Pong beat NOVA + habit (z > 1.645 each)?
#      If a rule would have chosen another model, the paper says so.
#   4. The checks R1 to R3 on the made-up players, by their registered bars.
#
# Usage (from the project folder): Rscript scripts/127_paper3_fair_start.R <step> [cores=16] [quick]
#   steps, in order: check, fit, score            (quick: 14 people and 2 folds, for testing; saved apart)
# Every fit is saved as it finishes (output/pooled/fair), so a stopped run goes on where it was.
args <- commandArgs(trailingOnly = TRUE)
step <- args[1]
stopifnot(step %in% c("check", "fit", "score"))
cores <- as.integer(sub("cores=", "", c(grep("^cores=", args, value = TRUE), "cores=16")[1]))
quick <- "quick" %in% args
root <- if (quick) "output/pooled/fair_quick" else "output/pooled/fair"
dir.create(root, recursive = TRUE, showWarnings = FALSE)
folds <- if (quick) 1:2 else 1:10

source("scripts/43_prereg_data.R")
source("scripts/68_pingpong.R")                           # also loads scripts 66, 50 and 43b, and checks them
suppressWarnings(rm(d))
build <- file.path(tempdir(), "fair")
dir.create(build, showWarnings = FALSE)
invisible(file.copy("scripts/127_paper3_fair_start.c", file.path(build, "fair.c"), overwrite = TRUE))
so <- file.path(build, paste0("fair", .Platform$dynlib.ext))
if (system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(so), shQuote(file.path(build, "fair.c"))),
            stdout = FALSE, stderr = FALSE) != 0) stop("the C file did not compile")
dyn.load(so)
sym_lp <- getNativeSymbolInfo("fair_lp")$address
sym_obj <- getNativeSymbolInfo("fair_obj")$address

# ---------------------------------------------------------------------------------------------------------- the models
spec <- function(r, flag, from) list(names = r$names, lo = as.numeric(r$lower), hi = as.numeric(r$upper), lp = r$lp, flag = as.integer(flag), from = from)
mods <- list(refit = spec(nova_variants$nova_refit, c(0, 0, 0), "nova"), habit = spec(nova_variants$nova_habit, c(1, 0, 0), "nova"),
             chase = spec(nova_variants$nova_chase, c(0, 1, 0), "nova"), both = spec(nova_variants$nova_both, c(1, 1, 0), "nova"),
             kernel = spec(pingpong_models$nova_kernel, c(0, 0, 1), "habit"), pingpong = spec(pingpong_models$nova_pingpong, c(0, 0, 2), "habit"))
lp_of <- function(m, p, ch, w, l) .Call(sym_lp, as.numeric(p), as.integer(ch), as.numeric(w), as.numeric(l), m$flag)
to_x <- function(m, p) qlogis(pmin(pmax((p - m$lo) / (m$hi - m$lo), 1e-4), 1 - 1e-4))
to_p <- function(m, x) m$lo + (m$hi - m$lo) * plogis(x)
samples <- c("replication438", "horstmann", "ahn2014")
fakes <- c("sim_habit", "sim_nova")
people_of <- function(name) {
  d <- if (name %in% fakes) readRDS(sprintf("output/sim/%s.rds", name)) else load_kept(name)
  list(choice = matrix(as.integer(d$choice), nrow(d$choice)), win = matrix(as.numeric(d$win), nrow(d$win)),
       loss = matrix(as.numeric(d$loss), nrow(d$loss)))
}
few <- function(d, n = 14) if (quick) lapply(d, function(x) if (is.matrix(x)) x[seq_len(min(n, nrow(x))), , drop = FALSE] else head(x, n)) else d
fold_file <- function(set, model, f) sprintf("%s/%s/%s_fold%02d.rds", root, set, model, f)
old_file <- function(set, model, f) sprintf("output/pooled/cv/%s/%s_fold%02d.rds", set, model, f)          # scripts 54, 66b, 66e, 68b

# The whole solution that a model starts from: people's values, group means and spreads on the unbounded scale, by name
solution <- function(set, model, f) {
  if (model == "nova") {
    r <- readRDS(old_file(set, "nova", f)); r$fit <- r$fit[order(r$fit$subj), ]
    list(par = as.matrix(r$fit[, nova_names]), mu = r$mu[nova_names], sd = r$sigma[nova_names])
  } else { r <- readRDS(fold_file(set, model, f)); list(par = r$par, mu = r$mu, sd = sqrt(r$sig2)) }
}

# ------------------------------------------------------------------------- one fold: script 66b's loop, with the right spread
fit_fold <- function(m, d, from, fold) {
  n <- nrow(d$choice); K <- length(m$lo)
  train <- !(1:100 %in% test_trials(fold))
  shared <- intersect(m$names, colnames(from$par)); new <- setdiff(m$names, shared)
  P <- matrix(0, n, K, dimnames = list(NULL, m$names))
  P[, shared] <- from$par[seq_len(n), shared]
  if ("rho" %in% new) P[, "rho"] <- .5
  X <- t(apply(P, 1, function(p) to_x(m, p)))
  mu <- colMeans(X); mu[match(shared, m$names)] <- from$mu[shared]
  sig2 <- rep(1, K); sig2[match(shared, m$names)] <- from$sd[shared]^2          # the whole spread, v included: the one difference from script 66b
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

run_all <- function(tasks, what) {                         # skips what is saved
  todo <- tasks[!file.exists(tasks$file), , drop = FALSE]
  cat(sprintf("%s: %d of %d still to do\n", what, nrow(todo), nrow(tasks)))
  if (!nrow(todo)) return(invisible())
  t0 <- Sys.time()
  out <- parallel::mclapply(seq_len(nrow(todo)), function(k) {
    q <- todo[k, ]; m <- mods[[q$model]]
    r <- fit_fold(m, few(people_of(q$set)), solution(q$set, m$from, q$fold), q$fold)
    dir.create(dirname(q$file), recursive = TRUE, showWarnings = FALSE)
    saveRDS(r, paste0(q$file, ".part")); file.rename(paste0(q$file, ".part"), q$file)
    cat(sprintf("  %s  (%d rounds; %.1f min so far)\n", q$file, r$rounds, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    TRUE
  }, mc.cores = cores, mc.preschedule = FALSE)
  bad <- !sapply(out, isTRUE)
  if (any(bad)) stop(sum(bad), " fits failed; the first: ", conditionMessage(attr(out[[which(bad)[1]]], "condition")))
}
plan <- function(models, sets) { t <- expand.grid(fold = folds, model = models, set = sets, stringsAsFactors = FALSE); t$file <- mapply(fold_file, t$set, t$model, t$fold); t }

# --------------------------------------------------------------------------------------------------------------- steps
if (step == "check") {
  set.seed(127)
  worst <- 0
  for (k in 1:200) for (m in mods) {
    ch <- sample(1:4, 100, TRUE); w <- sample(c(0, 50, 100), 100, TRUE); l <- -sample(c(0, 0, 50, 250, 1250), 100, TRUE)
    p <- runif(length(m$lo), m$lo, m$hi)
    worst <- max(worst, abs(lp_of(m, p, ch, w, l) - m$lp(p, ch, w, l)))
  }
  cat(sprintf("the C code against scripts 66 and 68, six models, 200 sets of parameters each: largest difference %.1e\n", worst))
  stopifnot(worst < 1e-9)
  f <- folds[1]; a <- solution("horstmann", "nova", f); X <- t(apply(a$par, 1, function(p) to_x(mods$refit, p)))
  cat("Horstmann, fold", f, ": spread of NOVA's parameters, as script 54 ended / from people's best values alone, as script 66b started\n")
  print(round(rbind(whole = a$sd, without_v = apply(X, 2, sd)), 2))
  stopifnot(all(a$sd >= apply(X, 2, sd) - .02))
  cat("THE CHECK PASSED\n")
}

if (step == "fit") {
  run_all(rbind(plan(c("habit", "refit", "chase", "both"), "replication438"), plan(c("habit", "refit"), c("horstmann", "ahn2014")), plan("habit", fakes)), "fits that start from NOVA")
  run_all(plan(c("kernel", "pingpong"), "replication438"), "fits that start from NOVA + habit")
}

if (step == "score") {
  cut <- function(x) if (quick) head(x, 14) else x
  new <- function(set, model) Reduce(`+`, lapply(folds, function(f) readRDS(fold_file(set, model, f))$held))
  old <- function(set, model) cut(Reduce(`+`, lapply(folds, function(f) { a <- readRDS(old_file(set, model, f))$fit; a$heldout_ll[order(a$subj)] })))
  z_of <- function(x) { se <- sd(x) * sqrt(length(x)); list(sum = sum(x), se = se, z = sum(x) / se, better = sum(x > 0), n = length(x)) }
  line <- function(label, x) { r <- z_of(x); cat(sprintf("  %-46s %+8.1f  SE %6.1f  z %6.2f  one-sided p %.4f  better for %3d of %3d\n", label, r$sum, r$se, r$z, pnorm(-r$z), r$better, r$n)); invisible(r) }
  rounds <- function(set, model) paste(sapply(folds, function(f) { r <- readRDS(fold_file(set, model, f)); paste0(r$rounds, if (r$last_change >= .01) "*" else "") }), collapse = " ")
  cat("Paper 3, exploratory: fits that start from the whole group prior (scripts/127_paper3_fair_start.R)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
  cat("Summed difference in held-out log-probability. 'As published': scripts 66b, 66e and 68b, whose starting spread left out v.\n")
  N <- lapply(setNames(nm = samples), function(s) old(s, "nova"))
  cat("\n1. NOVA refit in the same way, against NOVA (it should give NOVA back)\n")
  for (s in samples) { line(paste0(s, ", here"), new(s, "refit") - N[[s]]); line("  as published", old(s, "nova_refit") - N[[s]]) }
  cat("\n2. NOVA + habit against NOVA\n")
  H <- lapply(setNames(nm = samples), function(s) new(s, "habit")); r <- list()
  for (s in samples) { r[[s]] <- line(paste0(s, c(replication438 = " (where habit was chosen)", horstmann = " (T1)", ahn2014 = " (T2)")[[s]]), H[[s]] - N[[s]]); line("  as published", old(s, "nova_habit") - N[[s]]) }
  both <- function(a) { t <- sum(sapply(a, `[[`, "sum")); se <- sqrt(sum(sapply(a, `[[`, "se")^2)); sprintf("%+.1f, SE %.1f, z %.2f, one-sided p %.5f", t, se, t / se, pnorm(-t / se)) }
  cat("  the two test samples together:", both(r[c("horstmann", "ahn2014")]), "\n")
  g <- function(set, model, p) sapply(folds, function(f) { m <- mods[[model]]; x <- readRDS(fold_file(set, model, f))$mu; to_p(m, x)[match(p, m$names)] })
  for (s in samples) cat(sprintf("  group mean of habit's weight, %s: %.2f (%.2f to %.2f over the folds)\n", s, mean(g(s, "habit", "betaH")), min(g(s, "habit", "betaH")), max(g(s, "habit", "betaH"))))
  cat("\n3. The choices in the build sample (replication438), by the paper's rules\n")
  s <- "replication438"; L <- c(list(nova = N[[s]]), lapply(setNames(nm = c("habit", "chase", "both", "kernel", "pingpong")), function(m) new(s, m)))
  h <- line("habit - NOVA", L$habit - L$nova); a <- line("loss chaser - NOVA", L$chase - L$nova); better <- if (h$z >= a$z) "habit" else "chase"
  b <- line(paste0("both - ", c(habit = "habit", chase = "loss chaser")[[better]]), L$both - L[[better]]); helps <- c(habit = h$z, chase = a$z) > 1.645
  cat("  CHOSEN:", if (!any(helps)) "NOVA is kept" else if (all(helps) && b$z > 1.645) "both terms" else c(habit = "NOVA + habit", chase = "NOVA + loss chaser")[[better]], "\n")
  k <- line("choice kernel - NOVA + habit", L$kernel - L$habit); p <- line("Ping Pong - NOVA + habit", L$pingpong - L$habit)
  line("  choice kernel, as published", old(s, "nova_kernel") - old(s, "nova_habit")); line("  Ping Pong, as published", old(s, "nova_pingpong") - old(s, "nova_habit"))
  cat("  THE THIRD IDEA:", if (max(k$z, p$z) > 1.645) paste(if (k$z >= p$z) "the choice kernel" else "Ping Pong", "would have been chosen") else "neither helps, as published", "\n")
  cat("\n4. The checks on made-up players, by their registered bars\n")
  S <- readRDS("output/sim/sim_habit.rds"); r1 <- line("R1, with habit: NOVA + habit - NOVA", new("sim_habit", "habit") - old("sim_habit", "nova")); line("  as published", old("sim_habit", "nova_habit") - old("sim_habit", "nova"))
  f1 <- readRDS(fold_file("sim_habit", "habit", 1)); rec <- f1$par[, "betaH"]; m <- mods$habit; gm <- function(mu) to_p(m, mu)[match("betaH", m$names)]
  was <- gm(readRDS(S$parameters_from)$mu[m$names]); is <- gm(f1$mu); rho <- cor(rec, cut(S$true$betaH), method = "spearman")
  cat(sprintf("  R1 %s\n  R2 %s: Spearman %.3f (needs >= .5); group mean %.3f against %.3f (needs within 25%%: %.3f to %.3f)\n", if (r1$z > 1.645) "PASSES" else "FAILS",
              if (rho >= .5 && abs(is - was) <= .25 * abs(was)) "PASSES" else "FAILS", rho, is, was, .75 * was, 1.25 * was))
  r3 <- line("R3, without habit: NOVA + habit - NOVA", new("sim_nova", "habit") - old("sim_nova", "nova")); line("  as published", old("sim_nova", "nova_habit") - old("sim_nova", "nova")); g3 <- gm(readRDS(fold_file("sim_nova", "habit", 1))$mu)
  cat(sprintf("  R3 %s: z %.2f (needs <= 1.645); group mean %.3f (needs within 0.25 of 0)\n", if (r3$z <= 1.645 && abs(g3) <= .25) "PASSES" else "FAILS", r3$z, g3))
  cat("\nRounds of each fit, folds in order (* = stopped at 30 before settling)\n")
  for (q in c(lapply(names(mods), function(m) c(samples[1], m)), lapply(samples[2:3], function(x) c(x, "refit")), lapply(c(samples[2:3], fakes), function(x) c(x, "habit"))))
    cat(sprintf("  %-15s %-9s %s\n", q[1], q[2], rounds(q[1], q[2])))
}
