# Paper 3, exploratory: NOVA and every model with a new term, fit until the fits have settled. Set December 29, 2026, after script 127's results were in and before
# any settled fit was made. (Changed the same evening, before its first run, after an outside review: the settled fits are now the paper's numbers, not a check.)
#
# The fits with a new term had two faults that worked together. They started from a spread that was too narrow (script 127), and they stopped after a round that changed no
# group value by .01 or more, or after 30 rounds. A narrow spread grows back slowly, in steps smaller than .01, so the fits stopped on the way. Script 127
# corrected the start but kept the early stop. Its answer can then still depend on the start, and the start is my choice. A fit that has settled does not remember its start.
#
# Here a fit goes on until a round changes no group mean or spread by .001 or more (at most 400 rounds). Every model is fit from two starts:
#   whole    script 127's start: people, group means and spreads as script 54's NOVA ended
#   narrow   script 66b's start: the same people, but means and spreads of their best values alone
# NOVA too, because its own fits (script 54) also stopped at .01, and a fair comparison gives both models the same rule.
#   refit (NOVA), habit, chase, both      replication438; refit and habit also in horstmann and ahn2014
#   kernel, pingpong                      replication438, from the settled habit fit of the same start
#   refit, habit                          script 66e's registered made-up players (whole start only)
#
# The rules, set before the run:
#   1. Two starts MEET in a comparison if its total from one start is less than a tenth of its standard error away from its total from the other.
#   2. If they meet, the paper leads with the settled fits (whole start). If they do not meet in a comparison, the paper gives both, and leads with the one that is worse for habit.
#   3. The registered results stand beside them: T1, T2, T1b and R1 to R3 in the main text, all of them in an appendix table, with script 127's fits (right start, early stop) as the step between.
#   4. R1 to R3 use the registered made-up players, unchanged. Only the fits to them are new. (Their group mean of habit's weight, 1.38, is near what script 127 found in people, 1.35.)
#   5. The networks' registered comparisons with NOVA (N1 to N5) keep script 54's NOVA. Section 5 says how far settled NOVA is from it.
#   6. The choices in the build sample are made again by the paper's own rules. If a rule would have chosen another model, the paper says so.
#
# Usage (from the project folder): Rscript scripts/136_paper3_settled.R <step> [cores=16]          steps, in order: fit, score
# Every fit is saved as it finishes (output/pooled/settled), so a stopped run goes on where it was. Script 134 runs "fit" first and uses these fits.
args136 <- commandArgs(trailingOnly = TRUE)
stopifnot(args136[1] %in% c("fit", "score"))
change <- function(src, old, new) { k <- which(grepl(old, src, fixed = TRUE)); if (length(k) != 1) stop("script 127 has changed: ", old); src[k] <- sub(old, new, src[k], fixed = TRUE); src }
src <- readLines("scripts/127_paper3_fair_start.R")
src <- src[1:(grep("^# -+ steps", src) - 1)]                # script 127's functions, not its steps
src <- change(src, "  for (r in 1:30) {", "  for (r in 1:400) {")
src <- change(src, "    if (change < 0.01) break", "    if (change < 0.001) break")
cores136 <- c(grep("^cores=", args136, value = TRUE), "cores=16")[1]
commandArgs <- function(...) c("score", cores136)
eval(parse(text = src))
rm(commandArgs)
stopifnot(!quick)
settled_file <- function(set, model, start, f) sprintf("output/pooled/settled/%s/%s_%s_fold%02d.rds", set, model, start, f)
start_from <- function(set, model, start, f) {              # the whole solution to start from, or the people alone
  from <- mods[[model]]$from
  a <- if (from == "nova") solution(set, "nova", f) else { r <- readRDS(settled_file(set, from, start, f)); list(par = r$par, mu = r$mu, sd = sqrt(r$sig2)) }
  if (start == "whole") return(a)
  m <- mods[[if (from == "nova") "refit" else from]]
  X <- t(apply(a$par, 1, function(p) to_x(m, p)))
  list(par = a$par, mu = setNames(colMeans(X), m$names), sd = setNames(sqrt(pmax(apply(X, 2, var), 1e-4)), m$names))
}
tasks_of <- function(models, sets, starts) expand.grid(f = folds, start = starts, model = models, set = sets, stringsAsFactors = FALSE)
first_round <- rbind(tasks_of(c("refit", "habit", "chase", "both"), "replication438", c("whole", "narrow")), tasks_of(c("refit", "habit"), c("horstmann", "ahn2014"), c("whole", "narrow")),
                     tasks_of(c("refit", "habit"), fakes, "whole"))
second_round <- tasks_of(c("kernel", "pingpong"), "replication438", c("whole", "narrow"))

if (args136[1] == "fit") for (t in list(first_round, second_round)) {
  t$file <- mapply(settled_file, t$set, t$model, t$start, t$f)
  t <- t[!file.exists(t$file), ]
  cat(nrow(t), "fits to do\n")
  t0 <- Sys.time()
  out <- parallel::mclapply(seq_len(nrow(t)), function(k) {
    q <- t[k, ]
    r <- fit_fold(mods[[q$model]], people_of(q$set), start_from(q$set, q$model, q$start, q$f), q$f)
    dir.create(dirname(q$file), recursive = TRUE, showWarnings = FALSE)
    saveRDS(r, paste0(q$file, ".part")); file.rename(paste0(q$file, ".part"), q$file)
    cat(sprintf("  %s  (%d rounds; %.1f min so far)\n", q$file, r$rounds, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    TRUE
  }, mc.cores = cores, mc.preschedule = FALSE)
  for (x in Filter(function(x) inherits(x, "try-error"), out)) cat("  ", conditionMessage(attr(x, "condition")), "\n")
  if (!all(vapply(out, isTRUE, TRUE))) stop("some fits failed; start the script again to go on")
}

if (args136[1] == "score") {
  get <- function(set, model, start) lapply(folds, function(f) readRDS(settled_file(set, model, start, f)))
  held <- function(set, model, start) Reduce(`+`, lapply(get(set, model, start), `[[`, "held"))
  saved <- function(set, model) Reduce(`+`, lapply(folds, function(f) { a <- readRDS(old_file(set, model, f))$fit; a$heldout_ll[order(a$subj)] }))          # scripts 54, 66b, 66e, 68b
  right <- function(set, model) Reduce(`+`, lapply(folds, function(f) readRDS(fold_file(set, model, f))$held))                                                # script 127
  num <- function(x) { se <- sd(x) * sqrt(length(x)); c(sum = sum(x), se = se, z = sum(x) / se) }
  line <- function(label, x) { r <- num(x)
    cat(sprintf("  %-46s %+8.1f  SE %6.1f  z %6.2f  one-sided p %.4f  better for %3d of %3d\n", label, r[["sum"]], r[["se"]], r[["z"]], pnorm(-r[["z"]]), sum(x > 0), length(x))); invisible(r) }
  verdicts <- NULL
  meet <- function(what, whole, narrow) { a <- num(whole); b <- num(narrow); gap <- abs(a[["sum"]] - b[["sum"]]); ok <- gap < a[["se"]] / 10
    verdicts <<- rbind(verdicts, data.frame(comparison = what, whole = round(a[["sum"]], 1), narrow = round(b[["sum"]], 1), z_whole = round(a[["z"]], 2), z_narrow = round(b[["z"]], 2), tenth_of_SE = round(a[["se"]] / 10, 1), starts = if (ok) "MEET" else "DO NOT MEET")) }
  cat("Paper 3, exploratory: fits that have settled (scripts/136_paper3_settled.R)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
  cat("Held-out log-probability, summed. Settled: a round moves no group mean or spread by .001. registered: scripts 66b, 66e, 68b. right start: script 127.\n")

  cat("\n1. Did the fits settle, and do the two starts end in the same place?\n")
  for (k in seq_len(nrow(u <- unique(rbind(first_round, second_round)[c("set", "model")])))) {
    s <- u$set[k]; m <- u$model[k]; a <- get(s, m, "whole"); two <- !(s %in% fakes); b <- if (two) get(s, m, "narrow")
    cat(sprintf("  %-15s %-9s rounds %3d to %3d; not settled %d of %d%s\n", s, if (m == "refit") "NOVA" else m, min(sapply(c(a, b), `[[`, "rounds")), max(sapply(c(a, b), `[[`, "rounds")),
                sum(sapply(c(a, b), `[[`, "last_change") >= .001), length(c(a, b)),
                if (two) sprintf("; totals %.1f and %.1f; largest gap in a mean %.2f, in a spread %.2f", sum(held(s, m, "whole")), sum(held(s, m, "narrow")),
                                 max(mapply(function(x, y) max(abs(x$mu - y$mu)), a, b)), max(mapply(function(x, y) max(abs(sqrt(x$sig2) - sqrt(y$sig2))), a, b))) else ""))
  }

  three <- function(label, s, a, b, old_a, old_b = "nova") {  # one comparison: registered, right start, settled from both starts
    cat(" ", label, "\n", sep = "")
    line("registered", saved(s, old_a) - saved(s, old_b))
    line("right start, early stop", right(s, a) - (if (b == "refit") saved(s, "nova") else right(s, b)))
    w <- held(s, a, "whole") - held(s, b, "whole"); n <- held(s, a, "narrow") - held(s, b, "narrow")
    line("SETTLED", w); line("settled, from the narrow start", n); meet(label, w, n); w
  }
  cat("\n2. NOVA + habit against NOVA\n"); H <- list()
  for (s in samples) H[[s]] <- three(paste0("habit - NOVA, ", s, c(replication438 = " (where habit was chosen)", horstmann = " (T1)", ahn2014 = " (T2)")[[s]]), s, "habit", "refit", "nova_habit")
  a <- num(H$horstmann); b <- num(H$ahn2014); t <- a[["sum"]] + b[["sum"]]; se <- sqrt(a[["se"]]^2 + b[["se"]]^2)
  cat(sprintf("  the two test samples together, settled: %+.1f, SE %.1f, z %.2f, one-sided p %.5f\n", t, se, t / se, pnorm(-t / se)))

  cat("\n3. The choices in the build sample (replication438), by the paper's rules (z > 1.645)\n")
  zc <- num(three("loss chaser - NOVA", "replication438", "chase", "refit", "nova_chase"))[["z"]]
  zb <- num(three("both - habit", "replication438", "both", "habit", "nova_both", "nova_habit"))[["z"]]
  zk <- num(three("choice kernel - habit", "replication438", "kernel", "habit", "nova_kernel", "nova_habit"))[["z"]]
  zp <- num(three("Ping Pong - habit", "replication438", "pingpong", "habit", "nova_pingpong", "nova_habit"))[["z"]]
  zh <- num(H$replication438)[["z"]]
  chosen <- if (zh <= 1.645 && zc <= 1.645) "NOVA is not changed" else if (zh > 1.645 && zc > 1.645 && zb > 1.645) "NOVA + both" else if (zh >= zc) "NOVA + habit" else "NOVA + loss chaser"
  cat("  CHOSEN:", chosen, "\n  THE THIRD IDEA:", if (zk <= 1.645 && zp <= 1.645) "neither the kernel nor Ping Pong improves on habit" else "one of them improves on habit", "\n")

  cat("\n4. R1 to R3: the registered made-up players, by their registered bars\n")
  true <- readRDS("output/sim/sim_habit.rds"); src_fit <- readRDS(true$parameters_from)
  gm <- function(r) unname(to_p(mods$habit, r$mu[mods$habit$names])[9])
  r1 <- held("sim_habit", "habit", "whole") - held("sim_habit", "refit", "whole"); r3 <- held("sim_nova", "habit", "whole") - held("sim_nova", "refit", "whole")
  line("R1, with habit: registered", saved("sim_habit", "nova_habit") - saved("sim_habit", "nova")); line("  right start, early stop", right("sim_habit", "habit") - saved("sim_habit", "nova")); z1 <- line("  SETTLED", r1)[["z"]]
  cat("  R1", if (z1 > 1.645) "PASSES" else "FAILS", "\n")
  h1 <- readRDS(settled_file("sim_habit", "habit", "whole", 1)); rho <- cor(h1$par[, "betaH"], true$true$betaH, method = "spearman"); want <- gm(src_fit); is <- gm(h1)
  cat(sprintf("  R2 %s: Spearman %.3f (needs >= .5); group mean %.3f against %.3f (needs within 25%%: %.3f to %.3f)\n", if (rho >= .5 && abs(is - want) <= .25 * abs(want)) "PASSES" else "FAILS", rho, is, want, .75 * want, 1.25 * want))
  line("R3, without habit: registered", saved("sim_nova", "nova_habit") - saved("sim_nova", "nova")); line("  right start, early stop", right("sim_nova", "habit") - saved("sim_nova", "nova")); z3 <- line("  SETTLED", r3)[["z"]]
  g3 <- gm(readRDS(settled_file("sim_nova", "habit", "whole", 1)))
  cat(sprintf("  R3 %s: z %.2f (needs <= 1.645); group mean %.3f (needs within 0.25 of 0)\n", if (z3 <= 1.645 && abs(g3) <= .25) "PASSES" else "FAILS", z3, g3))

  cat("\n5. Settled NOVA against script 54's NOVA, which the networks' registered comparisons use\n")
  for (s in samples) line(s, held(s, "refit", "whole") - saved(s, "nova"))

  cat("\n6. The group: mean, and spread on the unbounded scale (averages over the folds)\n")
  for (s in samples) for (m in c("refit", "habit")) {
    old <- lapply(folds, function(f) readRDS(old_file(s, c(refit = "nova_refit", habit = "nova_habit")[[m]], f))); q <- mods[[m]]; w <- get(s, m, "whole"); r <- lapply(folds, function(f) readRDS(fold_file(s, m, f)))
    tab <- rbind(`mean, registered` = rowMeans(sapply(old, function(x) to_p(q, x$mu[q$names]))), `mean, right start` = rowMeans(sapply(r, function(x) to_p(q, x$mu[q$names]))), `mean, SETTLED` = rowMeans(sapply(w, function(x) to_p(q, x$mu[q$names]))),
                 `spread, registered` = rowMeans(sapply(old, function(x) x$sigma[q$names])), `spread, right start` = rowMeans(sapply(r, function(x) sqrt(x$sig2[q$names]))), `spread, SETTLED` = rowMeans(sapply(w, function(x) sqrt(x$sig2[q$names]))))
    colnames(tab) <- q$names; cat("\n ", s, c(refit = "NOVA, fit again", habit = "NOVA + habit")[[m]], "\n"); print(round(tab, 2))
    if (m == "habit") { g <- sapply(w, gm); cat(sprintf("  group mean of habit's weight, settled: %.2f (%.2f to %.2f over the folds)\n", mean(g), min(g), max(g))) }
  }
  cat("\nRULES 1 AND 2: DO THE STARTS MEET?\n"); options(width = 200); print(verdicts, row.names = FALSE)
  cat(if (all(verdicts$starts == "MEET")) "All meet: the paper leads with the settled fits.\n" else "Not all meet: for those, the paper gives both and leads with the one that is worse for habit.\n")
}
