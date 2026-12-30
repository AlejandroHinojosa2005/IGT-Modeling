# Paper 3: every result that rests on NOVA with a new term, once more, from the corrected fits. Set December 29, 2026.
#
# Script 127 found that the fits with a new term (scripts 66b, 66e and 68b) started from a spread that was too narrow, and fit them again from
# the whole group prior. But many other results read the old fits: the forward predictions, the mixes, the simulated players, the figures. This
# script makes all of them again, so that the paper can give one set of numbers.
#
# How: it builds a second view of the project (output/paper3_corrected/view). The view holds links to the project's files, except for habit's old
# fits and what was made from them. In their place stand script 127's fits, written in script 66b's file format. The old scripts then run inside the
# view, unchanged. Nothing outside output/paper3_corrected and output/pooled/swap_fair is written: the registered files stay as they are, and the
# last step checks that.
#
# Decided before this script was run (December 29, 2026, 16:46), whatever comes out:
#   - The paper gives the numbers made here. One sentence in the main text says that the first fits started too narrow, and one table in the appendix gives
#     every registered result beside its corrected one.
#   - The made-up players of R1 to R3 are made again, because the registered plan makes them "from the build sample's fits", and those fits have changed.
#     (Players without habit come from NOVA's fits, which have not changed, so they must come out the same; checked.) The registered players, fit from
#     the right start, are in output/pooled/paper3_fair_start.txt, section 4. The appendix gives both.
#   - A test keeps its bar. Where a verdict changes, the appendix says so.
#
# Usage (from the project folder): Rscript scripts/134_paper3_corrected.R <step> [cores=16]
#   steps, in order: view, players, forward, perseverance, score; or "all"
# A stopped run goes on where it was. Results: output/paper3_corrected/*.txt, with the names that the old scripts' results have.
args134 <- commandArgs(trailingOnly = TRUE)
steps134 <- c("view", "players", "forward", "perseverance", "score")
stopifnot(args134[1] %in% c(steps134, "all"))
now <- if (args134[1] == "all") steps134 else args134[1]
cores134 <- as.integer(sub("cores=", "", c(grep("^cores=", args134, value = TRUE), "cores=16")[1]))
top <- "output/paper3_corrected"
view <- file.path(top, "view")

# Script 127's functions (its data, models, C code and fit), without its steps
src <- readLines("scripts/127_paper3_fair_start.R")
src <- src[1:(grep("^# -+ steps", src) - 1)]
commandArgs <- function(...) c("score", paste0("cores=", cores134))
eval(parse(text = src))
rm(commandArgs)
stopifnot(!quick, root == "output/pooled/fair", length(folds) == 10)

old_name <- c(habit = "nova_habit", refit = "nova_refit", chase = "nova_chase", both = "nova_both", kernel = "nova_kernel", pingpong = "nova_pingpong")
corrected <- "^nova_(habit|refit|chase|both|kernel|pingpong)_fold"            # the files that the corrected fits replace
from_view <- function(p) file.path(view, p)

# ------------------------------------------------------------------------------------------------------------------ script 127's fit in script 66b's format
as_66b <- function(r, model, d, subj, f) {
  m <- mods[[model]]
  test <- test_trials(f)
  LP <- t(sapply(seq_along(subj), function(i) lp_of(m, r$par[i, ], d$choice[i, ], d$win[i, ], d$loss[i, ])))
  held <- LP[, test, drop = FALSE]
  stopifnot(length(subj) == nrow(d$choice), max(abs(rowSums(held) - r$held)) < 1e-8)
  dimnames(held) <- list(NULL, test)
  fit <- data.frame(subj = subj, r$par, train_nll = -rowSums(LP[, -test, drop = FALSE]), heldout_ll = rowSums(held), conv = NA_integer_)
  stopifnot(identical(names(fit)[seq_along(m$names) + 1], m$names))
  list(fit = fit, heldout_lp = held, mu = r$mu, sigma = sqrt(r$sig2), rounds = r$rounds, last_change = r$last_change)
}
save_whole <- function(x, file) {                          # so that a stopped run leaves no half file
  dir.create(dirname(file), recursive = TRUE, showWarnings = FALSE)
  saveRDS(x, paste0(file, ".part")); file.rename(paste0(file, ".part"), file)
}
in_view <- function(set, model, f) from_view(sprintf("output/pooled/cv/%s/%s_fold%02d.rds", set, old_name[[model]], f))
link <- function(p) {                                      # a link in the view to the project's own file or folder p, relative, so that it holds from any mount
  to <- from_view(p)
  if (file.exists(to)) return(invisible())
  if (!file.exists(p)) stop("missing: ", p)
  dir.create(dirname(to), recursive = TRUE, showWarnings = FALSE)
  up <- paste(rep("..", 3 + length(strsplit(p, "/")[[1]]) - 1), collapse = "/")
  if (!file.symlink(file.path(up, p), to) || !file.exists(to)) stop("no link: ", to)
}
link_all <- function(dir, but = "^$") for (f in setdiff(list.files(dir, no.. = TRUE), grep(but, list.files(dir), value = TRUE))) link(file.path(dir, f))
guarded <- c("output/pooled/cv", "output/pooled/fair", "output/pooled/rivals_fair", "output/forward", "output/outside", "output/sim", "output/rnn/read", "output/figures/paper3")
guard <- function() {
  f <- c(list.files(guarded[dir.exists(guarded)], recursive = TRUE, full.names = TRUE), list.files("output/pooled", "\\.(txt|rds)$", full.names = TRUE))
  tools::md5sum(sort(f))
}

# What each old script is run with, and where its result goes in the view. Wave 2 reads the results of wave 1.
python <- Sys.getenv("P3_PYTHON", path.expand("~/.venvs/p4/bin/python"))
R <- file.path(R.home("bin"), "Rscript")
centaur <- "centaur/centaur70b_scores.csv"
task <- function(wave, out, cmd, ...) list(wave = wave, out = out, cmd = cmd, args = c(...))
tasks <- list(
  task(1, "output/forward/log57b_horstmann_prior-replication438_habit.txt", R, "scripts/57b_forward_compare.R", "horstmann", "prior=replication438", "habit"),
  task(1, "output/forward/log57b_replication438_habit.txt", R, "scripts/57b_forward_compare.R", "replication438", "habit"),
  task(1, "output/forward/log57b_horstmann_prior-replication438_habit_centaur.txt", R, "scripts/57b_forward_compare.R", "horstmann", centaur, "prior=replication438", "habit"),
  task(1, "output/forward/log57b_replication_habit_centaur.txt", R, "scripts/57b_forward_compare.R", "replication", centaur, "habit"),
  task(1, "output/pooled/nova_variants_replication438.txt", R, "scripts/66c_nova_variants_score.R", "replication438"),
  task(1, "output/pooled/nova_variants_horstmann.txt", R, "scripts/66c_nova_variants_score.R", "horstmann"),
  task(1, "output/pooled/habit_vs_chaser_replication438.txt", R, "scripts/66d_habit_vs_chaser.R", "replication438"),
  task(1, "output/pooled/habit_vs_chaser_horstmann.txt", R, "scripts/66d_habit_vs_chaser.R", "horstmann"),
  task(1, "output/pooled/recovery_checks.txt", R, "scripts/66e_recovery.R", "score"),
  task(1, "output/pooled/habit_stack_horstmann.txt", R, "scripts/66g_habit_stack.R", "horstmann"),
  task(1, "output/pooled/habit_stack_replication438.txt", R, "scripts/66g_habit_stack.R", "replication438"),
  task(1, "output/pooled/flip_within_horstmann.txt", R, "scripts/66h_flip_within.R", "horstmann"),
  task(1, "output/pooled/flip_within_replication438.txt", R, "scripts/66h_flip_within.R", "replication438"),
  task(1, "output/pooled/habit_ppc_replication438.txt", R, "scripts/66i_habit_ppc.R"),
  task(1, "output/pooled/lean_stack_horstmann.txt", R, "scripts/66j_lean_stack.R", "horstmann"),
  task(1, "output/pooled/lean_stack_replication438.txt", R, "scripts/66j_lean_stack.R", "replication438"),
  task(1, "output/outside/ahn2014_results.txt", R, "scripts/67b_outside_score.R"),
  task(1, "output/pooled/pingpong_replication438.txt", R, "scripts/68c_pingpong_score.R", "replication438"),
  task(1, "output/pooled/block_rates.txt", R, "scripts/69_block_rates.R"),
  task(1, "output/figures/paper3/fig3_situations.txt", R, "scripts/70a_paper3_fig3_data.R"),
  task(1, "output/rnn/network_size.txt", python, "rnn/network_size.py"),
  task(1, "output/rnn/read/switch_targets.txt", python, "rnn/switch_targets.py"),
  task(1, "output/rnn/read/edge_teacher.txt", python, "rnn/edge_breakdown.py", "teacher"),
  task(1, "output/rnn/read/edge_students.txt", python, "rnn/edge_breakdown.py", "students"),
  task(1, "output/rnn/read/candidates.txt", python, "rnn/read_candidates.py"),
  task(2, "output/pooled/paper3_defences.txt", python, "scripts/114_paper3_defences.py"),
  task(2, "output/pooled/paper3_perseverance_fair.txt", R, "scripts/135_paper3_perseverance_fair.R", "score"))
made <- c(sapply(tasks, `[[`, "out"), "output/pooled/paper3_perseverance.txt")          # these names must not lead to an old result

run_there <- function(cmd, args, out) {                    # one command in the view; its output becomes a file only if it ends well
  packages <- paste(.libPaths(), collapse = .Platform$path.sep)                         # the project's R packages (renv), which the view does not switch on
  here <- normalizePath(".")
  part <- file.path(here, from_view(paste0(out, ".part")))
  err <- file.path(here, from_view(paste0(out, ".err")))
  dir.create(dirname(part), recursive = TRUE, showWarnings = FALSE)
  setwd(view); on.exit(setwd(here))
  status <- suppressWarnings(system2(cmd, shQuote(args), stdout = part, stderr = err, env = paste0("R_LIBS=", shQuote(packages))))
  if (status != 0) { cat("  FAILED:", basename(cmd), args, "\n   ", tail(readLines(err, warn = FALSE), 4), "\n"); return(FALSE) }
  file.rename(part, sub("\\.part$", "", part)); unlink(err)
  TRUE
}
spread_out <- function(n, one, label) {                    # n tasks over the cores; stops if one failed
  out <- parallel::mclapply(seq_len(n), one, mc.cores = cores, mc.preschedule = FALSE)
  for (x in Filter(function(x) inherits(x, "try-error"), out)) cat("  ", conditionMessage(attr(x, "condition")), "\n")
  ok <- vapply(out, isTRUE, TRUE)
  if (!all(ok)) stop(label, ": ", sum(!ok), " of ", n, " failed; start the script again to go on")
}

forward_parts <- rbind(data.frame(set = "replication", dir = "replication", part = 1:12, parts = 12), data.frame(set = "horstmann", dir = "horstmann_prior-replication438", part = 1:4, parts = 4))
forward_ready <- function() {                              # script 57b compares the people it finds, so everyone must be there first
  f <- from_view(sprintf("output/forward/%s/nova_habit_part%d.rds", forward_parts$dir, forward_parts$part))
  if (!all(file.exists(f))) stop("the forward predictions are not complete: run the step \"forward\" first")
  n <- tapply(sapply(f, function(x) nrow(readRDS(x)$lp)), forward_parts$set, sum)
  stopifnot(n[["horstmann"]] == nrow(load_set("horstmann")$choice), n[["replication"]] == nrow(load_set("replication")$choice))
}

# ------------------------------------------------------------------------------------------------------------------ 1. the view
if ("view" %in% now) {
  dir.create(view, recursive = TRUE, showWarnings = FALSE)
  writeLines("*", file.path(view, ".gitignore"))           # git sees the results, not the view
  if (!file.exists(from_view("guard.rds"))) saveRDS(guard(), from_view("guard.rds"))
  dir.create("output/pooled/swap_fair", recursive = TRUE, showWarnings = FALSE)
  for (p in c("scripts", "rnn", "centaur", "data-raw")) link(p)
  link_all("output", "^(pooled|forward|outside|sim|rnn|figures|paper3_corrected)$")
  link_all("output/figures", "^paper3$")
  link_all("output/rnn", "^(read|network_size\\.txt)$")
  link_all("output/pooled", "^(cv|nova_variants_.*|habit_vs_chaser_.*|recovery_checks.*|habit_stack_.*|flip_within_.*|habit_ppc_.*|lean_stack_.*|pingpong_.*|block_rates.*|paper3_defences.*|paper3_perseverance.*)$")
  for (dir in c("output/rnn/read", "output/figures/paper3", "output/outside"))
    link_all(dir, paste0("^(", paste(gsub(".", "\\.", basename(made), fixed = TRUE), collapse = "|"), "|ahn2014_results\\.rds)$"))
  link_all("output/forward", "^(compare_.*_habit.*|log57b_.*_habit.*|horstmann_prior-replication438|replication)$")
  for (dir in c("output/forward/horstmann_prior-replication438", "output/forward/replication")) link_all(dir, "^nova_habit_part|_quick")
  for (s in list.files("output/pooled/cv")) link_all(file.path("output/pooled/cv", s), if (s == "sim_habit") "." else paste0(corrected, "|_quick"))
  dir.create(from_view("output/sim"), recursive = TRUE, showWarnings = FALSE)
  stopifnot(!file.exists(from_view(made[sapply(made, function(p) Sys.readlink(from_view(p)) != "")])))        # no link has the name of a result

  have <- rbind(expand.grid(f = folds, model = names(old_name), set = "replication438", stringsAsFactors = FALSE),
                expand.grid(f = folds, model = c("habit", "refit"), set = c("horstmann", "ahn2014"), stringsAsFactors = FALSE))
  for (s in unique(have$set)) {
    d <- people_of(s)
    for (k in which(have$set == s)) {
      f <- have$f[k]
      subj <- sort(readRDS(old_file(s, "nova", f))$fit$subj)
      save_whole(as_66b(readRDS(fold_file(s, have$model[k], f)), have$model[k], d, subj, f), in_view(s, have$model[k], f))
    }
    cat(s, ": corrected fits in the view:", sum(have$set == s), "\n")
  }
  cat("THE VIEW IS READY\n")
}

# ------------------------------------------------------------------------------------------------------------------ 2. the made-up players of R1 to R3
if ("players" %in% now) {
  if (!file.exists(from_view("output/sim/made.txt"))) stopifnot(run_there(R, c("scripts/66e_recovery.R", "simulate"), "output/sim/made.txt"))
  cat(readLines(from_view("output/sim/made.txt")), sep = "\n")
  players <- function(s) { d <- readRDS(from_view(sprintf("output/sim/%s.rds", s)))
    list(choice = matrix(as.integer(d$choice), nrow(d$choice)), win = matrix(as.numeric(d$win), nrow(d$win)), loss = matrix(as.numeric(d$loss), nrow(d$loss))) }
  a <- readRDS("output/sim/sim_nova.rds"); b <- readRDS(from_view("output/sim/sim_nova.rds"))
  same <- all(a$choice == b$choice) && all(a$win == b$win) && all(a$loss == b$loss)
  cat("players without habit, against the registered ones:", if (same) "the same choices and outcomes" else "NOT the same", "\n")
  stopifnot(same)

  # NOVA first, as script 66e starts it: everyone at the build sample's group mean, with its group prior. Then habit, from the whole solution.
  nova_to <- function(d, f) {
    b <- readRDS(old_file("replication438", "nova", f))
    mid <- to_p(mods$refit, unname(b$mu[nova_names]))
    from <- list(par = matrix(mid, nrow(d$choice), 8, byrow = TRUE, dimnames = list(NULL, nova_names)), mu = b$mu[nova_names], sd = b$sigma[nova_names])
    fit_fold(mods$refit, d, from, f)
  }
  d0 <- players("sim_nova"); x <- nova_to(d0, 1); y <- readRDS(old_file("sim_nova", "nova", 1))$fit
  cat(sprintf("NOVA fit to them again, fold 1: held-out total %.2f, script 66e's %.2f\n", sum(x$held), sum(y$heldout_ll)))
  stopifnot(abs(sum(x$held) - sum(y$heldout_ll)) < 2)

  d1 <- players("sim_habit"); n <- nrow(d1$choice)
  nova_file <- function(f) from_view(sprintf("output/pooled/cv/sim_habit/nova_fold%02d.rds", f))
  spread_out(10, function(f) {
    if (file.exists(in_view("sim_habit", "habit", f))) return(TRUE)
    v <- nova_to(d1, f)
    h <- fit_fold(mods$habit, d1, list(par = v$par, mu = v$mu, sd = sqrt(v$sig2)), f)
    save_whole(as_66b(v, "refit", d1, 1:n, f), nova_file(f))
    save_whole(as_66b(h, "habit", d1, 1:n, f), in_view("sim_habit", "habit", f))
    TRUE
  }, "fits to the players with habit")
  for (f in folds) save_whole(as_66b(readRDS(fold_file("sim_nova", "habit", f)), "habit", d0, 1:nrow(d0$choice), f), in_view("sim_nova", "habit", f))
  cat("fits to the made-up players: done\n")
}

# ------------------------------------------------------------------------------------------------------------------ 3. forward predictions of NOVA + habit (script 57)
if ("forward" %in% now) {
  todo <- forward_parts
  t0 <- Sys.time()
  spread_out(nrow(todo), function(k) {
    q <- todo[k, ]
    if (file.exists(from_view(sprintf("output/forward/%s/nova_habit_part%d.rds", q$dir, q$part)))) return(TRUE)
    ok <- run_there(R, c("scripts/57_forward_scores.R", q$set, "nova_habit", paste0("part=", q$part), paste0("parts=", q$parts), if (q$set == "horstmann") "prior=replication438"),
                    sprintf("output/forward/%s/nova_habit_part%d.txt", q$dir, q$part))
    cat(sprintf("  forward, %s, part %d of %d (%.1f min so far)\n", q$set, q$part, q$parts, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    ok
  }, "forward predictions")
}

# ------------------------------------------------------------------------------------------------------------------ 4. habit without perseverance (script 118, by script 135)
if ("perseverance" %in% now) {
  forward_ready()
  if (!file.exists(from_view("output/forward/compare_replication438_habit.rds")))       # script 118 reads the forward comparisons
    for (k in 1:2) stopifnot(run_there(tasks[[k]]$cmd, tasks[[k]]$args, tasks[[k]]$out))
  for (s in c("check", "fit", "forward", "fake")) {
    stopifnot(run_there(R, c("scripts/135_paper3_perseverance_fair.R", s, paste0("cores=", cores)), sprintf("output/pooled/perseverance_%s.txt", s)))
    cat("perseverance,", s, "\n"); cat(tail(readLines(from_view(sprintf("output/pooled/perseverance_%s.txt", s))), 2), sep = "\n")
  }
}

# ------------------------------------------------------------------------------------------------------------------ 5. the results
if ("score" %in% now) {
  forward_ready()
  cores <- min(cores, 4)                                   # the mixes use every core themselves
  t0 <- Sys.time()
  for (w in 1:2) {
    now_do <- Filter(function(t) t$wave == w && !file.exists(from_view(t$out)), tasks)
    spread_out(length(now_do), function(k) {
      t <- now_do[[k]]
      ok <- run_there(t$cmd, t$args, t$out)
      cat(sprintf("  %-75s %s (%.1f min so far)\n", basename(t$out), if (ok) "done" else "FAILED", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
      ok
    }, paste("results, wave", w))
  }
  keep <- c(sapply(tasks, `[[`, "out"), file.path("output/forward", list.files(from_view("output/forward"), "^compare_.*_habit.*\\.rds$")), "output/outside/ahn2014_results.rds", "output/sim/sim_habit.rds")
  stopifnot(file.copy(from_view(keep), file.path(top, basename(keep)), overwrite = TRUE))
  before <- readRDS(from_view("guard.rds")); after <- guard()
  same <- identical(before[names(before) %in% names(after)], after[names(after) %in% names(before)]) && all(names(before) %in% names(after))
  cat("the project's own results, before and after:", if (same) "unchanged" else "CHANGED", sprintf("(%d files)\n", length(before)))
  stopifnot(same)
  for (f in c("nova_variants_replication438.txt", "nova_variants_horstmann.txt", "recovery_checks.txt")) cat("\n", readLines(file.path(top, f)), sep = "\n")
  cat("\nALL CORRECTED RESULTS ARE IN", top, "\n")
}
