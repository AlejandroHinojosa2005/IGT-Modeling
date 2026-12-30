# Paper 3: every result that rests on NOVA with a new term, once more, from settled fits. Set December 29, 2026.
# (Changed the same evening, before its first run, after an outside review: settled fits (script 136) in place of script 127's, and the registered made-up players in place of new ones.)
#
# Script 127 found that the fits with a new term (scripts 66b, 66e and 68b) started from a spread that was too narrow, and script 136 fits them again until they have settled. But
# many other results read the old fits: the forward predictions, the mixes, the checks on made-up players, the figures. This script makes all of them again,
# so that the paper can give one set of numbers.
#
# How: it builds a second view of the project (output/paper3_corrected/view_settled). The view holds links to the project's files, except for the old fits of these models and what was
# made from them. In their place stand script 136's settled fits, written in script 66b's file format. The old scripts then run inside the view, unchanged.
# NOVA with a group prior is the settled one there too, so that both sides of every comparison follow the same rule. In the view, "nova_refit" is NOVA settled from the narrow
# start, so a line "nova_refit - nova" shows how far the start still matters. Lines that say "stopped at the limit (30)" count rounds by the old limit; the new one is 400.
# Nothing outside output/paper3_corrected, output/pooled/settled, output/pooled/rivals_settled and output/pooled/swap_settled is written: the registered files stay as they
# are, and the last step checks that.
#
# Decided before this script was run, whatever comes out:
#   - The rules at the top of script 136: what leads, what stands beside it, and what happens if the two starts do not meet.
#   - A test keeps its bar. Where a verdict changes, the paper says so.
#   - R1 to R3 use the registered made-up players, unchanged. Only the fits to them are new.
#   - The networks' registered comparisons with NOVA (N1 to N5) are not made again: they use script 54's NOVA, which did not have the narrow start.
#
# Usage (from the project folder): Rscript scripts/134_paper3_corrected.R <step> [cores=16]
#   steps, in order: settle (script 136), view, forward, rivals (script 137), perseverance (script 135), score; or "all"
# A stopped run goes on where it was. Results: output/paper3_corrected/*.txt, with the names that the old scripts' results have; script 136's own report is settled.txt.
args134 <- commandArgs(trailingOnly = TRUE)
steps134 <- c("settle", "view", "forward", "rivals", "perseverance", "score")
stopifnot(args134[1] %in% c(steps134, "all"))
now <- if (args134[1] == "all") steps134 else args134[1]
cores134 <- as.integer(sub("cores=", "", c(grep("^cores=", args134, value = TRUE), "cores=16")[1]))
top <- "output/paper3_corrected"
view <- file.path(top, "view_settled")

# Script 127's functions (its data, models, C code and fit), without its steps
src <- readLines("scripts/127_paper3_fair_start.R")
src <- src[1:(grep("^# -+ steps", src) - 1)]
commandArgs <- function(...) c("score", paste0("cores=", cores134))
eval(parse(text = src))
rm(commandArgs)
stopifnot(!quick, root == "output/pooled/fair", length(folds) == 10)

for (f in paste0("scripts/", c("134_paper3_corrected.R", "135_paper3_perseverance_fair.R", "136_paper3_settled.R", "137_paper3_rivals_settled.R")))
  if (dir.exists(".git") && (system2("git", c("ls-files", "--error-unmatch", f), stdout = FALSE, stderr = FALSE) != 0 || system2("git", c("diff", "--quiet", "HEAD", "--", f)) != 0)) stop("Commit ", f, " first.")

settled_file <- function(set, model, start, f) sprintf("output/pooled/settled/%s/%s_%s_fold%02d.rds", set, model, start, f)               # script 136
in_place <- data.frame(name = c("nova", "nova_refit", "nova_habit", "nova_chase", "nova_both", "nova_kernel", "nova_pingpong"),           # the name in the view, and the settled fit that stands there
                       model = c("refit", "refit", "habit", "chase", "both", "kernel", "pingpong"), start = c("whole", "narrow", rep("whole", 5)))
from_view <- function(p) file.path(view, p)

# ------------------------------------------------------------------------------------------------------------------ a settled fit in script 66b's format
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
in_view <- function(set, name, f) from_view(sprintf("output/pooled/cv/%s/%s_fold%02d.rds", set, name, f))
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
  task(1, "output/rnn/nova_misses_replication438.txt", R, "scripts/65_nova_misses.R", "replication438"),
  task(1, "output/rnn/nova_misses_horstmann.txt", R, "scripts/65_nova_misses.R", "horstmann"),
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
  task(2, "output/pooled/paper3_perseverance_settled.txt", R, "scripts/135_paper3_perseverance_fair.R", "score"),
  task(2, "output/pooled/paper3_rivals_settled.txt", R, "scripts/137_paper3_rivals_settled.R", "score"))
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

forward_parts <- merge(data.frame(model = c("nova", "nova_habit")), rbind(data.frame(set = "replication", dir = "replication", part = 1:12, parts = 12), data.frame(set = "horstmann", dir = "horstmann_prior-replication438", part = 1:4, parts = 4)))
forward_ready <- function() {                              # script 57b compares the people it finds, so everyone must be there first
  f <- from_view(sprintf("output/forward/%s/%s_part%d.rds", forward_parts$dir, forward_parts$model, forward_parts$part))
  if (!all(file.exists(f))) stop("the forward predictions are not complete: run the step \"forward\" first")
  n <- tapply(sapply(f, function(x) nrow(readRDS(x)$lp)), forward_parts$set, sum) / 2          # two models
  stopifnot(n[["horstmann"]] == nrow(load_set("horstmann")$choice), n[["replication"]] == nrow(load_set("replication")$choice))
}

# ------------------------------------------------------------------------------------------------------------------ 1. the settled fits, and the view
if ("settle" %in% now && system2(R, c("scripts/136_paper3_settled.R", "fit", paste0("cores=", cores))) != 0) stop("script 136 did not end well; start the script again to go on")

if ("view" %in% now) {
  dir.create(view, recursive = TRUE, showWarnings = FALSE)
  writeLines("*", file.path(view, ".gitignore"))           # git sees the results, not the view
  if (!file.exists(from_view("guard.rds"))) saveRDS(guard(), from_view("guard.rds"))
  for (p in c("output/pooled/rivals_settled", "output/pooled/swap_settled")) dir.create(p, recursive = TRUE, showWarnings = FALSE)
  for (p in c("scripts", "rnn", "centaur", "data-raw")) link(p)
  link_all("output", "^(pooled|forward|outside|sim|rnn|figures|paper3_corrected)$")
  link_all("output/figures", "^paper3$")
  link_all("output/rnn", "^(read|network_size\\.txt|real_results\\.rds|nova_misses.*)$")
  link_all("output/pooled", "^(cv|score_(horstmann|replication438)\\.rds|nova_variants_.*|habit_vs_chaser_.*|recovery_checks.*|habit_stack_.*|flip_within_.*|habit_ppc_.*|lean_stack_.*|pingpong_.*|block_rates.*|paper3_defences.*|paper3_perseverance.*)$")
  for (dir in c("output/rnn/read", "output/figures/paper3", "output/outside"))
    link_all(dir, paste0("^(", paste(gsub(".", "\\.", basename(made), fixed = TRUE), collapse = "|"), "|ahn2014_results\\.rds)$"))
  link_all("output/forward", "^(compare_.*_habit.*|log57b_.*_habit.*|horstmann_prior-replication438|replication)$")
  for (dir in c("output/forward/horstmann_prior-replication438", "output/forward/replication")) link_all(dir, "^nova_(habit_)?part|_quick")
  for (s in list.files("output/pooled/cv")) link_all(file.path("output/pooled/cv", s), if (s %in% c(samples, fakes)) "^nova_|_quick" else "_quick")

  have <- rbind(merge(in_place, data.frame(set = "replication438")), merge(in_place[1:3, ], data.frame(set = c("horstmann", "ahn2014"))), merge(in_place[c(1, 3), ], data.frame(set = fakes)))
  nova_lp <- list()                                        # settled NOVA's log-probability of each held-out choice, people x trials
  for (s in unique(have$set)) {
    d <- people_of(s); nova_lp[[s]] <- matrix(NA, nrow(d$choice), 100)
    for (k in which(have$set == s)) for (f in folds) {
      subj <- sort(readRDS(old_file(s, "nova", f))$fit$subj)
      x <- as_66b(readRDS(settled_file(s, have$model[k], have$start[k], f)), have$model[k], d, subj, f)
      save_whole(x, in_view(s, have$name[k], f))
      if (have$name[k] == "nova") nova_lp[[s]][, test_trials(f)] <- x$heldout_lp
    }
    cat(s, ": settled fits in the view:", 10 * sum(have$set == s), "\n")
  }

  # Two saved files hold NOVA's predictions beside others: the settled ones take their place, and nothing else in them changes
  old <- readRDS("output/rnn/real_results.rds"); new <- old
  for (s in c("horstmann", "replication438")) {
    q <- readRDS(sprintf("output/pooled/score_%s.rds", s)); rows <- old$res[[s]]$rows
    stopifnot(nrow(q$pooled) == nrow(rows), identical(as.integer(readRDS(sprintf("output/prereg/stacking_%s.rds", s))$rows$subj), as.integer(rows$subj)))
    lp <- nova_lp[[s]][cbind(rows$subj, rows$trial)]
    stopifnot(!anyNA(lp), max(abs(q$pooled[, "nova"] - old$res[[s]]$P$nova_pooled)) < 1e-9)
    cat(sprintf("%s: settled NOVA - script 54's NOVA, all choices: %+.2f\n", s, sum(lp) - sum(q$pooled[, "nova"])))
    q$pooled[, "nova"] <- lp; save_whole(q, from_view(sprintf("output/pooled/score_%s.rds", s)))
    new$res[[s]]$P$nova_pooled <- lp; new$res[[s]]$per[, "nova_pooled"] <- rowsum(lp, rows$subj)[, 1]
  }
  save_whole(new, from_view("output/rnn/real_results.rds"))

  # The registered made-up players. Script 66e reads their true group mean from the fit that they came from, so that fit goes along under a name of its own
  source_fit <- "output/sim/registered_nova_habit_fold01.rds"
  a <- readRDS("output/sim/sim_habit.rds"); r <- readRDS(a$parameters_from); a$parameters_from <- source_fit
  save_whole(a, from_view("output/sim/sim_habit.rds")); save_whole(r, from_view(source_fit)); save_whole(readRDS("output/sim/sim_nova.rds"), from_view("output/sim/sim_nova.rds"))
  # Script 137 fits NOVA + habit too; script 136's settled fits are used for it, so that the paper has one NOVA + habit
  for (s in samples) for (f in folds) save_whole(readRDS(settled_file(s, "habit", "whole", f)), sprintf("output/pooled/rivals_settled/%s/habit_fold%02d.rds", s, f))
  stopifnot(all(Sys.readlink(from_view(made)) %in% c("", NA)))                          # no result has a name that leads out of the view
  cat("THE VIEW IS READY\n")
}

# ------------------------------------------------------------------------------------------------------------------ 2. forward predictions of NOVA and NOVA + habit (script 57)
if ("forward" %in% now) {
  todo <- forward_parts
  t0 <- Sys.time()
  spread_out(nrow(todo), function(k) {
    q <- todo[k, ]
    if (file.exists(from_view(sprintf("output/forward/%s/nova_habit_part%d.rds", q$dir, q$part)))) return(TRUE)
    ok <- run_there(R, c("scripts/57_forward_scores.R", q$set, q$model, paste0("part=", q$part), paste0("parts=", q$parts), if (q$set == "horstmann") "prior=replication438"),
                    sprintf("output/forward/%s/%s_part%d.txt", q$dir, q$model, q$part))
    cat(sprintf("  forward, %s, %s, part %d of %d (%.1f min so far)\n", q$model, q$set, q$part, q$parts, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    ok
  }, "forward predictions")
}

# ------------------------------------------------------------------------------------------------------------------ 3. habit's four rivals (script 115, by script 137)
if ("rivals" %in% now) for (s in c("fit", "forward", "fake")) {
  stopifnot(run_there(R, c("scripts/137_paper3_rivals_settled.R", s, paste0("cores=", cores)), sprintf("output/pooled/rivals_%s.txt", s)))
  cat("rivals,", s, "\n"); cat(tail(readLines(from_view(sprintf("output/pooled/rivals_%s.txt", s))), 1), sep = "\n")
}

# ------------------------------------------------------------------------------------------------------------------ 4. habit without perseverance (script 118, by script 135)
if ("perseverance" %in% now) {
  forward_ready()
  for (t in Filter(function(t) grepl("log57b_.*_habit\\.txt$", t$out) && !file.exists(from_view(t$out)), tasks)) stopifnot(run_there(t$cmd, t$args, t$out))          # script 118 reads the forward comparisons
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
  keep <- c(sapply(tasks, `[[`, "out"), file.path("output/forward", list.files(from_view("output/forward"), "^compare_.*_habit.*\\.rds$")), "output/outside/ahn2014_results.rds")
  stopifnot(file.copy(from_view(keep), file.path(top, basename(keep)), overwrite = TRUE))
  before <- readRDS(from_view("guard.rds")); after <- guard()
  same <- identical(before[names(before) %in% names(after)], after[names(after) %in% names(before)]) && all(names(before) %in% names(after))
  cat("the project's own results, before and after:", if (same) "unchanged" else "CHANGED", sprintf("(%d files)\n", length(before)))
  stopifnot(same)
  for (f in c("nova_variants_replication438.txt", "nova_variants_horstmann.txt", "recovery_checks.txt")) cat("\n", readLines(file.path(top, f)), sep = "\n")
  cat("\nALL RESULTS FROM THE SETTLED FITS ARE IN", top, "\n")
}
