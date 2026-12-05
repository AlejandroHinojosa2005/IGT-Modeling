# Paper 3: scores the Ping Pong candidates (scripts 68, 68b) on held-out choices and applies the choice rule set
# before any fit (notes/paper3_notes.md, "Ping Pong: the plan"):
#   - a candidate helps if it beats NOVA + habit with a group prior (script 66b's fits) on held-out choices, z > 1.645;
#   - if both help, Ping Pong is chosen only if it also beats the choice kernel, z > 1.645; otherwise the choice
#     kernel (the textbook trace: the sign change has to earn its place);
#   - if one helps, it is chosen; if neither helps, NOVA + habit is not changed.
# On test data (after predictions/paper3_pingpong.md is registered), name the chosen model as a second argument: it is
# tested against NOVA + habit on held-out choices, z > 1.645 (one-sided).
# Each comparison: participants' summed held-out log-likelihood under the first model minus the second; the sum,
# SE = sd x sqrt(N), z, and how many participants are better off. Also against NOVA (script 54) and the group means of
# rho and betaT in each fold.
# Usage (from the project folder):
#   Rscript scripts/68c_pingpong_score.R replication438 > output/pooled/pingpong_replication438.txt
#   Rscript scripts/68c_pingpong_score.R ahn2014 <chosen model> > output/pooled/pingpong_ahn2014.txt
args <- commandArgs(trailingOnly = TRUE)
data_name <- args[1]
chosen_model <- if (length(args) > 1) args[2] else NA
models <- c("nova", "nova_habit", "nova_kernel", "nova_pingpong")
read_model <- function(mn) {
  files <- sprintf("output/pooled/cv/%s/%s_fold%02d.rds", data_name, mn, 1:10)
  if (!all(file.exists(files))) return(NULL)
  fits <- lapply(files, readRDS)
  per <- Reduce(`+`, lapply(fits, function(r) { x <- r$fit[order(r$fit$subj), ]; setNames(x$heldout_ll, x$subj) }))
  list(per = per, fits = fits)
}
R <- Filter(Negate(is.null), setNames(lapply(models, read_model), models))
cat("Paper 3, Ping Pong,", data_name, format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
cat("models with all ten folds:", paste(names(R), collapse = ", "), "\n")
stopifnot(all(c("nova", "nova_habit") %in% names(R)))
z_test <- function(a, b) {
  stopifnot(identical(names(R[[a]]$per), names(R[[b]]$per)))
  x <- R[[a]]$per - R[[b]]$per
  se <- sd(x) * sqrt(length(x))
  c(sum = sum(x), se = se, z = sum(x) / se, better = sum(x > 0), n = length(x))
}
line <- function(a, b) {
  r <- z_test(a, b)
  cat(sprintf("  %-13s - %-13s %+8.1f  SE %6.1f  z %6.2f  better for %3d of %3d\n", a, b, r[["sum"]], r[["se"]],
              r[["z"]], r[["better"]], r[["n"]]))
  r[["z"]]
}
cat("\nHeld-out log-likelihood (summed over participants):\n")
for (mn in names(R)) cat(sprintf("  %-13s %10.1f   mean probability of the choice made %.4f\n", mn, sum(R[[mn]]$per),
                                 mean(exp(R[[mn]]$per / 99))))
cand <- intersect(c("nova_kernel", "nova_pingpong"), names(R))
cat("\nAgainst NOVA + habit (script 66b's fits):\n")
z <- sapply(cand, function(mn) line(mn, "nova_habit"))
cat("\nAgainst NOVA (script 54's fits):\n")
for (mn in c("nova_habit", cand)) line(mn, "nova")
if (length(cand) == 2) {
  cat("\nPing Pong against the choice kernel:\n")
  zpk <- line("nova_pingpong", "nova_kernel")
}
cat("\nThe trace's parameters: group mean in each fold\n")
for (mn in cand) for (e in c("rho", "betaT")) {
  lo <- if (e == "rho") 0 else -10
  hi <- if (e == "rho") 1 else 10
  gm <- sapply(R[[mn]]$fits, function(r) lo + (hi - lo) * plogis(r$mu[[e]]))
  cat(sprintf("  %-13s %-5s: %s\n", mn, e, paste(sprintf("%.2f", gm), collapse = " ")))
}
cat("\nRounds of each group-prior fit, folds 1-10 (stops when the largest change is below 0.01, or at 30 rounds):\n")
for (mn in names(R)) cat(sprintf("  %-13s %s\n", mn, paste(sapply(R[[mn]]$fits, function(r)
  if (is.null(r$rounds)) "?" else if (r$rounds >= 30 && isTRUE(r$last_change >= 0.01)) "30*" else r$rounds), collapse = " ")))
cat("  (30* = stopped at the limit before settling)\n")

if (data_name != "replication438") {
  cat("\nThe test (predictions/paper3_pingpong.md):\n")
  if (is.na(chosen_model)) cat("  name the chosen model as the second argument\n") else if (!chosen_model %in% cand)
    cat("  not yet:", chosen_model, "needs all ten folds\n") else
    cat(sprintf("  %s beats NOVA + habit (script 66b's fits), z > 1.645: %s (z %.2f)\n", chosen_model,
                if (z[[chosen_model]] > 1.645) "MET" else "NOT MET", z[[chosen_model]]))
  quit(save = "no")
}
cat("\nThe choice rule:\n")
if (length(cand) == 2) {
  helps <- z > 1.645
  cat(sprintf("  choice kernel helps: %s (z %.2f); Ping Pong helps: %s (z %.2f)\n", helps[["nova_kernel"]],
              z[["nova_kernel"]], helps[["nova_pingpong"]], z[["nova_pingpong"]]))
  chosen <- if (!any(helps)) "none: NOVA + habit is not changed" else if (all(helps))
    (if (zpk > 1.645) "nova_pingpong" else "nova_kernel") else names(which(helps))
  if (all(helps)) cat(sprintf("  both help; Ping Pong beats the kernel by z %.2f (needs > 1.645)\n", zpk))
  cat("  CHOSEN:", chosen, "\n")
} else cat("  not yet: both candidates need all ten folds\n")
