# Paper 3: scores the changes to NOVA (scripts 66, 66b) on held-out choices and applies the choice rule set before
# fitting (notes/paper3_notes.md, "Fitting the candidates"):
#   - a variant helps if it beats NOVA with a group prior (script 54's fits, used in N1) on held-out choices, z > 1.645;
#   - if both single variants help, the combination is chosen only if it also beats the better single one, z > 1.645;
#   - otherwise the single variant with the larger z is chosen; if neither helps, NOVA is not changed.
# On a test sample (Horstmann; predictions/paper3_habit.md) the chosen model, NOVA + habit, is tested instead: it beats
# NOVA with a group prior on held-out choices, z > 1.645 (one-sided).
# Each comparison: participants' summed held-out log-likelihood under the first model minus the second; the sum,
# SE = sd x sqrt(N), z, and how many participants are better off. Also against NOVA refit by script 66b, and the
# group means of the new parameters in each fold.
# Usage (from the project folder): Rscript scripts/66c_nova_variants_score.R <data> > output/pooled/nova_variants_<data>.txt
data_name <- commandArgs(trailingOnly = TRUE)[1]
models <- c("nova", "nova_refit", "nova_habit", "nova_chase", "nova_both")
read_model <- function(mn) {
  files <- sprintf("output/pooled/cv/%s/%s_fold%02d.rds", data_name, mn, 1:10)
  if (!all(file.exists(files))) return(NULL)
  fits <- lapply(files, readRDS)
  per <- Reduce(`+`, lapply(fits, function(r) { x <- r$fit[order(r$fit$subj), ]; setNames(x$heldout_ll, x$subj) }))
  list(per = per, fits = fits)
}
R <- Filter(Negate(is.null), setNames(lapply(models, read_model), models))
cat("Paper 3, the changes to NOVA,", data_name, format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
cat("models with all ten folds:", paste(names(R), collapse = ", "), "\n")
stopifnot("nova" %in% names(R))
z_test <- function(a, b) {
  stopifnot(identical(names(R[[a]]$per), names(R[[b]]$per)))
  x <- R[[a]]$per - R[[b]]$per
  se <- sd(x) * sqrt(length(x))
  c(sum = sum(x), se = se, z = sum(x) / se, better = sum(x > 0), n = length(x))
}
line <- function(a, b) {
  r <- z_test(a, b)
  cat(sprintf("  %-11s - %-11s %+8.1f  SE %6.1f  z %6.2f  better for %3d of %3d\n", a, b, r[["sum"]], r[["se"]], r[["z"]],
              r[["better"]], r[["n"]]))
  r[["z"]]
}
cat("\nHeld-out log-likelihood (summed over participants):\n")
for (mn in names(R)) cat(sprintf("  %-11s %10.1f   mean probability of the choice made %.4f\n", mn, sum(R[[mn]]$per),
                                 mean(exp(R[[mn]]$per / 99))))
cat("\nAgainst NOVA (script 54's fits):\n")
z <- sapply(setdiff(names(R), "nova"), function(mn) line(mn, "nova"))
if ("nova_refit" %in% names(R)) {
  cat("\nAgainst NOVA refit the same way as the variants (script 66b):\n")
  for (mn in intersect(c("nova_habit", "nova_chase", "nova_both"), names(R))) line(mn, "nova_refit")
}
cat("\nNew parameters: group mean in each fold\n")
for (mn in intersect(c("nova_habit", "nova_chase", "nova_both"), names(R))) {
  extras <- intersect(c("betaH", "betaL"), names(R[[mn]]$fits[[1]]$mu))
  for (e in extras) {
    m <- R[[mn]]$fits[[1]]
    gm <- sapply(R[[mn]]$fits, function(r) -10 + 20 * plogis(r$mu[[e]]))
    cat(sprintf("  %-11s %s: %s\n", mn, e, paste(sprintf("%.2f", gm), collapse = " ")))
  }
}

cat("\nRounds of each group-prior fit, folds 1-10 (stops when the largest change is below 0.01, or at 30 rounds):\n")
for (mn in names(R)) cat(sprintf("  %-11s %s\n", mn, paste(sapply(R[[mn]]$fits, function(r)
  if (is.null(r$rounds)) "?" else if (r$rounds >= 30 && isTRUE(r$last_change >= 0.01)) "30*" else r$rounds), collapse = " ")))
cat("  (30* = stopped at the limit before settling)\n")

if (data_name != "replication438") {
  cat("\nThe test (predictions/paper3_habit.md):\n")
  if ("nova_habit" %in% names(R)) {
    cat(sprintf("  NOVA + habit beats NOVA (script 54's fits), z > 1.645: %s (z %.2f)\n",
                if (z[["nova_habit"]] > 1.645) "MET" else "NOT MET", z[["nova_habit"]]))
  } else cat("  not yet: NOVA + habit needs all ten folds\n")
  quit(save = "no")
}
cat("\nThe choice rule:\n")
if (all(c("nova_habit", "nova_chase") %in% names(R))) {
  helps <- z[c("nova_habit", "nova_chase")] > 1.645
  cat(sprintf("  habit helps: %s (z %.2f); loss chaser helps: %s (z %.2f)\n", helps[1], z["nova_habit"], helps[2], z["nova_chase"]))
  best_single <- names(which.max(z[c("nova_habit", "nova_chase")]))
  chosen <- if (!any(helps)) "none: NOVA is not changed" else best_single
  if (all(helps) && "nova_both" %in% names(R)) {
    cat("  both help, so the combination is considered:\n")
    zb <- line("nova_both", best_single)
    if (zb > 1.645) chosen <- "nova_both"
  }
  cat("  CHOSEN:", chosen, "\n")
} else cat("  not yet: both single variants need all ten folds\n")
