# Paper 3, data for Figure 3 (described, not tested): where the student networks and habit gain on NOVA, by what
# happened on the trial before (a gain or a loss) and whether the person stayed on that deck or switched.
# Held-out choices (trials 2-100), each predicted by the fold fit that never saw it. For each person, the mean gain
# per choice in each of the four situations; then the mean over people with a 95% interval (mean +/- 1.96 SE), as
# script 60 does for Centaur in paper 2's Figure 7B. A gain includes a net outcome of 0, as there.
# Gains: students - NOVA (output/rnn/real/<data>_heldout.csv; H3DSB's N1 and N4) and NOVA + habit - NOVA (script
# 66b's fits). NOVA: script 54's fits with a group prior, as in N1 and T1. Both use the held-out log-probabilities the
# fits saved; the totals are checked against N1 and T1.
# Usage (from the project folder):
#   mkdir -p output/figures/paper3
#   Rscript scripts/70a_paper3_fig3_data.R > output/figures/paper3/fig3_situations.txt
source("scripts/43_prereg_data.R")
cells <- c("After a gain, stayed", "After a gain, switched", "After a loss, stayed", "After a loss, switched")
test_trials <- function(f) { tt <- seq(f, 100, by = 10); tt[tt != 1] }   # as scripts/43b

# people x trials: the held-out log-probability of the choice made, filled in fold by fold
heldout <- function(data_name, model, kept) {
  out <- matrix(NA, length(kept), 100)
  for (f in 1:10) {
    r <- readRDS(sprintf("output/pooled/cv/%s/%s_fold%02d.rds", data_name, model, f))
    o <- order(r$fit$subj)
    stopifnot(identical(as.integer(r$fit$subj[o]), as.integer(kept)))
    lp <- r$heldout_lp[o, , drop = FALSE]
    tt <- if (is.null(colnames(lp))) test_trials(f) else as.integer(colnames(lp))
    out[, tt] <- lp
  }
  out
}
summ <- function(E) t(apply(E, 2, function(x) {
  x <- x[!is.na(x)]; se <- sd(x) / sqrt(length(x))
  c(mean = mean(x), lo = mean(x) - 1.96 * se, hi = mean(x) + 1.96 * se, people = length(x))
}))

cat("Paper 3, data for Figure 3 (scripts/70a_paper3_fig3_data.R)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
cat("Gain per choice on NOVA (log-probability of the choice made), mean over people with a 95% interval\n")
for (data_name in c("horstmann", "replication438")) {
  d <- load_kept(data_name)
  n <- nrow(d$choice)
  nova <- heldout(data_name, "nova", d$kept)
  habit <- heldout(data_name, "nova_habit", d$kept)
  net <- read.csv(sprintf("output/rnn/real/%s_heldout.csv", data_name))
  stud <- matrix(NA, n, 100)
  stud[cbind(net$subj, net$trial)] <- net$students
  stopifnot(!anyNA(nova[, 2:100]), !anyNA(habit[, 2:100]), !anyNA(stud[, 2:100]))
  E_s <- E_h <- matrix(NA, n, 4, dimnames = list(NULL, cells))
  for (i in 1:n) {
    lost <- (d$win[i, ] + d$loss[i, ])[1:99] < 0
    stayed <- d$choice[i, 2:100] == d$choice[i, 1:99]
    cell <- factor(cells[1 + 2 * lost + !stayed], levels = cells)
    E_s[i, ] <- tapply(stud[i, 2:100] - nova[i, 2:100], cell, mean)
    E_h[i, ] <- tapply(habit[i, 2:100] - nova[i, 2:100], cell, mean)
  }
  cat(sprintf("\n%s (%d people)\n", data_name, n))
  cat(sprintf("check, summed over all held-out choices: students - NOVA %+.1f (N1); NOVA + habit - NOVA %+.1f (T1 / build)\n",
              sum(stud[, 2:100] - nova[, 2:100]), sum(habit[, 2:100] - nova[, 2:100])))
  cat("\nstudents - NOVA\n"); print(round(summ(E_s), 4))
  cat("\nNOVA + habit - NOVA\n"); print(round(summ(E_h), 4))
  cat("\nchoices in each situation:\n")
  lost_all <- (d$win[, 1:99] + d$loss[, 1:99]) < 0
  stay_all <- d$choice[, 2:100] == d$choice[, 1:99]
  print(table(factor(cells[1 + 2 * lost_all + !stay_all], levels = cells)))
}
