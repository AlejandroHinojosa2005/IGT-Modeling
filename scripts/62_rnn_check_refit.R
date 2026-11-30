# Paper 3, check on simulated players: the generating model refit to the simulated players the way paper 2 fit the
# models, as a reference for the students (reported without a pass mark; registration Q19, last part).
# Ten folds within each player: fold f holds out trials f, f + 10, ..., f + 90 (trial 1 is never held out); the model
# is fit by maximum likelihood to the other trials (L-BFGS-B, 20 random starts, maxit 1000), held-out outcomes still
# update it, and only the held-out choices are scored. Seeds and limits as in the original fits:
#   pvl:  PVL-Delta, limits of script 02 (A .01-1, alpha .01-2, cons .01-5, lambda .01-10), seed 2026 + f;
#   nova: NOVA, limits of script 50, seed 2050 + f. Paper 2's extra start from each person's ORL + alpha fit is left
#         out: the simulated players have no ORL + alpha fits.
# Saves output/rnn/refit/<set>_fold<ff>.csv: player, trial, lp (log-probability of each held-out choice).
# Usage (from the project folder): Rscript scripts/62_rnn_check_refit.R <pvl|nova> <fold 1-10> [quick]
args <- commandArgs(trailingOnly = TRUE)
set_name <- args[1]
fold <- as.integer(args[2])
quick <- "quick" %in% args
source("scripts/50_hybrid_model.R")               # hybrid_lp (NOVA) and test_trials (script 43b)

pvl_lp <- function(par, choice, win, loss) {      # same equations as pvl_delta_nll (script 02), per trial
  theta <- 3^par[3] - 1
  Ev <- c(0, 0, 0, 0)
  lp <- rep(NA, length(choice))
  for (t in seq_along(choice)) {
    j <- choice[t]
    v <- theta * Ev
    lp[t] <- (v - max(v) - log(sum(exp(v - max(v)))))[j]
    x <- (win[t] + loss[t]) / 100
    u <- if (x >= 0) x^par[2] else -par[4] * abs(x)^par[2]
    Ev[j] <- Ev[j] + par[1] * (u - Ev[j])
  }
  lp
}
m <- switch(set_name,
  pvl = list(lp = pvl_lp, lower = c(.01, .01, .01, .01), upper = c(1, 2, 5, 10), seed = 2026),
  nova = list(lp = hybrid_lp, lower = hybrid_models$hybrid$lower, upper = hybrid_models$hybrid$upper, seed = 2050))

d <- readRDS(sprintf("output/rnn/sim_%s.rds", set_name))
test <- test_trials(fold)
train <- !(1:100 %in% test)
n <- if (quick) 3 else nrow(d$choice)
set.seed(m$seed + fold)
starts <- lapply(1:n, function(i) replicate(20, runif(length(m$lower), m$lower, m$upper)))   # drawn before fitting
# Each player's rows are added to <out>.part as they finish, so a stopped run resumes where it left off (the starts
# are drawn above, before any fitting, so a resumed run gives the same fits); the finished file is <out>.
dir.create("output/rnn/refit", showWarnings = FALSE)
out_path <- sprintf("output/rnn/refit/%s_fold%02d%s.csv", set_name, fold, if (quick) "_quick" else "")
part_path <- paste0(out_path, ".part")
done <- if (file.exists(part_path)) unique(read.csv(part_path)$player) else integer(0)
for (i in setdiff(1:n, done)) {
  ch <- d$choice[i, ]; wi <- d$win[i, ]; lo <- d$loss[i, ]
  nll <- function(p) -sum(m$lp(p, ch, wi, lo)[train])
  best <- list(value = Inf)
  for (s in 1:20) {
    f <- optim(starts[[i]][, s], nll, method = "L-BFGS-B", lower = m$lower, upper = m$upper,
               control = list(maxit = 1000))
    if (f$value < best$value) best <- f
  }
  rows <- data.frame(player = i, trial = test, lp = m$lp(best$par, ch, wi, lo)[test])
  if (file.exists(part_path)) write.table(rows, part_path, sep = ",", row.names = FALSE, col.names = FALSE, append = TRUE)
  else write.table(rows, part_path, sep = ",", row.names = FALSE)
}
res <- read.csv(part_path)
stopifnot(setequal(unique(res$player), 1:n), nrow(res) == n * length(test))
res <- res[order(res$player, res$trial), ]
write.csv(res, out_path, row.names = FALSE)
file.remove(part_path)
