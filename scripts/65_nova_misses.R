# Paper 3, exploratory (registration https://doi.org/10.17605/OSF.IO/H3DSB, Q25): where does NOVA go wrong?
# The plan (notes/paper3_notes.md, December 2, 2026): any change to NOVA is built on the replication sample
# (replication438), registered in a dated addendum, then tested on Horstmann and on open data sets outside the pool.
# This script was first run on Horstmann (before that plan was set); for building, run it on replication438.
#
# Every held-out choice (trials 2-100) is put in a situation by the trial before it: which deck was chosen, and whether
# its net outcome (win + loss) was a gain (>= 0), a small loss (-1 to -499) or a large loss (-500 or worse: in
# Horstmann's payoffs, only deck B's rare large loss). In the replication sample, the same by payoff scheme too.
# Then, for each situation:
#   n, people           how many choices, and from how many participants
#   stay obs / NOVA     the share of choices that stayed with that deck, and NOVA's mean predicted probability of
#                       staying (NOVA with a group prior, each choice predicted by the fold fit that never saw it)
#   gain stay / switch  the students' advantage over NOVA, mean log-probability per choice, on the choices that stayed
#                       and on those that switched (positive = the students predicted that choice better)
# NOVA's probabilities are recomputed from script 54's fold fits (output/pooled/cv/<data>/nova_foldXX.rds), and its
# probability of the deck actually chosen is checked against script 54b's saved predictions.
# Also: the same by thirds of the session, and NOVA's stay calibration by the size of the loss.
# Usage (from the project folder, after python3 rnn/export_real.py):
#   Rscript scripts/65_nova_misses.R <replication438|horstmann> > output/rnn/nova_misses_<data>.txt
#   (per-choice table: output/rnn/nova_misses_<data>.csv)
source("scripts/43_prereg_data.R")
data_name <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(data_name %in% c("replication438", "horstmann"))
n1_total <- c(horstmann = -327.8, replication438 = 277.6)[[data_name]]
d <- load_kept(data_name)
n <- nrow(d$choice)
s <- readRDS(sprintf("output/prereg/stacking_%s.rds", data_name))
rows <- s$rows                                           # trials 2-100, participant by participant

# NOVA's full predicted probabilities (the hybrid model of script 50, "net" bending), people x trials x decks
nova_probs <- function(par, choice, win, loss) {
  Arew <- par[1]; Apun <- par[2]; K <- 3^par[3] - 1
  betaF <- par[4]; betaP <- par[5]; alpha <- par[6]; Q0 <- par[7]; D <- par[8]
  Ev <- rep(Q0, 4); EF <- PS <- c(0, 0, 0, 0)
  P <- matrix(NA, length(choice), 4)
  for (t in seq_along(choice)) {
    j <- choice[t]
    V <- Ev + EF * betaF + PS * betaP
    P[t, ] <- exp(V - max(V)) / sum(exp(V - max(V)))
    x <- (win[t] + loss[t]) / 100
    sgn <- sign(x)
    u <- sgn * abs(x)^alpha
    if (x >= 0) { a_chosen <- Arew; a_unchosen <- Apun } else { a_chosen <- Apun; a_unchosen <- Arew }
    Ev[-j] <- D * Ev[-j]
    Ev[j] <- Ev[j] + a_chosen * (u - Ev[j])
    EF[j] <- EF[j] + a_chosen * (sgn - EF[j])
    EF[-j] <- EF[-j] + a_unchosen * (-sgn / 3 - EF[-j])
    PS <- PS / (1 + K)
    PS[j] <- 1 / (1 + K)
  }
  P
}
par_names <- c("Arew", "Apun", "Kprime", "betaF", "betaP", "alpha", "Q0", "D")
p_stay <- p_chosen <- rep(NA, nrow(rows))
for (f in 1:10) {
  fit <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", data_name, f))$fit
  fit <- fit[order(fit$subj), ]
  stopifnot(identical(as.integer(fit$subj), as.integer(d$kept)))   # the source data set's rows, as in script 54b
  for (i in 1:n) {
    P <- nova_probs(unlist(fit[i, par_names]), d$choice[i, ], d$win[i, ], d$loss[i, ])
    k <- which(rows$subj == i & rows$fold == f)
    t <- rows$trial[k]
    p_stay[k] <- P[cbind(t, d$choice[i, t - 1])]
    p_chosen[k] <- P[cbind(t, d$choice[i, t])]
  }
}
pooled <- readRDS(sprintf("output/pooled/score_%s.rds", data_name))$pooled[, "nova"]
cat(sprintf("check: NOVA's recomputed predictions against script 54b's: largest difference %.2g\n",
            max(abs(log(p_chosen) - pooled))))

net <- read.csv(sprintf("output/rnn/real/%s_heldout.csv", data_name))
net <- net[match(paste(rows$subj, rows$trial), paste(net$subj, net$trial)), ]
stopifnot(!anyNA(net$students))

prev_deck <- d$choice[cbind(rows$subj, rows$trial - 1)]
prev_net <- d$win[cbind(rows$subj, rows$trial - 1)] + d$loss[cbind(rows$subj, rows$trial - 1)]
x <- data.frame(subj = rows$subj, trial = rows$trial, prev_deck = c("A", "B", "C", "D")[prev_deck], prev_net = prev_net,
                outcome = cut(prev_net, c(-Inf, -500, -1, Inf), labels = c("large loss", "small loss", "gain")),
                stayed = d$choice[cbind(rows$subj, rows$trial)] == prev_deck,
                third = cut(rows$trial, c(1, 34, 67, 100), labels = c("trials 2-34", "35-67", "68-100")),
                scheme = paste("scheme", d$scheme[rows$subj]),
                nova_p_stay = p_stay, gain = net$students - pooled)
x$outcome <- factor(x$outcome, levels = c("gain", "small loss", "large loss"))

summarise <- function(g) {
  out <- do.call(rbind, lapply(split(x, g, drop = TRUE), function(y) data.frame(
    n = nrow(y), people = length(unique(y$subj)),
    stay_obs = mean(y$stayed), stay_nova = mean(y$nova_p_stay),
    gain_stay = if (any(y$stayed)) mean(y$gain[y$stayed]) else NA,
    gain_switch = if (any(!y$stayed)) mean(y$gain[!y$stayed]) else NA,
    gain_total = sum(y$gain))))
  out$stay_obs_minus_nova <- out$stay_obs - out$stay_nova
  out
}
show <- function(title, tab) {
  cat("\n", title, "\n", sep = "")
  print(format(tab[, c("n", "people", "stay_obs", "stay_nova", "stay_obs_minus_nova", "gain_stay", "gain_switch", "gain_total")],
               digits = 3), right = TRUE)
}
cat("\n", data_name, " (N = ", n, "): ", nrow(x), " held-out choices\n", sep = "")
cat("stay_obs: share that stayed; stay_nova: NOVA's mean predicted probability of staying (group prior, held-out);\n",
    "gain_stay / gain_switch: students minus NOVA, mean log-probability per choice, on choices that stayed / switched;\n",
    "gain_total: the summed difference in that situation (the cells add up to N1's total for this sample).\n", sep = "")
show("1. By the outcome of the trial before", summarise(x$outcome))
show("2. By the deck and the outcome of the trial before", summarise(list(x$prev_deck, x$outcome)))
show("3. By the outcome of the trial before and the third of the session", summarise(list(x$outcome, x$third)))
if (length(unique(x$scheme)) > 1) {
  show("3b. By payoff scheme and the outcome of the trial before", summarise(list(x$scheme, x$outcome)))
  show("3c. By payoff scheme, deck and the outcome of the trial before", summarise(list(x$scheme, x$prev_deck, x$outcome)))
}
cat("\n4. NOVA's stay calibration after a loss, by its size (net outcome of the trial before)\n")
loss <- x[x$prev_net < 0, ]
loss$size <- cut(loss$prev_net, c(-Inf, -1000, -500, -250, -100, -1), labels = c("-1000 or worse", "-999 to -500",
                 "-499 to -250", "-249 to -100", "-99 to -1"))
tab <- do.call(rbind, lapply(split(loss, loss$size, drop = TRUE), function(y) data.frame(
  n = nrow(y), stay_obs = mean(y$stayed), stay_nova = mean(y$nova_p_stay), gain_stay = mean(y$gain[y$stayed]))))
print(format(tab, digits = 3))
cat(sprintf("\ntotal students minus NOVA over these choices: %.1f (N1's total for this sample: %.1f)\n", sum(x$gain), n1_total))
out_csv <- sprintf("output/rnn/nova_misses_%s.csv", data_name)
write.csv(x, out_csv, row.names = FALSE)
cat("saved:", out_csv, "\n")
