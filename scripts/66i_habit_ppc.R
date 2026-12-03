# Paper 3, exploratory (after the registered checks): why does habit gain more in real people than in people simulated
# from NOVA + habit? In R1 (output/pooled/recovery_checks.txt), people simulated from the build sample's own fits gave
# NOVA + habit only +19.5 over NOVA (z 0.92); the real build sample gave +126.8 (z 3.18), and Horstmann +41.5.
# Three explanations, each looked at here without fitting anything:
#   A. The decks. The simulation draws each outcome at random from the outcomes seen on that deck; in the task each deck
#      may be a fixed sequence of cards (deck B's large loss coming at set points, for example). Part 1 checks whether
#      each study's decks are fixed sequences, and Part 2 deals them in order if they are.
#   B. Too little habit in the model. If real people settle on decks more than people simulated from their own fits,
#      the habit term in the real data is also absorbing something the model does not produce. Part 2 compares real
#      and simulated behavior on what habit should drive (posterior predictive checks).
#   C. Too little variety. Simulated people get each person's pooled (shrunk) fit, so they may differ less from one
#      another than real people do. Part 2 compares the spread across people too.
# Simulations: 20 samples from NOVA + habit and 20 from NOVA, each person's fold-1 fit as in R1 and R3, outcomes drawn
# as in R1 (seeds 6601-6620 and 6621-6640); and, if Part 1 finds fixed sequences, 20 from NOVA + habit with each deck
# dealt in its study's order (seeds 6641-6660; past the end of a known sequence, a random draw as before).
# Build sample (replication438) only.
# Usage (from the project folder): Rscript scripts/66i_habit_ppc.R > output/pooled/habit_ppc_replication438.txt
source("scripts/43_prereg_data.R")
source("scripts/66_nova_variants.R")
d <- load_kept("replication438")
n <- nrow(d$choice)
studies <- unique(d$study)

# ---------------------------------------------------------------------------------------- Part 1: fixed decks?
# Each person's outcomes (win, loss) on their 1st, 2nd, ... draw from a deck; per study, deck and draw number, the
# share of people whose outcome equals the most common one (1 = everyone got the same card: a fixed sequence)
draws_of <- function(i, j) {
  t <- which(d$choice[i, ] == j)
  cbind(d$win[i, t], d$loss[i, t])
}
seqs <- list()
cat("Paper 3, exploratory: habit in real and simulated people (replication438)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
cat("\nPart 1. Are the decks fixed sequences? Agreement = share of people whose k-th card from the deck matches the most\n",
    "common k-th card, averaged over draw numbers k with at least 5 people (1 = a fixed sequence).\n", sep = "")
agree_tab <- matrix(NA, length(studies), 4, dimnames = list(studies, c("A", "B", "C", "D")))
for (s in studies) {
  who <- which(d$study == s)
  seqs[[s]] <- list()
  for (j in 1:4) {
    dr <- lapply(who, draws_of, j = j)
    kmax <- max(sapply(dr, nrow))
    modal <- matrix(NA, kmax, 2)
    ag <- rep(NA, kmax); cnt <- rep(0, kmax)
    for (k in seq_len(kmax)) {
      cards <- do.call(rbind, lapply(dr, function(x) if (nrow(x) >= k) x[k, ] else NULL))
      if (is.null(cards)) next
      key <- paste(cards[, 1], cards[, 2])
      top <- names(which.max(table(key)))
      modal[k, ] <- cards[match(top, key), ]
      ag[k] <- mean(key == top); cnt[k] <- nrow(cards)
    }
    ok <- cnt >= 5
    agree_tab[s, j] <- if (any(ok)) weighted.mean(ag[ok], cnt[ok]) else NA
    seqs[[s]][[j]] <- modal[cnt >= 2 & !is.na(modal[, 1]), , drop = FALSE]
  }
}
print(round(cbind(agree_tab, people = as.vector(table(d$study)[studies]), scheme = d$scheme[match(studies, d$study)]), 3))
fixed <- apply(agree_tab, 1, function(x) all(x > .9, na.rm = TRUE))
cat("studies whose decks look like fixed sequences (agreement > .9 on every deck):",
    if (any(fixed)) paste(studies[fixed], collapse = ", ") else "none", "\n")

# ----------------------------------------------------------------------------------------- Part 2: simulations
pools <- lapply(setNames(studies, studies), function(s) lapply(1:4, function(j) {
  r <- which(d$study == s); sel <- d$choice[r, , drop = FALSE] == j
  cbind(d$win[r, , drop = FALSE][sel], d$loss[r, , drop = FALSE][sel])
}))
# One simulated person (script 66e's sim_person, with the option of dealing each deck in order)
sim_person <- function(par, pool, habit, deck_seq = NULL) {
  Arew <- par[1]; Apun <- par[2]; K <- 3^par[3] - 1
  betaF <- par[4]; betaP <- par[5]; alpha <- par[6]; Q0 <- par[7]; D <- par[8]
  betaH <- if (habit) par[9] else 0
  Ev <- rep(Q0, 4)
  EF <- PS <- H <- c(0, 0, 0, 0)
  dealt <- c(0, 0, 0, 0)
  choice <- win <- loss <- rep(NA, 100)
  for (t in 1:100) {
    V <- Ev + EF * betaF + PS * betaP + H * betaH
    p <- exp(V - max(V)); p <- p / sum(p)
    j <- sample.int(4, 1, prob = p)
    dealt[j] <- dealt[j] + 1
    card <- if (!is.null(deck_seq) && dealt[j] <= nrow(deck_seq[[j]])) deck_seq[[j]][dealt[j], ] else
      pool[[j]][sample.int(nrow(pool[[j]]), 1), ]
    choice[t] <- j; win[t] <- card[1]; loss[t] <- card[2]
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
    H[j] <- H[j] + 1 / 100
  }
  list(choice = choice, win = win, loss = loss)
}
fit_of <- function(model) {
  f <- readRDS(sprintf("output/pooled/cv/replication438/%s_fold01.rds", model))$fit
  f <- f[order(f$subj), ]
  stopifnot(identical(as.integer(f$subj), as.integer(d$kept)))
  as.matrix(f[, if (model == "nova") nova_names else nova_variants$nova_habit$names])
}
par_habit <- fit_of("nova_habit")
par_nova <- fit_of("nova")
simulate <- function(par, habit, seed, dealt = FALSE) {
  set.seed(seed)
  out <- list(choice = matrix(NA, n, 100), win = matrix(NA, n, 100), loss = matrix(NA, n, 100))
  for (i in 1:n) {
    x <- sim_person(par[i, ], pools[[d$study[i]]], habit, if (dealt && fixed[[d$study[i]]]) seqs[[d$study[i]]] else NULL)
    out$choice[i, ] <- x$choice; out$win[i, ] <- x$win; out$loss[i, ] <- x$loss
  }
  out
}

# What habit should drive, for one data set (people x 100 trials)
stats_of <- function(ch, w, l) {
  net <- w + l
  stay <- ch[, -1] == ch[, -100]
  prevnet <- net[, -100]
  third <- matrix(ifelse(2:100 <= 34, 1, ifelse(2:100 >= 68, 3, 2)), nrow(ch), 99, byrow = TRUE)
  out <- c()
  for (th in 1:3) {
    out[sprintf("stay after a gain, third %d", th)] <- mean(stay[third == th & prevnet >= 0])
    out[sprintf("stay after a loss, third %d", th)] <- mean(stay[third == th & prevnet < 0])
  }
  for (b in 1:5) {
    idx <- (b - 1) * 20 + 1:20
    top <- apply(ch[, idx, drop = FALSE], 1, function(x) max(tabulate(x, 4))) / 20
    out[sprintf("share on own top deck, trials %d-%d", min(idx), max(idx))] <- mean(top)
    if (b == 5) out["  spread across people (sd), trials 81-100"] <- sd(top)
  }
  rate <- rowMeans(stay)
  out["spread across people of the stay rate (sd)"] <- sd(rate)
  # Back to the favorite: after leaving the deck chosen most so far (one clear favorite), back on it within 3 trials
  back <- rep(NA, nrow(ch) * 87); m <- 0
  for (i in seq_len(nrow(ch))) for (t in 11:97) {
    cnt <- tabulate(ch[i, 1:(t - 1)], 4)
    fav <- which(cnt == max(cnt))
    if (length(fav) == 1 && ch[i, t - 1] == fav && ch[i, t] != fav) { m <- m + 1; back[m] <- any(ch[i, (t + 1):(t + 3)] == fav) }
  }
  out["back to the favorite within 3 trials of leaving it"] <- mean(back[seq_len(m)])
  out["mean run on one deck, trials 68-100"] <- mean(apply(ch[, 68:100], 1, function(x) mean(rle(x)$lengths)))
  out
}

real <- stats_of(d$choice, d$win, d$loss)
runs <- list(habit = lapply(6601:6620, function(s) simulate(par_habit, TRUE, s)),
             nova = lapply(6621:6640, function(s) simulate(par_nova, FALSE, s)))
if (any(fixed)) runs$habit_dealt <- lapply(6641:6660, function(s) simulate(par_habit, TRUE, s, dealt = TRUE))
S <- lapply(runs, function(r) sapply(r, function(x) stats_of(x$choice, x$win, x$loss)))
cat("\nPart 2. Real people against people simulated from their own fits (20 simulated samples each: mean, and the\n",
    "range of the middle 95%). * = the real value lies outside the NOVA + habit range.\n", sep = "")
fmt <- function(M) sprintf("%.3f [%.3f, %.3f]", rowMeans(M), apply(M, 1, quantile, .025), apply(M, 1, quantile, .975))
tab <- data.frame(real = sprintf("%.3f", real), habit = fmt(S$habit), row.names = names(real))
tab$nova <- fmt(S$nova)
if (!is.null(S$habit_dealt)) tab$habit_decks_in_order <- fmt(S$habit_dealt)
lo <- apply(S$habit, 1, quantile, .025); hi <- apply(S$habit, 1, quantile, .975)
tab$out <- ifelse(real < lo | real > hi, "*", "")
print(tab)
cat("\nhabit = simulated from NOVA + habit; nova = simulated from NOVA; habit_decks_in_order = NOVA + habit with each\n",
    "deck dealt in its study's order (only for studies whose decks are fixed sequences).\n", sep = "")
