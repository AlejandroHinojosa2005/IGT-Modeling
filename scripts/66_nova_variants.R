# Paper 3, the changes to NOVA (notes/paper3_notes.md, "The plan for changing NOVA" and "What NOVA misses"): NOVA
# (script 50's hybrid, net bending) with one or both of two additions to the value of each deck j on trial t:
#
#   V_j(t) = EV_j(t) + betaF * EF_j(t) + betaP * PS_j(t)  [NOVA]  + betaH * H_j(t)  + betaL * L_j(t)
#
#   habit:       H_j(t) = (the number of trials before t on which deck j was chosen) / 100: a trace that grows by
#                1/100 each time deck j is chosen and does not fade within the session,
#                    H_j(t + 1) = H_j(t) + 1[deck j chosen on trial t] / 100,
#                so it starts at 0 and builds as people settle on decks. It adds a strength (betaH) and no rate.
#                (A running share of choices would not do: it is largest at the start, after one or two choices.)
#   loss chaser: L_j(t) = 1 if deck j was chosen on trial t - 1 and its net outcome (win + loss) was below 0, else 0:
#                an extra pull (betaL) to stay with a deck right after a loss on it.
#
# betaH = betaL = 0 gives back NOVA exactly (check_variants(), run whenever this file is sourced). Limits -10 to 10, as
# for ORL's perseverance. Parameters: NOVA's eight, then betaH (habit), then betaL (loss chaser).
# The models (names for scripts 66b and 66c):
#   nova_refit  NOVA itself, refit by script 66b (a baseline fit the same way as the variants)
#   nova_habit  NOVA + habit          (9 parameters)
#   nova_chase  NOVA + loss chaser    (9)
#   nova_both   NOVA + both           (10)
source("scripts/50_hybrid_model.R")

nova_plus_lp <- function(par, choice, win, loss, habit = FALSE, chase = FALSE) {
  Arew <- par[1]; Apun <- par[2]; K <- 3^par[3] - 1
  betaF <- par[4]; betaP <- par[5]; alpha <- par[6]; Q0 <- par[7]; D <- par[8]
  betaH <- if (habit) par[9] else 0
  betaL <- if (chase) par[9 + habit] else 0
  Ev <- rep(Q0, 4)
  EF <- PS <- H <- L <- c(0, 0, 0, 0)
  lp <- rep(NA, length(choice))
  for (t in seq_along(choice)) {
    j <- choice[t]
    V <- Ev + EF * betaF + PS * betaP + H * betaH + L * betaL
    lp[t] <- (V - max(V) - log(sum(exp(V - max(V)))))[j]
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
    H[j] <- H[j] + 1 / 100                                  # habit: choices of each deck so far, / 100
    L <- c(0, 0, 0, 0)
    if (x < 0) L[j] <- 1                                    # loss chaser: the deck that just lost
  }
  lp
}

nova_names <- hybrid_models$hybrid$names
nova_lower <- hybrid_models$hybrid$lower
nova_upper <- hybrid_models$hybrid$upper
nova_variants <- list(
  nova_refit = list(lp = function(p, ...) nova_plus_lp(p, ...),
                    names = nova_names, lower = nova_lower, upper = nova_upper),
  nova_habit = list(lp = function(p, ...) nova_plus_lp(p, ..., habit = TRUE),
                    names = c(nova_names, "betaH"), lower = c(nova_lower, -10), upper = c(nova_upper, 10)),
  nova_chase = list(lp = function(p, ...) nova_plus_lp(p, ..., chase = TRUE),
                    names = c(nova_names, "betaL"), lower = c(nova_lower, -10), upper = c(nova_upper, 10)),
  nova_both  = list(lp = function(p, ...) nova_plus_lp(p, ..., habit = TRUE, chase = TRUE),
                    names = c(nova_names, "betaH", "betaL"), lower = c(nova_lower, -10, -10), upper = c(nova_upper, 10, 10)))

# Check: with betaH = betaL = 0, every variant gives NOVA's log-probabilities exactly (script 50's hybrid_lp)
check_variants <- function() {
  set.seed(66)
  ch <- sample(1:4, 100, TRUE); w <- sample(c(50, 100), 100, TRUE); l <- -sample(c(0, 0, 250, 1250), 100, TRUE)
  worst <- 0
  for (k in 1:5) {
    p <- runif(8, nova_lower, nova_upper)
    ref <- hybrid_lp(p, ch, w, l)
    worst <- max(worst, abs(nova_plus_lp(p, ch, w, l) - ref),
                 abs(nova_variants$nova_habit$lp(c(p, 0), ch, w, l) - ref),
                 abs(nova_variants$nova_chase$lp(c(p, 0), ch, w, l) - ref),
                 abs(nova_variants$nova_both$lp(c(p, 0, 0), ch, w, l) - ref))
  }
  stopifnot(worst < 1e-12)
  invisible(worst)
}
check_variants()
