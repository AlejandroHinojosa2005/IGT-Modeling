# Paper 3, the third change to NOVA (notes/paper3_notes.md, "Ping Pong: the plan", set December 4, 2026, before any
# fit): NOVA + habit with NOVA's perseverance taken out and a choice trace that builds over a run put in its place.
# Two candidates, each with NOVA + habit's nine parameters (the trace's rate rho and weight betaT take the places of
# perseverance's K and betaP):
#
#   V_j(t) = EV_j(t) + betaF * EF_j(t) + betaT * T_j(t) + betaH * H_j(t)
#
# EV, EF and H update exactly as in NOVA + habit (script 66). After each choice of deck j on trial t:
#   choice kernel (Wilson & Collins, 2019): every trace fades, T <- (1 - rho) T, then T_j <- T_j + rho. A deck's
#       trace builds toward 1 over a run and fades toward 0 once the deck is left.
#   Ping Pong: the same, except that when the choice switches away from deck k (chosen on trial t - 1, k != j), k's
#       trace first changes sign, T_k <- -T_k: what pulled toward the deck while on it now pushes away from going back,
#       as strongly as the run built it, and fades at the same rate.
# rho in [0, 1]; betaT in [-10, 10], as betaH. With betaT = 0 both give NOVA + habit without perseverance.
#
# Models (names for scripts 68b and 68c):
#   nova_kernel    NOVA + habit, perseverance replaced by the choice kernel    (9 parameters)
#   nova_pingpong  NOVA + habit, perseverance replaced by the Ping Pong trace  (9)
# Parameters, in order: Arew, Apun, betaF, alpha, Q0, D (NOVA's, without Kprime and betaP), betaH, rho, betaT.
# Checks (check_pingpong(), run whenever this file is sourced): with betaT = 0 both give NOVA + habit with betaP = 0
# exactly (script 66), and both traces match a sequence worked out by hand.
source("scripts/66_nova_variants.R")                     # also loads scripts 50 and 43b; checks script 66

pingpong_trace <- function(choice, rho, flip) {
  # each deck's trace before each trial (trials x 4)
  tr <- c(0, 0, 0, 0)
  out <- matrix(0, length(choice), 4)
  for (t in seq_along(choice)) {
    out[t, ] <- tr
    j <- choice[t]
    if (flip && t > 1 && choice[t - 1] != j) tr[choice[t - 1]] <- -tr[choice[t - 1]]   # Ping Pong: the deck left
    tr <- (1 - rho) * tr
    tr[j] <- tr[j] + rho
  }
  out
}

pingpong_lp <- function(par, choice, win, loss, flip) {
  Arew <- par[1]; Apun <- par[2]; betaF <- par[3]; alpha <- par[4]; Q0 <- par[5]; D <- par[6]
  betaH <- par[7]; rho <- par[8]; betaT <- par[9]
  Ev <- rep(Q0, 4)
  EF <- H <- c(0, 0, 0, 0)
  tr <- pingpong_trace(choice, rho, flip)
  lp <- rep(NA, length(choice))
  for (t in seq_along(choice)) {
    j <- choice[t]
    V <- Ev + EF * betaF + tr[t, ] * betaT + H * betaH
    lp[t] <- (V - max(V) - log(sum(exp(V - max(V)))))[j]
    x <- (win[t] + loss[t]) / 100
    sgn <- sign(x)
    u <- sgn * abs(x)^alpha
    if (x >= 0) { a_chosen <- Arew; a_unchosen <- Apun } else { a_chosen <- Apun; a_unchosen <- Arew }
    Ev[-j] <- D * Ev[-j]
    Ev[j] <- Ev[j] + a_chosen * (u - Ev[j])
    EF[j] <- EF[j] + a_chosen * (sgn - EF[j])
    EF[-j] <- EF[-j] + a_unchosen * (-sgn / 3 - EF[-j])
    H[j] <- H[j] + 1 / 100
  }
  lp
}

keep8 <- c(1, 2, 4, 6, 7, 8)                              # NOVA's parameters without Kprime (3) and betaP (5)
pp_names <- c(nova_names[keep8], "betaH", "rho", "betaT")
pp_lower <- c(nova_lower[keep8], -10, 0, -10)
pp_upper <- c(nova_upper[keep8], 10, 1, 10)
pingpong_models <- list(
  nova_kernel   = list(lp = function(p, ...) pingpong_lp(p, ..., flip = FALSE),
                       names = pp_names, lower = pp_lower, upper = pp_upper),
  nova_pingpong = list(lp = function(p, ...) pingpong_lp(p, ..., flip = TRUE),
                       names = pp_names, lower = pp_lower, upper = pp_upper))

check_pingpong <- function() {
  set.seed(68)
  ch <- sample(1:4, 100, TRUE); w <- sample(c(50, 100), 100, TRUE); l <- -sample(c(0, 0, 250, 1250), 100, TRUE)
  worst <- 0
  for (k in 1:5) {
    p <- runif(8, nova_lower, nova_upper)
    p[5] <- 0                                             # betaP = 0
    bH <- runif(1, -10, 10)
    ref <- nova_variants$nova_habit$lp(c(p, bH), ch, w, l)
    q <- c(p[keep8], bH, runif(1), 0)                     # any rho, betaT = 0
    worst <- max(worst, abs(pingpong_models$nova_kernel$lp(q, ch, w, l) - ref),
                 abs(pingpong_models$nova_pingpong$lp(q, ch, w, l) - ref))
  }
  stopifnot(worst < 1e-12)
  # by hand, rho = .5, choices A A B A C C: traces before each trial
  hand_kernel <- rbind(c(0, 0, 0, 0), c(.5, 0, 0, 0), c(.75, 0, 0, 0), c(.375, .5, 0, 0), c(.6875, .25, 0, 0),
                       c(.34375, .125, .5, 0))
  hand_pingpong <- rbind(c(0, 0, 0, 0), c(.5, 0, 0, 0), c(.75, 0, 0, 0), c(-.375, .5, 0, 0), c(.3125, -.25, 0, 0),
                         c(-.15625, -.125, .5, 0))
  seq6 <- c(1, 1, 2, 1, 3, 3)
  stopifnot(max(abs(pingpong_trace(seq6, .5, FALSE) - hand_kernel)) < 1e-12,
            max(abs(pingpong_trace(seq6, .5, TRUE) - hand_pingpong)) < 1e-12)
  invisible(worst)
}
check_pingpong()
