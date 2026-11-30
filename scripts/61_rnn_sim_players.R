# Paper 3 (small recurrent networks), check on simulated players: the simulated data.
# Before registering, the networks are trained only on simulated players (registration, Q19, last part). This script
# makes them. Each Horstmann participant gives two players per set (N = 324 per set), 100 trials each:
#   pvl:    PVL-Delta (4 dynamical variables), with each participant's posterior means from paper 1's hierarchical
#           fit (hBayesDM, script 16: A, alpha, cons, lambda).
#   nova:   NOVA (12 dynamical variables), with each participant's parameters from paper 2's fit with a group prior,
#           fold 1 (script 54; fit to 90 of the 100 trials). The group prior keeps the few people whose separate fits
#           collapse from giving extreme players.
#   random: every choice drawn at random, 1/4 per deck.
# On each trial the model gives a probability for each deck given the simulated history, the choice is drawn from
# them, and the outcome is a (win, loss) card drawn at random from the chosen deck's cards in the Horstmann data
# (scheme 2; deck_draws, as in the simulators of scripts 31, 39 and 44). The model then updates.
# Saved for each set: choice, win, loss (players x trials), the source participant, the parameters, and lp_true, the
# log-probability the generating model, with its true parameters, gave each simulated choice (the upper reference
# for the check). Also a long CSV for the network code (rnn/).
# Usage (from the project folder): Rscript scripts/61_rnn_sim_players.R
source("scripts/50_hybrid_model.R")            # NOVA (hybrid_lp); also loads 43b, 31 (deck_draws) and 01
source("scripts/02_pvl_delta.R")               # pvl_delta_nll, for the check below

# Step-by-step versions (start, deck probabilities, update), same equations as the log-likelihood functions
pvl_steps <- function(par) list(               # par = c(A, alpha, cons, lambda), outcomes in hundreds
  start = function() list(Ev = rep(0, 4)),
  probs = function(s) softmax4((3^par[3] - 1) * s$Ev),
  update = function(s, j, win, loss) {
    x <- (win + loss) / 100
    u <- if (x >= 0) x^par[2] else -par[4] * abs(x)^par[2]
    s$Ev[j] <- s$Ev[j] + par[1] * (u - s$Ev[j])
    s
  })
nova_steps <- function(par) list(              # par = c(Arew, Apun, Kprime, betaF, betaP, alpha, Q0, D), net bending
  start = function() list(Ev = rep(par[7], 4), EF = rep(0, 4), PS = rep(0, 4)),
  probs = function(s) softmax4(s$Ev + s$EF * par[4] + s$PS * par[5]),
  update = function(s, j, win, loss) {
    K <- 3^par[3] - 1; alpha <- par[6]; D <- par[8]
    x <- (win + loss) / 100
    sgn <- sign(x)
    u <- sgn * abs(x)^alpha
    if (x >= 0) { a_chosen <- par[1]; a_unchosen <- par[2] } else { a_chosen <- par[2]; a_unchosen <- par[1] }
    s$Ev[-j] <- D * s$Ev[-j]
    s$Ev[j] <- s$Ev[j] + a_chosen * (u - s$Ev[j])
    s$EF[j] <- s$EF[j] + a_chosen * (sgn - s$EF[j])
    s$EF[-j] <- s$EF[-j] + a_unchosen * (-sgn / 3 - s$EF[-j])
    s$PS <- s$PS / (1 + K)
    s$PS[j] <- 1 / (1 + K)
    s
  })
random_steps <- function(par) list(start = function() list(), probs = function(s) rep(0.25, 4),
                                   update = function(s, j, win, loss) s)

# Parameters, one row per Horstmann participant
pvl_par <- readRDS("output/hbayesdm_pvl_horstmann.rds")$ind
stopifnot(nrow(pvl_par) == 162, identical(as.integer(pvl_par$subjID), 1:162))
pvl_par <- as.matrix(pvl_par[, c("A", "alpha", "cons", "lambda")])
nova_fit <- readRDS("output/pooled/cv/horstmann/nova_fold01.rds")$fit
stopifnot(nrow(nova_fit) == 162, identical(as.integer(nova_fit$subj), 1:162))
nova_par <- as.matrix(nova_fit[, hybrid_models$hybrid$names])
stopifnot(!anyNA(pvl_par), !anyNA(nova_par))

# Check the step versions against the log-likelihood functions on the real Horstmann choices (should print ~0)
set.seed(61)
chk <- sapply(sample(162, 20), function(i) {
  a <- steps_lp(pvl_steps(pvl_par[i, ]), choice_h[i, ], wi_h[i, ], lo_h[i, ])
  b <- steps_lp(nova_steps(nova_par[i, ]), choice_h[i, ], wi_h[i, ], lo_h[i, ])
  c(abs(-sum(a) - pvl_delta_nll(pvl_par[i, ], choice_h[i, ], wi_h[i, ] + lo_h[i, ])),
    max(abs(b - hybrid_lp(nova_par[i, ], choice_h[i, ], wi_h[i, ], lo_h[i, ]))))
})
cat("step check (should be ~0):", signif(max(chk), 3), "\n")
stopifnot(max(chk) < 1e-8)

simulate_player <- function(st) {
  s <- st$start()
  choice <- win <- loss <- lp <- rep(NA, 100)
  for (t in 1:100) {
    p <- st$probs(s)
    j <- sample(1:4, size = 1, prob = p)
    k <- sample(nrow(deck_draws[[j]]), size = 1)
    choice[t] <- j; win[t] <- deck_draws[[j]][k, 1]; loss[t] <- deck_draws[[j]][k, 2]
    lp[t] <- log(p[j])
    s <- st$update(s, j, win[t], loss[t])
  }
  list(choice = choice, win = win, loss = loss, lp = lp)
}

sets <- list(pvl = list(steps = pvl_steps, par = pvl_par, seed = 3101),
             nova = list(steps = nova_steps, par = nova_par, seed = 3102),
             random = list(steps = random_steps, par = matrix(0, 162, 0), seed = 3103))
dir.create("output/rnn", showWarnings = FALSE)
for (name in names(sets)) {
  g <- sets[[name]]
  set.seed(g$seed)
  sims <- list()
  for (i in 1:162) for (r in 1:2) sims[[length(sims) + 1]] <- simulate_player(g$steps(g$par[i, ]))
  grab <- function(v) t(sapply(sims, `[[`, v))
  d <- list(choice = grab("choice"), win = grab("win"), loss = grab("loss"), lp_true = grab("lp"),
            source = rep(1:162, each = 2), par = g$par[rep(1:162, each = 2), , drop = FALSE], set = name, seed = g$seed)
  saveRDS(d, sprintf("output/rnn/sim_%s.rds", name))
  long <- data.frame(player = rep(1:324, each = 100), trial = rep(1:100, 324), choice = as.vector(t(d$choice)),
                     win = as.vector(t(d$win)), loss = as.vector(t(d$loss)), lp_true = as.vector(t(d$lp_true)))
  write.csv(long, sprintf("output/rnn/sim_%s.csv", name), row.names = FALSE)
  # Description: share of choices from decks C and D, and the generator's mean probability of the choice made
  cat(sprintf("%-6s good decks %.3f | generator p(choice) on trials 2-100, geometric mean %.3f\n", name,
              mean(d$choice >= 3), exp(mean(d$lp_true[, -1]))))
}
cat(sprintf("real Horstmann good decks %.3f\n", mean(choice_h >= 3)))
