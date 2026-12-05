# Paper 3, exploratory (H3DSB's planned exploratory analyses, item 3): the share of choices on each deck in blocks of
# 20 trials, observed against people simulated from the models (Lin et al., 2022, found their models mispredicted
# decks A and B on this check). Set before it is run (notes/paper3_notes.md, "Before writing", December 5, 2026).
# Models, each person simulated from their own fold-1 fit with a group prior (as HKAR9's R1-R3 and script 66i):
#   ORL + alpha (script 54), NOVA (script 54) and NOVA + habit (script 66b).
# Both samples (horstmann, replication438). 20 simulated samples per model and sample (fixed seeds). Each outcome is
# dealt as in script 66i: for a study whose decks are fixed sequences (agreement > .9 on every deck, measured as in
# script 66i), the deck's next card in that study's order; otherwise, and past the end of a known sequence, a card drawn
# at random from those observed on that deck in that study.
# Printed, per sample (and per payoff scheme in the replication sample): the observed share on each deck in each block,
# each model's mean simulated share and the 2.5-97.5% range of the 20 simulations, and * where the observed share lies
# outside that range. Described only; nothing is tested.
# Usage (from the project folder): Rscript scripts/69_block_rates.R > output/pooled/block_rates.txt
source("scripts/43_prereg_data.R")
source("scripts/66_nova_variants.R")                     # NOVA and NOVA + habit (also scripts 50 and 43b)
n_sims <- 20
seeds <- c(orl_alpha = 6900, nova = 6920, nova_habit = 6940)
cat("Paper 3, exploratory: deck shares in blocks of 20 trials, observed against simulated (scripts/69_block_rates.R)",
    format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")

# One simulated person: NOVA's updates (script 66i's sim_person); ORL + alpha is NOVA with Q0 = 0 and D = 1
sim_person <- function(par, pool, habit, deck_seq = NULL) {
  Arew <- par[1]; Apun <- par[2]; K <- 3^par[3] - 1
  betaF <- par[4]; betaP <- par[5]; alpha <- par[6]; Q0 <- par[7]; D <- par[8]
  betaH <- if (habit) par[9] else 0
  Ev <- rep(Q0, 4)
  EF <- PS <- H <- c(0, 0, 0, 0)
  dealt <- c(0, 0, 0, 0)
  choice <- rep(NA, 100)
  for (t in 1:100) {
    V <- Ev + EF * betaF + PS * betaP + H * betaH
    p <- exp(V - max(V)); p <- p / sum(p)
    j <- sample.int(4, 1, prob = p)
    dealt[j] <- dealt[j] + 1
    card <- if (!is.null(deck_seq) && dealt[j] <= nrow(deck_seq[[j]])) deck_seq[[j]][dealt[j], ] else
      pool[[j]][sample.int(nrow(pool[[j]]), 1), ]
    choice[t] <- j
    x <- (card[1] + card[2]) / 100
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
  choice
}
# Check: with Q0 = 0 and D = 1, script 50's hybrid is ORL + alpha (script 50 checks this against script 35 on source)

shares <- function(ch) {                                 # deck x block (blocks of 20 trials)
  sapply(1:5, function(b) tabulate(ch[, (b - 1) * 20 + 1:20], 4) / (nrow(ch) * 20))
}

for (data in c("horstmann", "replication438")) {
  d <- load_kept(data)
  n <- nrow(d$choice)
  studies <- unique(d$study)
  # Fixed sequences, as in script 66i, Part 1
  seqs <- list(); fixed <- c()
  for (s in studies) {
    who <- which(d$study == s)
    seqs[[s]] <- list(); ag_deck <- c()
    for (j in 1:4) {
      dr <- lapply(who, function(i) { t <- which(d$choice[i, ] == j); cbind(d$win[i, t], d$loss[i, t]) })
      kmax <- max(sapply(dr, nrow))
      modal <- matrix(NA, kmax, 2); ag <- rep(NA, kmax); cnt <- rep(0, kmax)
      for (k in seq_len(kmax)) {
        cards <- do.call(rbind, lapply(dr, function(x) if (nrow(x) >= k) x[k, ] else NULL))
        if (is.null(cards)) next
        key <- paste(cards[, 1], cards[, 2])
        top <- names(which.max(table(key)))
        modal[k, ] <- cards[match(top, key), ]
        ag[k] <- mean(key == top); cnt[k] <- nrow(cards)
      }
      ok <- cnt >= 5
      ag_deck[j] <- if (any(ok)) weighted.mean(ag[ok], cnt[ok]) else NA
      seqs[[s]][[j]] <- modal[cnt >= 2 & !is.na(modal[, 1]), , drop = FALSE]
    }
    fixed[s] <- all(ag_deck > .9, na.rm = TRUE)
  }
  pools <- lapply(setNames(studies, studies), function(s) lapply(1:4, function(j) {
    r <- which(d$study == s); sel <- d$choice[r, , drop = FALSE] == j
    cbind(d$win[r, , drop = FALSE][sel], d$loss[r, , drop = FALSE][sel])
  }))
  fit_of <- function(model) {
    f <- readRDS(sprintf("output/pooled/cv/%s/%s_fold01.rds", data, model))$fit
    f <- f[order(f$subj), ]
    stopifnot(identical(as.integer(f$subj), as.integer(d$kept)))
    p <- as.matrix(f[, if (model == "nova") nova_names else if (model == "nova_habit") nova_variants$nova_habit$names else
      c("Arew", "Apun", "Kprime", "betaF", "betaP", "alpha")])
    if (model == "orl_alpha") p <- cbind(p, Q0 = 0, D = 1)
    p
  }
  sims <- list()
  for (m in names(seeds)) {
    par <- fit_of(m)
    sims[[m]] <- lapply(seq_len(n_sims), function(r) {
      set.seed(seeds[[m]] + r)
      t(sapply(1:n, function(i) sim_person(par[i, ], pools[[d$study[i]]], m == "nova_habit",
                                           if (fixed[[d$study[i]]]) seqs[[d$study[i]]] else NULL)))
    })
  }
  groups <- list(all = rep(TRUE, n))
  if (length(unique(d$scheme)) > 1) for (sc in sort(unique(d$scheme))) groups[[paste("scheme", sc)]] <- d$scheme == sc
  cat(sprintf("\n%s\n%s: %d people; decks dealt in order (fixed sequences): %s\n", strrep("=", 100), data, n,
              if (any(fixed)) paste(names(fixed)[fixed], collapse = ", ") else "none"))
  for (g in names(groups)) {
    w <- groups[[g]]
    obs <- shares(d$choice[w, , drop = FALSE])
    cat(sprintf("\n%s (%d people). Share of choices on each deck, trials 1-20, 21-40, 41-60, 61-80, 81-100:\n", g, sum(w)))
    for (j in 1:4) {
      cat(sprintf("  deck %s  observed  %s\n", c("A", "B", "C", "D")[j], paste(sprintf("%6.3f ", obs[j, ]), collapse = "  ")))
      for (m in names(seeds)) {
        s <- sapply(sims[[m]], function(ch) shares(ch[w, , drop = FALSE])[j, ])   # block x simulation
        lo <- apply(s, 1, quantile, .025); hi <- apply(s, 1, quantile, .975); mn <- rowMeans(s)
        flag <- ifelse(obs[j, ] < lo | obs[j, ] > hi, "*", " ")
        cat(sprintf("          %-11s %s\n", m, paste(sprintf("%6.3f%s", mn, flag), collapse = "  ")))
      }
    }
  }
}
cat("\n* = the observed share lies outside the 2.5-97.5% range of the 20 simulations from that model.\n")
