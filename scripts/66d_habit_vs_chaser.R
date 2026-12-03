# Paper 3, exploratory, build sample (replication438): does habit take over the loss chaser's job?
# After the choice rule (scripts/66c) chose NOVA + habit and dropped the loss chaser, this asks why, on the same
# held-out choices as script 65 (trials 2-100, each predicted by the fold fit that never saw it):
#   1. NOVA under-predicts staying after losses (script 65). For each situation (the deck and outcome of the trial
#      before, and the third of the session), how much of that miss does each change close: the share that stayed
#      against the mean predicted probability of staying under NOVA, NOVA + habit, NOVA + loss chaser and NOVA + both.
#   2. Where each change gains on NOVA (summed log-probability of the choice made), beside the student networks' gain
#      (H3DSB's N1, from output/rnn/real/<data>_heldout.csv) and the loss chaser's gain on top of habit (both - habit).
#   3. Per participant: the loss chaser on top of habit (both - habit) as a z test, described only (the choice rule did
#      not test it); and whether the people habit helps are the people the students help (correlation across people).
# Each model's probabilities are recomputed from its fold fits (script 54 for NOVA, script 66b for the changes) and
# checked against the held-out log-probabilities those scripts saved.
# Usage (from the project folder):
#   Rscript scripts/66d_habit_vs_chaser.R replication438 > output/pooled/habit_vs_chaser_replication438.txt
source("scripts/43_prereg_data.R")
source("scripts/66_nova_variants.R")
data_name <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(data_name %in% c("replication438", "horstmann"))
d <- load_kept(data_name)
n <- nrow(d$choice)
rows <- readRDS(sprintf("output/prereg/stacking_%s.rds", data_name))$rows   # trials 2-100, participant by participant

# Full predicted probabilities (people's trials x decks) of NOVA with or without habit and the loss chaser
# (the same updates as scripts/66's nova_plus_lp, returning every deck's probability)
model_probs <- function(par, choice, win, loss, habit = FALSE, chase = FALSE) {
  Arew <- par[1]; Apun <- par[2]; K <- 3^par[3] - 1
  betaF <- par[4]; betaP <- par[5]; alpha <- par[6]; Q0 <- par[7]; D <- par[8]
  betaH <- if (habit) par[9] else 0
  betaL <- if (chase) par[9 + habit] else 0
  Ev <- rep(Q0, 4)
  EF <- PS <- H <- L <- c(0, 0, 0, 0)
  P <- matrix(NA, length(choice), 4)
  for (t in seq_along(choice)) {
    j <- choice[t]
    V <- Ev + EF * betaF + PS * betaP + H * betaH + L * betaL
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
    H[j] <- H[j] + 1 / 100
    L <- c(0, 0, 0, 0)
    if (x < 0) L[j] <- 1
  }
  P
}
specs <- list(nova       = list(names = nova_names, habit = FALSE, chase = FALSE),
              nova_habit = list(names = nova_variants$nova_habit$names, habit = TRUE, chase = FALSE),
              nova_chase = list(names = nova_variants$nova_chase$names, habit = FALSE, chase = TRUE),
              nova_both  = list(names = nova_variants$nova_both$names, habit = TRUE, chase = TRUE))
fold_file <- function(mn, f) sprintf("output/pooled/cv/%s/%s_fold%02d.rds", data_name, mn, f)
specs <- specs[sapply(names(specs), function(mn) all(file.exists(fold_file(mn, 1:10))))]
stopifnot("nova" %in% names(specs))

p_stay <- lp <- matrix(NA, nrow(rows), length(specs), dimnames = list(NULL, names(specs)))
worst <- setNames(rep(0, length(specs)), names(specs))
for (mn in names(specs)) {
  sp <- specs[[mn]]
  for (f in 1:10) {
    r <- readRDS(fold_file(mn, f))
    o <- order(r$fit$subj)
    fit <- r$fit[o, ]
    saved <- r$heldout_lp[o, , drop = FALSE]
    if (is.null(colnames(saved))) colnames(saved) <- test_trials(f)
    stopifnot(identical(as.integer(fit$subj), as.integer(d$kept)))
    for (i in 1:n) {
      P <- model_probs(unlist(fit[i, sp$names]), d$choice[i, ], d$win[i, ], d$loss[i, ], sp$habit, sp$chase)
      k <- which(rows$subj == i & rows$fold == f)
      t <- rows$trial[k]
      p_stay[k, mn] <- P[cbind(t, d$choice[i, t - 1])]
      lp[k, mn] <- log(P[cbind(t, d$choice[i, t])])
      worst[mn] <- max(worst[mn], abs(lp[k, mn] - saved[i, as.character(t)]))
    }
  }
}
cat("Paper 3, exploratory: habit and the loss chaser,", data_name, format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
cat("check, recomputed held-out log-probabilities against the saved ones (largest difference):",
    paste(sprintf("%s %.1g", names(worst), worst), collapse = ", "), "\n")
stopifnot(all(worst < 1e-6))

net_file <- sprintf("output/rnn/real/%s_heldout.csv", data_name)
students <- if (file.exists(net_file)) {
  net <- read.csv(net_file)
  net <- net[match(paste(rows$subj, rows$trial), paste(net$subj, net$trial)), ]
  stopifnot(!anyNA(net$students))
  net$students
} else NULL

prev_deck <- d$choice[cbind(rows$subj, rows$trial - 1)]
prev_net <- d$win[cbind(rows$subj, rows$trial - 1)] + d$loss[cbind(rows$subj, rows$trial - 1)]
x <- data.frame(subj = rows$subj, prev_deck = c("A", "B", "C", "D")[prev_deck],
                outcome = factor(cut(prev_net, c(-Inf, -500, -1, Inf), labels = c("large loss", "small loss", "gain")),
                                 levels = c("gain", "small loss", "large loss")),
                stayed = d$choice[cbind(rows$subj, rows$trial)] == prev_deck,
                third = cut(rows$trial, c(1, 34, 67, 100), labels = c("trials 2-34", "35-67", "68-100")))
short <- c(nova = "NOVA", nova_habit = "habit", nova_chase = "chaser", nova_both = "both")
changes <- setdiff(names(specs), "nova")

stay_table <- function(g) {
  do.call(rbind, lapply(split(seq_len(nrow(x)), g, drop = TRUE), function(k) {
    out <- data.frame(n = length(k), stayed = mean(x$stayed[k]))
    for (mn in names(specs)) out[[short[[mn]]]] <- mean(p_stay[k, mn])
    for (mn in names(specs)) out[[paste0("miss_", short[[mn]])]] <- out$stayed - out[[short[[mn]]]]
    out
  }))
}
gain_table <- function(g) {
  do.call(rbind, lapply(split(seq_len(nrow(x)), g, drop = TRUE), function(k) {
    out <- data.frame(n = length(k))
    if (!is.null(students)) out$students <- sum(students[k] - lp[k, "nova"])
    for (mn in changes) out[[short[[mn]]]] <- sum(lp[k, mn] - lp[k, "nova"])
    if (all(c("nova_both", "nova_habit") %in% changes)) out$both_minus_habit <- sum(lp[k, "nova_both"] - lp[k, "nova_habit"])
    out
  }))
}
show <- function(title, tab) {
  cat("\n", title, "\n", sep = "")
  print(format(tab, digits = 3), right = TRUE)
}

cat("\nPart 1. Staying: the share that stayed with the deck chosen on the trial before, and each model's mean predicted\n",
    "probability of staying (held-out). miss_ = stayed minus predicted (positive = the model under-predicts staying).\n", sep = "")
show("1a. By the outcome of the trial before", stay_table(x$outcome))
show("1b. By the deck and the outcome of the trial before", stay_table(list(x$prev_deck, x$outcome)))
show("1c. By the outcome of the trial before and the third of the session", stay_table(list(x$outcome, x$third)))

cat("\nPart 2. Gain on NOVA, summed log-probability of the choice made (positive = better than NOVA). students: the\n",
    "networks of H3DSB (N1); both_minus_habit: what the loss chaser adds on top of habit.\n", sep = "")
show("2a. By the outcome of the trial before", gain_table(x$outcome))
show("2b. By the deck and the outcome of the trial before", gain_table(list(x$prev_deck, x$outcome)))
show("2c. By the outcome of the trial before and the third of the session", gain_table(list(x$outcome, x$third)))
show("2d. All held-out choices", gain_table(rep("all", nrow(x))))

cat("\nPart 3. Per participant (described, not tested)\n")
per <- function(v) tapply(v, x$subj, sum)
ztest <- function(a, b, label) {
  dd <- per(lp[, a] - lp[, b])
  se <- sd(dd) * sqrt(length(dd))
  cat(sprintf("  %-34s %+8.1f  SE %5.1f  z %5.2f  better for %3d of %3d\n", label, sum(dd), se, sum(dd) / se, sum(dd > 0),
              length(dd)))
}
if ("nova_habit" %in% changes) ztest("nova_habit", "nova", "habit - NOVA")
if ("nova_chase" %in% changes) ztest("nova_chase", "nova", "loss chaser - NOVA")
if (all(c("nova_both", "nova_habit") %in% changes)) ztest("nova_both", "nova_habit", "both - habit (chaser on top of habit)")
if (all(c("nova_both", "nova_chase") %in% changes)) ztest("nova_both", "nova_chase", "both - chaser (habit on top of chaser)")
if (!is.null(students) && "nova_habit" %in% changes) {
  g_students <- per(students - lp[, "nova"])
  g_habit <- per(lp[, "nova_habit"] - lp[, "nova"])
  cat(sprintf("\n  share of the students' edge over NOVA that habit recovers: %.1f / %.1f = %.0f%%\n",
              sum(g_habit), sum(g_students), 100 * sum(g_habit) / sum(g_students)))
  cat(sprintf("  across people, students' gain on NOVA vs habit's gain on NOVA: Pearson r %.2f, Spearman %.2f\n",
              cor(g_students, g_habit), cor(g_students, g_habit, method = "spearman")))
  if ("nova_chase" %in% changes)
    cat(sprintf("  across people, students' gain on NOVA vs the loss chaser's gain on NOVA: Pearson r %.2f, Spearman %.2f\n",
                cor(g_students, per(lp[, "nova_chase"] - lp[, "nova"])),
                cor(g_students, per(lp[, "nova_chase"] - lp[, "nova"]), method = "spearman")))
}
