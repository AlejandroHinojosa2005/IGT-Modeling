# Paper 3, exploratory: habit against its four rivals once more, with fits that start from the whole group prior. Set December 29, 2026, after script
# 115's results were in. Script 127 explains the problem: script 115, like script 66b, started its fits with a spread that left out the uncertainty of each
# person's values. All of its models shared that start, so the comparisons between them were fair, but each model was held back, and not all by as much.
#
# This is script 115 itself, with three changes made below and nothing else: the group means and spreads that a fit starts from are those that script 54's
# NOVA ended with; the results go to output/pooled/rivals_fair; and the title says so. The models, rules, made-up players and tests are script 115's.
# If a verdict of Table 4 changes, the paper reports both.
#
# Usage (from the project folder): Rscript scripts/128_paper3_rivals_fair.R <step> [cores=16] [quick]          steps, in order: fit, forward, fake, score
args128 <- commandArgs(trailingOnly = TRUE)
stopifnot(args128[1] %in% c("fit", "forward", "fake", "score"))
src <- readLines("scripts/115_paper3_rivals.R")
change <- function(src, old, new) { k <- which(grepl(old, src, fixed = TRUE)); if (length(k) != 1) stop("script 115 has changed: ", old); src[k] <- sub(old, new, src[k], fixed = TRUE); src }
src <- change(src, 'root <- if (quick) "output/pooled/rivals_quick" else "output/pooled/rivals"', 'root <- if (quick) "output/pooled/rivals_fair_quick" else "output/pooled/rivals_fair"')
src <- change(src, 'f <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", name, fold))$fit',
              'f <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", name, fold)); last_prior <<- list(mu = unname(f$mu[nova_names]), var = unname(f$sigma[nova_names])^2); f <- f$fit')
src <- change(src, "  mu <- colMeans(X)", "  mu <- c(last_prior$mu, colMeans(X)[-(1:8)])          # start has been read by now, so last_prior is this fold's")
src <- change(src, "  sig2 <- pmax(apply(X, 2, var), 1e-4)", "  sig2 <- c(last_prior$var, rep(1, K - 8))")
src <- change(src, 'cat("Paper 3, exploratory: habit against four rivals (scripts/115_paper3_rivals.R)"', 'cat("Paper 3, exploratory: habit against four rivals, fits that start from the whole group prior (scripts/128_paper3_rivals_fair.R)"')
commandArgs <- function(...) args128
eval(parse(text = src))
