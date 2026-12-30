# Paper 3, exploratory: habit against its four rivals, with fits that have settled. Set December 29, 2026, after script 128's results were in and before any settled fit was made.
#
# Script 128 gave habit and its rivals the right start, but its fits still stopped after a round that changed no group value by .01. An outside review asked whether a close rival,
# fixed likings above all, was held back by that. Here every model goes on until a round changes no group mean or spread by .001 (at most 400 rounds), as in script 136.
#
# This is script 115 itself, with these changes and nothing else: a fit starts from the group means and spreads that NOVA ended with; it stops as said; NOVA is the settled one
# (script 134's view holds it); NOVA + habit's fits to the three samples are script 136's; the results go to output/pooled/rivals_settled; and the title says so. The models, the
# rules, the recipe for the made-up players and the tests are script 115's. Table 4 of the paper uses these numbers, whatever comes out. If a verdict changes, the paper says so.
#
# Script 134 runs it, inside its view of the project. Usage: Rscript scripts/137_paper3_rivals_settled.R <step> [cores=16] [quick]          steps, in order: fit, forward, fake, score
args137 <- commandArgs(trailingOnly = TRUE)
stopifnot(args137[1] %in% c("fit", "forward", "fake", "score"))
src <- readLines("scripts/115_paper3_rivals.R")
change <- function(src, old, new) { k <- which(grepl(old, src, fixed = TRUE)); if (length(k) != 1) stop("script 115 has changed: ", old); src[k] <- sub(old, new, src[k], fixed = TRUE); src }
src <- change(src, 'root <- if (quick) "output/pooled/rivals_quick" else "output/pooled/rivals"', 'root <- if (quick) "output/pooled/rivals_settled_quick" else "output/pooled/rivals_settled"')
src <- change(src, 'f <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", name, fold))$fit',
              'f <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", name, fold)); last_prior <<- list(mu = unname(f$mu[nova_names]), var = unname(f$sigma[nova_names])^2); f <- f$fit')
src <- change(src, "  mu <- colMeans(X)", "  mu <- c(last_prior$mu, colMeans(X)[-(1:8)])          # start has been read by now, so last_prior is this fold's")
src <- change(src, "  sig2 <- pmax(apply(X, 2, var), 1e-4)", "  sig2 <- c(last_prior$var, rep(1, K - 8))")
src <- change(src, "  for (r in 1:30) {", "  for (r in 1:400) {")
src <- change(src, "    if (change < 0.01) break", "    if (change < 0.001) break")
src <- change(src, 'cat("Paper 3, exploratory: habit against four rivals (scripts/115_paper3_rivals.R)"', 'cat("Paper 3, exploratory: habit against four rivals, settled fits (scripts/137_paper3_rivals_settled.R)"')
commandArgs <- function(...) args137
eval(parse(text = src))
