# Paper 3, exploratory: can habit take the place of perseverance? Script 118 once more, with fits that start from the whole group prior and go on until they have settled.
# Set December 29, 2026, after script 118's results were in. (Changed the same evening, before its first run: settled fits, as in script 136.)
#
# Script 127 explains the first problem, script 136 the second. Script 118 had both: its two models, and NOVA + habit beside them, started with a spread that left out the uncertainty
# of each person's values, and stopped at .01.
#
# This is script 118 itself, with these changes and nothing else: the group means and spreads that a fit starts from are those that NOVA ended with (a perseverance weight that is
# taken out stays at 0); a fit goes on until a round changes no group mean or spread by .001 (at most 400 rounds); NOVA + habit's fits are the settled ones; its own fits go to
# output/pooled/swap_settled; and the title says so. The models, the rules, the recipe for the made-up players and the tests are script 118's. The paper reports what comes out here,
# and names script 118's verdict if it differs.
#
# Script 134 runs it, inside its view of the project, where NOVA, NOVA + habit and their forward predictions are the settled ones.
# Usage: Rscript scripts/135_paper3_perseverance_fair.R <step> [cores=16] [quick]          steps, in order: check, fit, forward, fake, score
args135 <- commandArgs(trailingOnly = TRUE)
change <- function(src, old, new) { k <- which(grepl(old, src, fixed = TRUE)); if (length(k) != 1) stop("a script has changed: ", old); src[k] <- sub(old, new, src[k], fixed = TRUE); src }
script_115 <- function() {                                 # with script 137's changes
  src <- readLines("scripts/115_paper3_rivals.R")
  src <- change(src, 'root <- if (quick) "output/pooled/rivals_quick" else "output/pooled/rivals"', 'root <- if (quick) "output/pooled/rivals_settled_quick" else "output/pooled/rivals_settled"')
  src <- change(src, 'f <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", name, fold))$fit',
                'f <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", name, fold)); last_prior <<- list(mu = unname(f$mu[nova_names]), var = unname(f$sigma[nova_names])^2); f <- f$fit')
  src <- change(src, "  mu <- colMeans(X)", "  mu <- c(last_prior$mu, colMeans(X)[-(1:8)])          # start has been read by now, so last_prior is this fold's")
  src <- change(src, "  sig2 <- pmax(apply(X, 2, var), 1e-4)", "  sig2 <- c(last_prior$var, rep(1, K - 8))")
  settle(src)
}
settle <- function(src) change(change(src, "  for (r in 1:30) {", "  for (r in 1:400) {"), "    if (change < 0.01) break", "    if (change < 0.001) break")
src118 <- readLines("scripts/118_paper3_perseverance.R")
src118 <- change(src118, 'src <- readLines("scripts/115_paper3_rivals.R")', "src <- script_115()")
src118 <- change(src118, 'root <- if (quick) "output/pooled/swap_quick" else "output/pooled/swap"', 'root <- if (quick) "output/pooled/swap_settled_quick" else "output/pooled/swap_settled"')
src118 <- change(src118, "  mu <- colMeans(X)", "  mu <- c(last_prior$mu, colMeans(X)[-(1:8)]); mu[off] <- 0")
src118 <- change(src118, "  sig2 <- pmax(apply(X, 2, var), 1e-4)", "  sig2 <- c(last_prior$var, rep(1, K - 8))")
src118 <- change(src118, "(scripts/118_paper3_perseverance.R)\", format", "(scripts/135_paper3_perseverance_fair.R: settled fits)\", format")
src118 <- settle(src118)
commandArgs <- function(...) args135
eval(parse(text = src118))
