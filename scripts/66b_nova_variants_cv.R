# Paper 3: the changes to NOVA (script 66) fit with a group prior, in the same ten-fold cross-validation and the same
# way as script 54 fit NOVA (empirical Bayes: expectation-maximization with a Laplace approximation; fold f holds out
# trials f, f + 10, ..., f + 90; held-out outcomes still update the model, but only held-out choices are scored).
# The only differences from script 54:
#   - starting points: each person's pooled NOVA fit for the same fold (script 54, output/pooled/cv/<data>/
#     nova_foldXX.rds), with betaH and betaL starting at 0, so every variant starts from NOVA itself;
#   - the starting prior for betaH and betaL: mean 0 and sd 1 on the unbounded scale (their starts are all 0, so their
#     spread cannot be used, and a prior with no spread would hold them at 0).
# "nova_refit" fits NOVA itself the same way, as a baseline for the variants.
# Build sample: replication438 (notes/paper3_notes.md). Horstmann is the test sample, fit only after the addendum.
# Outside data: ahn2014 (predictions/paper3_outside.md, https://doi.org/10.17605/OSF.IO/KVMXS), fit as Horstmann was.
# Saves output/pooled/cv/<data>/<model>_foldXX.rds in script 54's format.
# Usage (from the project folder): Rscript scripts/66b_nova_variants_cv.R <data> <model> <fold> [quick]
#   model: nova_refit, nova_habit, nova_chase or nova_both; quick: the first 12 participants and 3 rounds (a test)
args <- commandArgs(trailingOnly = TRUE)
data_name <- args[1]
model <- args[2]
fold <- as.integer(args[3])
quick <- "quick" %in% args
stopifnot(data_name %in% c("replication438", "horstmann", "ahn2014"), fold %in% 1:10)

source("scripts/43_prereg_data.R")
source("scripts/66_nova_variants.R")                     # also loads scripts 50 and 43b; checks the variants
m <- nova_variants[[model]]
stopifnot(!is.null(m))
src <- cv_source(data_name)
d <- load_set(src)
who <- which(keep_of(data_name, d$study))               # rows of the source data set
if (quick) who <- head(who, 12)

# Starting points: the pooled NOVA fit for this fold (script 54), extras at 0
nova_fit <- readRDS(sprintf("output/pooled/cv/%s/nova_fold%02d.rds", data_name, fold))$fit
nova_fit <- nova_fit[match(who, nova_fit$subj), ]
stopifnot(identical(as.integer(nova_fit$subj), as.integer(who)))
extras <- setdiff(m$names, nova_names)
start <- cbind(nova_fit[, nova_names], matrix(0, length(who), length(extras), dimnames = list(NULL, extras)))

lo <- m$lower; hi <- m$upper; K <- length(lo)
to_x <- function(p) qlogis(pmin(pmax((p - lo) / (hi - lo), 1e-4), 1 - 1e-4))
to_p <- function(x) lo + (hi - lo) * plogis(x)

test <- test_trials(fold)
train <- !(1:100 %in% test)
nll <- function(x, i) -sum(m$lp(to_p(x), d$choice[i, ], d$win[i, ], d$loss[i, ])[train])

X <- t(sapply(seq_along(who), function(k) to_x(unlist(start[k, m$names]))))
mu <- colMeans(X)
sig2 <- pmax(apply(X, 2, var), 1e-4)
sig2[m$names %in% extras] <- 1
V <- matrix(NA, length(who), K)
conv <- rep(NA, length(who))
rounds <- if (quick) 3 else 30
t0 <- Sys.time()
for (r in 1:rounds) {
  for (k in seq_along(who)) {                           # E-step: each person's best fit under the group prior
    i <- who[k]
    obj <- function(x) nll(x, i) + sum((x - mu)^2 / (2 * sig2))
    f <- optim(X[k, ], obj, method = "BFGS", control = list(maxit = 500))
    X[k, ] <- f$par
    conv[k] <- f$convergence
    H <- tryCatch(optimHess(f$par, obj), error = function(e) diag(1 / sig2))
    v <- tryCatch(diag(solve(H)), error = function(e) 1 / pmax(diag(H), 1e-6))
    V[k, ] <- pmin(pmax(v, 0), 100)
  }
  mu_new <- colMeans(X)                                 # M-step: the group prior
  sig2_new <- pmax(colMeans(X^2 + V) - mu_new^2, 1e-4)
  change <- max(abs(mu_new - mu), abs(sqrt(sig2_new) - sqrt(sig2)))
  mu <- mu_new; sig2 <- sig2_new
  cat(sprintf("round %d: largest change %.4f (%.1f min)\n", r, change, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  if (change < 0.01) break
}

# Held-out predictions with the pooled fits
res <- data.frame(subj = who)
res[c(m$names, "train_nll", "heldout_ll", "conv")] <- NA
heldout_lp <- matrix(NA, length(who), length(test), dimnames = list(NULL, test))
for (k in seq_along(who)) {
  i <- who[k]
  p <- to_p(X[k, ])
  lp <- m$lp(p, d$choice[i, ], d$win[i, ], d$loss[i, ])
  res[k, m$names] <- p
  res$train_nll[k] <- -sum(lp[train])
  res$heldout_ll[k] <- sum(lp[!train])
  res$conv[k] <- conv[k]
  heldout_lp[k, ] <- lp[test]
}
out_dir <- file.path("output/pooled/cv", data_name)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
saveRDS(list(fit = res, heldout_lp = heldout_lp, mu = setNames(mu, m$names), sigma = setNames(sqrt(sig2), m$names),
             rounds = r, last_change = change),
        sprintf("%s/%s_fold%02d%s.rds", out_dir, model, fold, if (quick) "_quick" else ""))
table(res$conv)                                         # optimizer codes (0 = converged)
round(rbind(group_mean = to_p(mu), sd_on_logit_scale = sqrt(sig2)), 3)
