# Paper 3, exploratory: do the corrected fits still depend on where they start? Set December 29, 2026, after script 127's results were in.
#
# Script 127 corrected the start of the fits. A critic can still say: the first start was too narrow, so perhaps the new one is too wide, and each gives its own
# answer because the fits stop after a round that changes no group value by .01 or more (or after 30 rounds). A fit that has truly settled does not remember
# its start. So here NOVA and NOVA + habit are fit from both starts, the narrow one of script 66b and the whole one of script 127, and go on until a round changes no
# group mean or spread by .001 or more (at most 400 rounds). Nothing else differs from script 127.
#
# What is reported, whatever comes out:
#   1. For each sample and model: the held-out totals from the two starts, and how many fits had not settled. If the two starts meet, the start no longer matters.
#   2. habit - NOVA with settled fits, from each start, beside script 127's numbers.
#   The numbers in the paper stay script 127's: the right start with the registered stopping rule, the smallest change that removes the flaw. If a settled fit puts
#   habit on the other side of z = 1.645 in a sample, the paper says so beside that number.
#
# Usage (from the project folder): Rscript scripts/136_paper3_settled.R <step> [cores=16]          steps, in order: fit, score
# Every fit is saved as it finishes (output/pooled/settled), so a stopped run goes on where it was.
args136 <- commandArgs(trailingOnly = TRUE)
stopifnot(args136[1] %in% c("fit", "score"))
change <- function(src, old, new) { k <- which(grepl(old, src, fixed = TRUE)); if (length(k) != 1) stop("script 127 has changed: ", old); src[k] <- sub(old, new, src[k], fixed = TRUE); src }
src <- readLines("scripts/127_paper3_fair_start.R")
src <- src[1:(grep("^# -+ steps", src) - 1)]                # script 127's functions, not its steps
src <- change(src, "  for (r in 1:30) {", "  for (r in 1:400) {")
src <- change(src, "    if (change < 0.01) break", "    if (change < 0.001) break")
cores136 <- c(grep("^cores=", args136, value = TRUE), "cores=16")[1]
commandArgs <- function(...) c("score", cores136)
eval(parse(text = src))
rm(commandArgs)
stopifnot(!quick)
settled_file <- function(set, model, start, f) sprintf("output/pooled/settled/%s/%s_%s_fold%02d.rds", set, model, start, f)
start_from <- function(set, start, f) {                     # script 127's start, or script 66b's: the means and spreads of the people's best values alone
  a <- solution(set, "nova", f)
  if (start == "whole") return(a)
  X <- t(apply(a$par, 1, function(p) to_x(mods$refit, p)))
  list(par = a$par, mu = setNames(colMeans(X), nova_names), sd = setNames(sqrt(pmax(apply(X, 2, var), 1e-4)), nova_names))
}

if (args136[1] == "fit") {
  t <- expand.grid(f = folds, start = c("whole", "narrow"), model = c("refit", "habit"), set = samples, stringsAsFactors = FALSE)
  t$file <- mapply(settled_file, t$set, t$model, t$start, t$f)
  t <- t[!file.exists(t$file), ]
  cat(nrow(t), "fits to do\n")
  t0 <- Sys.time()
  out <- parallel::mclapply(seq_len(nrow(t)), function(k) {
    q <- t[k, ]
    r <- fit_fold(mods[[q$model]], people_of(q$set), start_from(q$set, q$start, q$f), q$f)
    dir.create(dirname(q$file), recursive = TRUE, showWarnings = FALSE)
    saveRDS(r, paste0(q$file, ".part")); file.rename(paste0(q$file, ".part"), q$file)
    cat(sprintf("  %s  (%d rounds; %.1f min so far)\n", q$file, r$rounds, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
    TRUE
  }, mc.cores = cores, mc.preschedule = FALSE)
  if (!all(vapply(out, isTRUE, TRUE))) stop("some fits failed; start the script again to go on")
}

if (args136[1] == "score") {
  get <- function(set, model, start) lapply(folds, function(f) readRDS(settled_file(set, model, start, f)))
  held <- function(r) Reduce(`+`, lapply(r, `[[`, "held"))
  line <- function(label, x) { se <- sd(x) * sqrt(length(x)); z <- sum(x) / se
    cat(sprintf("  %-52s %+8.1f  SE %6.1f  z %6.2f  one-sided p %.4f  better for %3d of %3d\n", label, sum(x), se, z, pnorm(-z), sum(x > 0), length(x))) }
  cat("Paper 3, exploratory: fits that go on until they have settled (scripts/136_paper3_settled.R)", format(Sys.time(), "%Y-%m-%d %H:%M"), "\n")
  cat("Held-out log-probability. whole: script 127's start. narrow: script 66b's start. Settled: no group mean or spread moves by .001 in a round.\n")
  for (s in samples) {
    H <- list(); cat("\n", s, "\n", sep = "")
    for (m in c("refit", "habit")) {
      a <- get(s, m, "whole"); b <- get(s, m, "narrow"); H[[m]] <- list(whole = held(a), narrow = held(b))
      sp <- max(mapply(function(x, y) max(abs(sqrt(x$sig2) - sqrt(y$sig2))), a, b))
      cat(sprintf("  %-6s totals: whole %.1f, narrow %.1f, apart %.2f; largest gap between the two spreads of a parameter %.2f; rounds %d to %d; not settled: %d of 20\n", c(refit = "NOVA", habit = "habit")[[m]],
                  sum(H[[m]]$whole), sum(H[[m]]$narrow), sum(H[[m]]$whole) - sum(H[[m]]$narrow), sp, min(sapply(c(a, b), `[[`, "rounds")), max(sapply(c(a, b), `[[`, "rounds")), sum(sapply(c(a, b), `[[`, "last_change") >= .001)))
    }
    line("habit - NOVA, settled, whole start", H$habit$whole - H$refit$whole)
    line("habit - NOVA, settled, narrow start", H$habit$narrow - H$refit$narrow)
    old <- Reduce(`+`, lapply(folds, function(f) { a <- readRDS(old_file(s, "nova", f))$fit; a$heldout_ll[order(a$subj)] }))
    fair <- Reduce(`+`, lapply(folds, function(f) readRDS(fold_file(s, "habit", f))$held))
    line("habit - NOVA, script 127 (the paper's number)", fair - old)
    g <- function(st) mean(sapply(get(s, "habit", st), function(r) to_p(mods$habit, r$mu)[9]))
    cat(sprintf("  group mean of habit's weight, settled: %.2f (whole start), %.2f (narrow start)\n", g("whole"), g("narrow")))
  }
}
