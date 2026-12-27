# Paper 4, for the registered scoring (scripts/97_p4_score.py, step igt): one file with the disclosed IGT choices and the
# forward predictions of NOVA and win-stay/lose-shift from paper 3, so that no model has to be fitted again. Written December 27, 2026.
# People: Horstmann (162) and the replication sample without the two repeated records (438), as in script 43.
# Predictions (script 57): each choice from the earlier ones, under a group prior from the other sample
# (output/forward/horstmann_prior-replication438 and output/forward/replication).
# Writes data-raw/p4_igt.csv (never pushed): sample, subj, trial, choice, win, loss, lp_nova, lp_wsls (NA on trial 1).
# Usage (from the project folder, only after the registration): Rscript scripts/97b_p4_igt_csv.R
source("scripts/43_prereg_data.R")
forward <- function(folder, model) {
  files <- list.files(file.path("output/forward", folder), sprintf("^%s_part[0-9]+\\.rds$", model), full.names = TRUE)
  stopifnot(length(files) > 0)
  lp <- do.call(rbind, lapply(files, function(f) { x <- readRDS(f); stopifnot(x$model == model, ncol(x$lp) == 99); x$lp }))
  stopifnot(!anyDuplicated(rownames(lp)), !anyNA(lp))
  lp
}
one <- function(sample, folder) {
  d <- load_set(sample)
  n <- nrow(d$choice)
  keep <- if (sample == "replication") setdiff(seq_len(n), duplicate_rows) else seq_len(n)
  nova <- forward(folder, "nova")
  wsls <- forward(folder, "wsls")
  stopifnot(as.character(keep) %in% rownames(nova), as.character(keep) %in% rownames(wsls))
  add <- function(lp) as.vector(t(cbind(NA, lp[as.character(keep), , drop = FALSE])))
  data.frame(sample = sample, subj = rep(keep, each = 100), trial = rep(1:100, length(keep)),
             choice = as.vector(t(d$choice[keep, ])), win = as.vector(t(d$win[keep, ])), loss = as.vector(t(d$loss[keep, ])),
             lp_nova = add(nova), lp_wsls = add(wsls))
}
out <- rbind(one("horstmann", "horstmann_prior-replication438"), one("replication", "replication"))
people <- table(out$sample[out$trial == 1])
print(people)
stopifnot(people[["horstmann"]] == 162, people[["replication"]] == 438, all(out$choice %in% 1:4))
write.csv(out, "data-raw/p4_igt.csv", row.names = FALSE)
cat("Written: data-raw/p4_igt.csv\n")
