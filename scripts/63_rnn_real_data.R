# Paper 3 (registration https://doi.org/10.17605/OSF.IO/H3DSB): the real choices for the network code (rnn/run_real.py,
# rnn/run_forward.py), with the samples as the registration defines them: Horstmann (N = 162) and the replication
# sample without the second record of each repeated pair (N = 438; script 43's "replication438").
# Writes output/rnn/real_<data>.csv: player, trial, choice (1-4), win, loss (in dollars, losses negative), study.
# Git ignores these files: they are the raw data in another form, and data-raw/ is never pushed.
# Usage (from the project folder): Rscript scripts/63_rnn_real_data.R
source("scripts/43_prereg_data.R")
expected <- c(horstmann = 162, replication438 = 438)
dir.create("output/rnn", showWarnings = FALSE)
for (name in names(expected)) {
  d <- load_kept(name)
  n <- nrow(d$choice)
  stopifnot(n == expected[[name]], all(d$choice %in% 1:4), !anyNA(d$win), !anyNA(d$loss))
  out <- data.frame(player = rep(seq_len(n), each = 100), trial = rep(1:100, n),
                    choice = as.vector(t(d$choice)), win = as.vector(t(d$win)), loss = as.vector(t(d$loss)),
                    study = rep(d$study, each = 100))
  write.csv(out, sprintf("output/rnn/real_%s.csv", name), row.names = FALSE)
  cat(sprintf("%s: %d participants, written to output/rnn/real_%s.csv\n", name, n, name))
}
