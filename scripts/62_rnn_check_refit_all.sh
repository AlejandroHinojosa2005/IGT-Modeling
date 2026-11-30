#!/bin/bash
# Runs scripts/62_rnn_check_refit.R for one set, folds 1-10 in order, skipping folds already finished. A stopped run
# resumes inside the fold where it stopped. Usage (from the project folder): bash scripts/62_rnn_check_refit_all.sh <pvl|nova>
for f in 1 2 3 4 5 6 7 8 9 10; do
  out=$(printf "output/rnn/refit/%s_fold%02d.csv" "$1" "$f")
  [ -f "$out" ] && continue
  Rscript scripts/62_rnn_check_refit.R "$1" "$f" || exit 1
  echo "$(date '+%H:%M')  refit $1 fold $f done"
done
