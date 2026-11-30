#!/bin/bash
# Paper 3, check on simulated players: everything after the network rounds, on the Mac. Waits until rnn/run_mac.sh has
# finished, then refits NOVA to the NOVA players with paper 2's ten folds (scripts/62_rnn_check_refit.R; five R
# processes, two folds each, resuming any fold already started), then scores the check (rnn/score_check.py).
# Keeps the Mac awake throughout. Usage (from the project folder):
#   nohup bash rnn/finish_mac.sh > logs/rnn_finish.out 2>&1 &
# Results: output/rnn/check_results.txt (and .json); progress: tail logs/rnn_finish.out
cd "$(dirname "$0")/.." || exit 1
caffeinate -is bash -c '
  while pgrep -f "^bash rnn/run_mac.sh" > /dev/null; do sleep 300; done
  echo "$(date "+%a %H:%M")  network rounds finished; NOVA refit starting"
  for pair in "1 2" "3 4" "5 6" "7 8" "9 10"; do
    ( for f in $pair; do
        out=$(printf "output/rnn/refit/nova_fold%02d.csv" $f)
        [ -f "$out" ] || Rscript scripts/62_rnn_check_refit.R nova $f > "logs/rnn_refit_nova_$f.log" 2>&1
        echo "$(date "+%a %H:%M")  refit nova fold $f: $([ -f "$out" ] && echo done || echo FAILED)"
      done ) &
  done
  wait
  source rnn/.venv/bin/activate
  python3 rnn/score_check.py > output/rnn/check_results.txt 2>&1
  echo "$(date "+%a %H:%M")  scored: output/rnn/check_results.txt"
'
