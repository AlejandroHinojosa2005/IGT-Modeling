#!/bin/bash
# Paper 3, check on simulated players, on the Mac: runs every round of rnn/run_check.py that is not saved yet
# (3 sets x 10 rounds), WORKERS rounds at a time with THREADS threads each, and keeps the Mac awake while it runs.
# Rounds 2-10 go first, round 1 last (round 1 was run in the cloud; once its file is copied in, it is skipped).
# Each round logs to logs/rnn_check_<set>_<round>.log; logs/rnn_queue.log gets a line as each round ends.
# Usage (from the project folder, with the Stan queue paused):
#   nohup bash rnn/run_mac.sh 4 2 > logs/rnn_mac.out 2>&1 &
# Progress: cat logs/rnn_queue.log     Stop: pkill -f "rnn/run_check.py"; pkill -f "rnn/run_mac.sh"
cd "$(dirname "$0")/.." || exit 1
WORKERS=${1:-4}
THREADS=${2:-2}
source rnn/.venv/bin/activate || exit 1
mkdir -p logs
echo "$(date '+%a %b %d %H:%M')  started: $WORKERS rounds at a time, $THREADS threads each, $(python3 -c 'import torch; print("torch", torch.__version__)')" >> logs/rnn_queue.log
for r in 2 3 4 5 6 7 8 9 10 1; do
  for s in pvl random nova; do
    [ -f "output/rnn/check/$s/round_$(printf %02d $r).npz" ] || echo "$s $r"
  done
done | caffeinate -is xargs -P "$WORKERS" -L 1 bash -c \
  'python3 rnn/run_check.py "$0" --rounds "$1" --threads '"$THREADS"' > "logs/rnn_check_$0_$1.log" 2>&1; rc=$?;
   echo "$(date "+%a %b %d %H:%M")  done $0 round $1 (exit $rc)" >> logs/rnn_queue.log'
echo "$(date '+%a %b %d %H:%M')  all rounds ended" >> logs/rnn_queue.log
