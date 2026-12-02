#!/bin/bash
# At-a-glance progress of the Kodiak runs: your jobs in the queue, and how much of each run is saved, as bars.
# Usage, on Kodiak from the project folder:
#   bash kodiak/progress.sh                  once
#   watch -n 60 bash kodiak/progress.sh      refreshed every minute until Ctrl-C
cd "$(dirname "$0")/.." || exit 1

bar() {                                   # bar <done> <total> <label> [note]
  local done=$1 total=$2 width=30 fill=0
  [ "$total" -gt 0 ] && fill=$(( done * width / total ))
  printf "  %-26s [%s%s] %3d/%-3d %s\n" "$3" "$(printf '%*s' $fill '' | tr ' ' '#')" \
    "$(printf '%*s' $((width - fill)) '' | tr ' ' '.')" "$done" "$total" "$4"
}
count() { ls $1 2>/dev/null | grep -v _quick | wc -l | tr -d ' '; }

echo "$(date '+%a %b %d %H:%M')"
echo "Your jobs in the queue (running R, queued Q, waiting on another job H):"
states=$(qstat -t -u "$USER" 2>/dev/null | awk 'NR > 5 && $1 ~ /\[[0-9]+\]/ {print $10}')
if [ -z "$states" ]; then
  echo "  none"
else
  printf "  running %d   queued %d   waiting %d\n" "$(grep -c '^R' <<< "$states")" "$(grep -c '^Q' <<< "$states")" \
    "$(grep -c '^H' <<< "$states")"
fi

echo
echo "Paper 3, changes to NOVA (replication438, 10 folds each):"
for M in nova_refit nova_habit nova_chase nova_both; do
  bar "$(count "output/pooled/cv/replication438/${M}_fold*.rds")" 10 "$M"
done
for log in logs/nova_variants_*.log; do
  [ -f "$log" ] || continue
  name=$(basename "$log" .log); name=${name#nova_variants_}
  out="output/pooled/cv/replication438/$(echo "$name" | sed -E 's/_([0-9]+)$/_fold0\1/; s/fold0([0-9]{2})$/fold\1/').rds"
  [ -f "$out" ] && continue
  last=$(grep '^round' "$log" | tail -n 1)
  [ -n "$last" ] && printf "    running %-16s %s\n" "$name" "$last"
done

echo
echo "Paper 3, the networks on the real choices:"
bar "$(count 'output/rnn/real/*/round_*.npz')" 20 "held-out rounds"
bar "$(count 'output/rnn/forward/*_to_*.npz')" 2 "forward networks"
