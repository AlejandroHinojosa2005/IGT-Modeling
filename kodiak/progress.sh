#!/bin/bash
# At-a-glance progress of the Kodiak runs: your jobs in the queue, and how much of each run is saved, as bars.
# Usage, on Kodiak from the project folder:
#   bash kodiak/progress.sh                  once
#   while true; do clear; bash kodiak/progress.sh; sleep 60; done     refreshed every minute until Ctrl-C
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
echo "Paper 3, changes to NOVA (10 folds each; Horstmann once its run has started):"
for D in replication438 horstmann; do
  if [ "$D" = horstmann ]; then
    ls logs/nova_variants_horstmann_*.log >/dev/null 2>&1 || continue
    MS="nova_refit nova_habit"
  else
    MS="nova_refit nova_habit nova_chase nova_both"
  fi
  for M in $MS; do bar "$(count "output/pooled/cv/$D/${M}_fold*.rds")" 10 "$D $M"; done
done
for log in logs/nova_variants_*.log; do
  [ -f "$log" ] || continue
  name=$(basename "$log" .log); name=${name#nova_variants_}
  D=replication438
  case $name in horstmann_*) D=horstmann; name=${name#horstmann_} ;; esac
  out=$(printf "output/pooled/cv/%s/%s_fold%02d.rds" "$D" "${name%_*}" "${name##*_}")
  [ -f "$out" ] && continue
  last=$(grep '^round' "$log" | tail -n 1)
  [ -n "$last" ] && printf "    running %-28s %s\n" "$D ${name%_*} ${name##*_}" "$last"
done

if [ -d output/sim ] || ls logs/recovery_*.log >/dev/null 2>&1; then
  echo
  echo "Paper 3, checks on simulated data (10 folds each):"
  for S in sim_habit sim_nova; do
    for M in nova nova_habit; do bar "$(count "output/pooled/cv/$S/${M}_fold*.rds")" 10 "$S $M"; done
  done
  for log in logs/recovery_sim_*.log; do
    [ -f "$log" ] || continue
    name=$(basename "$log" .log); name=${name#recovery_}
    S=$(echo "$name" | cut -d_ -f1-2); rest=${name#${S}_}
    out=$(printf "output/pooled/cv/%s/%s_fold%02d.rds" "$S" "${rest%_*}" "${rest##*_}")
    [ -f "$out" ] && continue
    last=$(grep '^round' "$log" | tail -n 1)
    [ -n "$last" ] && printf "    running %-28s %s\n" "$S ${rest%_*} ${rest##*_}" "$last"
  done
fi

echo
echo "Paper 3, the networks on the real choices:"
bar "$(count 'output/rnn/real/*/round_*.npz')" 20 "held-out rounds"
bar "$(count 'output/rnn/forward/*_to_*.npz')" 2 "forward networks"
