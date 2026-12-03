#!/bin/bash
# Paper 3 on Kodiak: the checks on simulated data (R1-R3 in predictions/paper3_habit.md), chained:
#   simulate (1 job, skipped if the samples exist) -> NOVA (20 jobs) -> NOVA + habit (20 jobs, once every NOVA job has
#   ended; a habit job whose NOVA fit is missing stops with a message)
# Usage (from the project folder, after git pull): bash kodiak/recovery_submit.sh
# After a failure or the time limit, run the same command again: finished fits are skipped, stopped ones carry on.
# Afterwards, copy output/sim/*.rds and output/pooled/cv/sim_*/ to the Mac and run
#   Rscript scripts/66e_recovery.R score > output/pooled/recovery_checks.txt
# Nothing is committed or pushed from Kodiak.
set -e
cd "$(dirname "$0")/.."
if [ -f output/sim/sim_habit.rds ] && [ -f output/sim/sim_nova.rds ]; then
  N=$(qsub -J 0-19 -v STAGE=nova kodiak/recovery.sh)
  echo "samples already made"
else
  S=$(qsub -v STAGE=simulate kodiak/recovery.sh)
  N=$(qsub -J 0-19 -v STAGE=nova -W depend=afterok:$S kodiak/recovery.sh)
  echo "simulate $S"
fi
H=$(qsub -J 0-19 -v STAGE=habit -W depend=afterany:$N kodiak/recovery.sh)
echo "NOVA $N, NOVA + habit $H"
