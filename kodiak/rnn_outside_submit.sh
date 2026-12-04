#!/bin/bash
# Paper 3, outside data (predictions/paper3_outside.md): submits the networks for one outside sample
# (kodiak/rnn_outside.sh), chained:
#   pretrain (1 job; skipped if already saved) -> teacher (10 jobs, once pretraining has ended well)
#   -> students (110 jobs, once every teacher job has ended well) -> assemble and export (1 job, once every student
#   job has ended, well or not)
# Needs output/rnn/real_<data>.csv (the outside sample, written by the script that loads it) and, for pretraining,
# output/rnn/real_horstmann.csv and real_replication438.csv (scripts/63_rnn_real_data.R).
# Usage (from the project folder, after git pull): bash kodiak/rnn_outside_submit.sh ahn2014
# A piece already saved is skipped, so after a failure the same command can be run again.
# Afterwards, copy output/rnn/outside/ back to the Mac. Nothing is committed or pushed from Kodiak.
set -e
cd "$(dirname "$0")/.."
DATA=${1:?name the outside data set, e.g. ahn2014}
[ -f output/rnn/real_$DATA.csv ] || { echo "output/rnn/real_$DATA.csv is missing: run the script that loads $DATA first" >&2; exit 1; }
if [ ! -f output/rnn/real_horstmann.csv ] || [ ! -f output/rnn/real_replication438.csv ]; then
  module load R/4.5.2
  Rscript scripts/63_rnn_real_data.R
fi
if [ -f output/rnn/outside/pretrained_600.pt ]; then
  T=$(qsub -J 0-9 -v STAGE=teacher,DATA=$DATA kodiak/rnn_outside.sh)
  P="(already saved)"
else
  P=$(qsub -v STAGE=pretrain kodiak/rnn_outside.sh)
  T=$(qsub -J 0-9 -v STAGE=teacher,DATA=$DATA -W depend=afterok:$P kodiak/rnn_outside.sh)
fi
S=$(qsub -J 0-109 -v STAGE=students,DATA=$DATA -W depend=afterok:$T kodiak/rnn_outside.sh)
A=$(qsub -v STAGE=assemble,DATA=$DATA -W depend=afterany:$S kodiak/rnn_outside.sh)
echo "$DATA: pretrain $P, teacher $T, students $S, assemble $A"
