#!/bin/bash
# Paper 3 on Kodiak: submits everything the registration runs on the real choices (kodiak/rnn_real.sh), chained:
#   held-out:  teacher (20 jobs) -> students (220 jobs, once every teacher job has ended well)
#              -> assemble (2 jobs, once every student job has ended, well or not)
#   forward:   train (24 jobs, at the same time) -> assemble (2 jobs, once every training job has ended)
# Before the first submission, once: bash kodiak/rnn_setup.sh (the Python environment).
# Usage (from the project folder, after git pull): bash kodiak/rnn_real_submit.sh
# A piece already saved is skipped, so after a failure the same command can be run again.
# Afterwards, copy output/rnn/real/ and output/rnn/forward/ back to the Mac. Nothing is committed or pushed from Kodiak.
set -e
cd "$(dirname "$0")/.."
if [ ! -f output/rnn/real_horstmann.csv ] || [ ! -f output/rnn/real_replication438.csv ]; then
  module load R/4.5.2
  Rscript scripts/63_rnn_real_data.R
fi
T=$(qsub -J 0-19 -v STAGE=teacher kodiak/rnn_real.sh)
S=$(qsub -J 0-219 -v STAGE=students -W depend=afterok:$T kodiak/rnn_real.sh)
A=$(qsub -J 0-1 -v STAGE=assemble -W depend=afterany:$S kodiak/rnn_real.sh)
F=$(qsub -J 0-23 -v STAGE=forward kodiak/rnn_real.sh)
G=$(qsub -J 0-1 -v STAGE=forward_assemble -W depend=afterany:$F kodiak/rnn_real.sh)
echo "held-out: teacher $T, students $S, assemble $A"
echo "forward:  train $F, assemble $G"
