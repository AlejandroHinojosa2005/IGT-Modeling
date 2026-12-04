#!/bin/bash
# Paper 3, reading the networks: submits kodiak/rnn_read.sh, training (6 jobs) then reading (1 job).
# Usage (from the project folder on Kodiak, after bash kodiak/pull.sh): bash kodiak/rnn_read_submit.sh
# Afterwards, copy output/rnn/read/ back to the Mac. Nothing is committed or pushed from Kodiak.
set -e
cd "$(dirname "$0")/.."
T=$(qsub -J 0-5 -v STAGE=train kodiak/rnn_read.sh)
R=$(qsub -v STAGE=read -W depend=afterany:$T kodiak/rnn_read.sh)
echo "reading the networks: train $T, read $R"
