#!/bin/bash
# Paper 3, outside data (predictions/paper3_outside.md): submits the model fits for one outside sample
# (kodiak/outside_fits.sh), chained, each stage once every job of the one before has ended well:
#   models (140 jobs) -> nova (10 jobs; starts from ORL + alpha's fits) -> pooled (10 jobs; starts from NOVA's fits)
#   -> habit (20 jobs; starts from the pooled NOVA fits)
# Needs data-raw/<data>/<data>.rds (written on the Mac by scripts/67_outside_data.R, copied here; data-raw/ is never
# pushed). The networks are submitted separately: bash kodiak/rnn_outside_submit.sh <data>.
# Usage (from the project folder, after git pull): bash kodiak/outside_fits_submit.sh ahn2014
# A fit already saved is skipped, so after a failure the same command can be run again.
# Afterwards, copy output/prereg/cv/<data>/, output/hybrid/cv/<data>/ and output/pooled/cv/<data>/ back to the Mac.
# Nothing is committed or pushed from Kodiak.
set -e
cd "$(dirname "$0")/.."
DATA=${1:?name the outside data set, e.g. ahn2014}
[ -f data-raw/$DATA/$DATA.rds ] || { echo "data-raw/$DATA/$DATA.rds is missing: copy it from the Mac first" >&2; exit 1; }
M=$(qsub -J 0-139 -v STAGE=models,DATA=$DATA kodiak/outside_fits.sh)
N=$(qsub -J 0-9 -v STAGE=nova,DATA=$DATA -W depend=afterok:$M kodiak/outside_fits.sh)
P=$(qsub -J 0-9 -v STAGE=pooled,DATA=$DATA -W depend=afterok:$N kodiak/outside_fits.sh)
H=$(qsub -J 0-19 -v STAGE=habit,DATA=$DATA -W depend=afterok:$P kodiak/outside_fits.sh)
echo "$DATA: models $M, nova $N, pooled $P, habit $H"
