#!/bin/bash
#PBS -N igt_nova_variants
#PBS -J 0-39
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, the changes to NOVA (scripts 66 and 66b): pooled fits, ten folds each, one core per job.
#   Build sample (replication438, the default): NOVA refit, NOVA + habit, NOVA + loss chaser and NOVA + both,
#     4 models x 10 folds = 40 jobs.                 Submit: qsub kodiak/nova_variants.sh
#   Test sample (horstmann; predictions/paper3_habit.md): NOVA refit and NOVA + habit, 2 x 10 = 20 jobs.
#                                                     Submit: qsub -v DATA=horstmann -J 0-19 kodiak/nova_variants.sh
# A fit already saved is skipped, so the array can be submitted again after a failure.
# Submit from the project folder, after git pull. Afterwards, copy output/pooled/cv/<data>/nova_*_fold*.rds to the Mac
# and run scripts/66c there. Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
module load R/4.5.2
mkdir -p logs
DATA=${DATA:-replication438}
if [ "$DATA" = horstmann ]; then
  MODELS=(nova_refit nova_habit)
  LOG=logs/nova_variants_horstmann
else
  MODELS=(nova_refit nova_habit nova_chase nova_both)
  LOG=logs/nova_variants
fi
M=${MODELS[$((PBS_ARRAY_INDEX / 10))]}
F=$((PBS_ARRAY_INDEX % 10 + 1))
[ -n "$M" ] || exit 0
OUT=$(printf "output/pooled/cv/%s/%s_fold%02d.rds" $DATA $M $F)
[ -f "$OUT" ] && exit 0
Rscript scripts/66b_nova_variants_cv.R $DATA $M $F > ${LOG}_${M}_${F}.log 2>&1
