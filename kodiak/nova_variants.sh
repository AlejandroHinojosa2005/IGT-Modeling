#!/bin/bash
#PBS -N igt_nova_variants
#PBS -J 0-39
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, the changes to NOVA (scripts 66 and 66b): pooled fits of NOVA refit, NOVA + habit, NOVA + loss chaser and
# NOVA + both, ten folds each, on the build sample (replication438): 4 models x 10 folds = 40 jobs, one core each.
# A fit already saved is skipped, so the array can be submitted again after a failure.
# Submit (from the project folder, after git pull): qsub kodiak/nova_variants.sh
# Afterwards, copy output/pooled/cv/replication438/nova_*_fold*.rds to the Mac and run scripts/66c there.
# Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
module load R/4.5.2
mkdir -p logs
MODELS=(nova_refit nova_habit nova_chase nova_both)
M=${MODELS[$((PBS_ARRAY_INDEX / 10))]}
F=$((PBS_ARRAY_INDEX % 10 + 1))
OUT=$(printf "output/pooled/cv/replication438/%s_fold%02d.rds" $M $F)
[ -f "$OUT" ] && exit 0
Rscript scripts/66b_nova_variants_cv.R replication438 $M $F > logs/nova_variants_${M}_${F}.log 2>&1
