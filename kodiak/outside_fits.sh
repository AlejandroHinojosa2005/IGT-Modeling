#!/bin/bash
#PBS -N igt_outside_fits
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, outside data (predictions/paper3_outside.md; https://doi.org/10.17605/OSF.IO/KVMXS): the model fits for one
# outside sample, one fit per job, with the pool's scripts unchanged. Submitted by kodiak/outside_fits_submit.sh, which
# sets STAGE, DATA and the array:
#   models  140 jobs: the seven fitted models of paper 2 x 10 folds x 2 halves of the people (script 45; it cannot
#            take one part)
#   nova     10 jobs: NOVA fit to each participant, one job per fold                       (script 50b)
#   pooled   10 jobs: NOVA with a group prior                                              (script 54)
#   habit    20 jobs: NOVA refit and NOVA + habit with a group prior                       (script 66b)
# A fit already saved is skipped, so a stage can be submitted again after a failure.
# Logs: logs/outside_*.log. Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
module load R/4.5.2
mkdir -p logs
i=${PBS_ARRAY_INDEX:-0}
case "$STAGE" in
  models)
    MODELS=(orl variant orl_alpha variant_alpha vse vse_split eef)
    M=${MODELS[$((i / 20))]}; F=$((i / 2 % 10 + 1)); PART=$((i % 2 + 1))
    OUT=$(printf "output/prereg/cv/%s/%s_fold%02d_part%d.rds" $DATA $M $F $PART)
    [ -f "$OUT" ] && exit 0
    Rscript scripts/45_prereg_cv.R $DATA $M $F $PART 2 > logs/outside_${DATA}_${M}_${F}_${PART}.log 2>&1 ;;
  nova)
    F=$((i + 1))
    OUT=$(printf "output/hybrid/cv/%s/hybrid_fold%02d_part1.rds" $DATA $F)
    [ -f "$OUT" ] && exit 0
    Rscript scripts/50b_hybrid_cv.R $DATA hybrid $F 1 1 > logs/outside_${DATA}_nova_${F}.log 2>&1 ;;
  pooled)
    F=$((i + 1))
    OUT=$(printf "output/pooled/cv/%s/nova_fold%02d.rds" $DATA $F)
    [ -f "$OUT" ] && exit 0
    Rscript scripts/54_pooled_cv.R $DATA nova $F > logs/outside_${DATA}_pooled_nova_${F}.log 2>&1 ;;
  habit)
    MODELS=(nova_refit nova_habit)
    M=${MODELS[$((i / 10))]}; F=$((i % 10 + 1))
    OUT=$(printf "output/pooled/cv/%s/%s_fold%02d.rds" $DATA $M $F)
    [ -f "$OUT" ] && exit 0
    Rscript scripts/66b_nova_variants_cv.R $DATA $M $F > logs/outside_${DATA}_${M}_${F}.log 2>&1 ;;
  *)
    echo "STAGE must be models, nova, pooled or habit" >&2; exit 1 ;;
esac
