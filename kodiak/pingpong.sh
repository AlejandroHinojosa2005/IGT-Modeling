#!/bin/bash
#PBS -N igt_pingpong
#PBS -J 0-19
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, Ping Pong (scripts 68 and 68b): pooled fits, ten folds each, one core per job.
#   Build sample (replication438, the default): the choice kernel and Ping Pong, 2 models x 10 folds = 20 jobs.
#     Submit: qsub kodiak/pingpong.sh
#   Test data (only after predictions/paper3_pingpong.md is registered): qsub -v DATA=ahn2014 kodiak/pingpong.sh
# Needs output/pooled/cv/<data>/nova_habit_fold*.rds (script 66b) on Kodiak: each fit starts from them.
# A fit already saved is skipped, so the array can be submitted again after a failure.
# Submit from the project folder, after bash kodiak/pull.sh. Afterwards, copy output/pooled/cv/<data>/nova_kernel_fold*.rds
# and nova_pingpong_fold*.rds to the Mac and run scripts/68c there. Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
module load R/4.5.2
mkdir -p logs
DATA=${DATA:-replication438}
MODELS=(nova_kernel nova_pingpong)
M=${MODELS[$((PBS_ARRAY_INDEX / 10))]}
F=$((PBS_ARRAY_INDEX % 10 + 1))
[ -n "$M" ] || exit 0
OUT=$(printf "output/pooled/cv/%s/%s_fold%02d.rds" $DATA $M $F)
[ -f "$OUT" ] && exit 0
Rscript scripts/68b_pingpong_cv.R $DATA $M $F > logs/pingpong_${DATA}_${M}_${F}.log 2>&1
