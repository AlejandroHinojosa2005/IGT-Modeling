#!/bin/bash
#PBS -N igt_rnn_refit
#PBS -J 0-19
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, check on simulated players: the generating models refit with paper 2's ten folds
# (scripts/62_rnn_check_refit.R), one job per set and fold: 2 sets (pvl, nova) x 10 folds = 20 jobs. NOVA takes about
# 30 s per player per fold (under 3 h a fold); PVL-Delta about 1 s.
# Submit (from the project folder, after git pull): qsub kodiak/rnn_refit.sh
# Afterwards, copy output/rnn/refit/ back to the Mac. Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
module load R/4.5.2
mkdir -p logs

SETS=(pvl nova)
SET=${SETS[$((PBS_ARRAY_INDEX / 10))]}
FOLD=$((PBS_ARRAY_INDEX % 10 + 1))
Rscript scripts/62_rnn_check_refit.R $SET $FOLD > logs/rnn_refit_${SET}_${FOLD}.log 2>&1
