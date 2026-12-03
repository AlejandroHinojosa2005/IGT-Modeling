#!/bin/bash
#PBS -N igt_recovery
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, the checks on simulated data (scripts/66e_recovery.R; predictions/paper3_habit.md, R1-R3; registered in
# https://doi.org/10.17605/OSF.IO/HKAR9). Submitted by kodiak/recovery_submit.sh, which sets STAGE and the array:
#   simulate    1 job:  output/sim/sim_habit.rds and sim_nova.rds
#   nova       20 jobs: 2 simulated samples x 10 folds, NOVA
#   habit      20 jobs: 2 simulated samples x 10 folds, NOVA + habit (each starts from the NOVA fit for its fold)
# A fit already saved is skipped, and a fit stopped by the time limit carries on from its last round, so the same
# command can be submitted again. Logs: logs/recovery_*.log. Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
module load R/4.5.2
mkdir -p logs
SIMS=(sim_habit sim_nova)
i=${PBS_ARRAY_INDEX:-0}
case "$STAGE" in
  simulate)
    Rscript scripts/66e_recovery.R simulate > logs/recovery_simulate.log 2>&1 ;;
  nova|habit)
    S=${SIMS[$((i / 10))]}
    F=$((i % 10 + 1))
    if [ "$STAGE" = nova ]; then M=nova; else M=nova_habit; fi
    OUT=$(printf "output/pooled/cv/%s/%s_fold%02d.rds" $S $M $F)
    [ -f "$OUT" ] && exit 0
    Rscript scripts/66e_recovery.R fit $S $M $F > logs/recovery_${S}_${M}_${F}.log 2>&1 ;;
  *)
    echo "unknown STAGE: $STAGE" >&2
    exit 1 ;;
esac
