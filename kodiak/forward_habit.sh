#!/bin/bash
#PBS -N igt_forward_habit
#PBS -J 0-7
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, HKAR9's described comparison with Centaur (predictions/paper3_habit.md, "Described, not tested"): NOVA +
# habit's forward predictions (script 57, model nova_habit), each choice predicted from a fit to the earlier trials
# only, under the group prior of the OTHER sample's NOVA + habit fits (script 66b), as script 57 did for NOVA:
#   jobs 0-3  Horstmann, prior from replication438 (output/forward/horstmann_prior-replication438/, beside the other
#             models' forward predictions with the same prior), parts 1-4
#   jobs 4-7  replication, prior from Horstmann (output/forward/replication/), parts 1-4
# Needs output/pooled/cv/replication438/nova_habit_fold*.rds and output/pooled/cv/horstmann/nova_habit_fold*.rds.
# Submit from the project folder, after bash kodiak/pull.sh:   qsub kodiak/forward_habit.sh
# (The variable is called FW_SET, not DATA: Kodiak's job environment already sets DATA.)
# Afterwards copy output/forward/horstmann_prior-replication438/nova_habit_part*.rds and
# output/forward/replication/nova_habit_part*.rds to the Mac and run script 57b there. Nothing is committed or pushed
# from Kodiak.
cd $PBS_O_WORKDIR
module load R/4.5.2
mkdir -p logs
I=${PBS_ARRAY_INDEX:?}
PART=$((I % 4 + 1))
if [ $I -lt 4 ]; then
  FW_SET=horstmann; EXTRA=prior=replication438; OUT=output/forward/horstmann_prior-replication438/nova_habit_part$PART.rds
else
  FW_SET=replication; EXTRA=""; OUT=output/forward/replication/nova_habit_part$PART.rds
fi
[ -f "$OUT" ] && exit 0
Rscript scripts/57_forward_scores.R $FW_SET nova_habit part=$PART parts=4 $EXTRA > logs/forward_habit_${FW_SET}_$PART.log 2>&1
