#!/bin/bash
#PBS -N igt_rnn_outside
#PBS -l select=1:ncpus=4:mem=8gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, outside data (predictions/paper3_outside.md): the networks, in pieces (rnn/run_outside.py). Submitted by
# kodiak/rnn_outside_submit.sh, which sets STAGE, DATA and the array:
#   pretrain      1 job:  the teacher's network on the 600 (once, for every outside sample)
#   teacher      10 jobs: one per round, starting from the pretrained network
#   students    110 jobs: 10 rounds x 11 student types
#   assemble      1 job:  writes the finished rounds, then the held-out table
# Every piece is saved as it finishes and never trained again, so a job that stops can simply be submitted again.
# Logs: logs/rnn_outside_*.log. Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
# The environment was built with Kodiak's Python module (kodiak/rnn_setup.sh); without the module, Python cannot
# find its own library on the compute nodes.
module load python 2>/dev/null || true
source rnn/.venv/bin/activate
python3 -c "import torch" || { echo "the Python environment did not start" >&2; exit 1; }
mkdir -p logs

TYPES=(plain1 plain2 plain3 plain4 plain8 plain12 plain20 diagonal4 deckwise1 deckwise2 deckwise3)
i=${PBS_ARRAY_INDEX:-0}
case "$STAGE" in
  pretrain)
    python3 rnn/run_outside.py --stage pretrain --threads 4 > logs/rnn_outside_pretrain.log 2>&1 ;;
  teacher)
    R=$((i + 1))
    python3 rnn/run_outside.py $DATA --stage teacher --rounds $R --threads 4 > logs/rnn_outside_${DATA}_${R}_teacher.log 2>&1 ;;
  students)
    R=$((i / 11 + 1)); T=${TYPES[$((i % 11))]}
    python3 rnn/run_outside.py $DATA --stage students --rounds $R --types $T --threads 4 > logs/rnn_outside_${DATA}_${R}_${T}.log 2>&1 ;;
  assemble)
    python3 rnn/run_outside.py $DATA --stage assemble --threads 4 > logs/rnn_outside_${DATA}_assemble.log 2>&1
    python3 rnn/run_outside.py $DATA --stage export >> logs/rnn_outside_${DATA}_assemble.log 2>&1 ;;
  *)
    echo "STAGE must be pretrain, teacher, students or assemble" >&2; exit 1 ;;
esac
