#!/bin/bash
#PBS -N igt_rnn_read
#PBS -l select=1:ncpus=4:mem=8gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, reading the networks (rnn/read_networks.py): the forward networks deckwise1, deckwise2 and diagonal4 trained
# again on each sample with the original seeds and settings, keeping their weights, and checked against the original
# run's predictions; then the reading itself. Submitted by kodiak/rnn_read_submit.sh:
#   train   6 jobs: 2 samples x 3 networks, 4 threads each, as the original forward jobs were
#   read    1 job, once every training job has ended
# Logs: logs/rnn_read_*.log. Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
module load python 2>/dev/null || true
source rnn/.venv/bin/activate
python3 -c "import torch" || { echo "the Python environment did not start" >&2; exit 1; }
mkdir -p logs
DATA=(horstmann replication438)
NETS=(deckwise1 deckwise2 diagonal4)
i=${PBS_ARRAY_INDEX:-0}
case "$STAGE" in
  train)
    D=${DATA[$((i / 3))]}; N=${NETS[$((i % 3))]}
    python3 rnn/read_networks.py $D --stage train --net $N --threads 4 > logs/rnn_read_${D}_${N}.log 2>&1 ;;
  read)
    python3 rnn/read_networks.py --stage read --threads 4 > logs/rnn_read_read.log 2>&1 ;;
  *)
    echo "STAGE must be train or read" >&2; exit 1 ;;
esac
