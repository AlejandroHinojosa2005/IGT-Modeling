#!/bin/bash
#PBS -N igt_rnn_check
#PBS -J 0-29
#PBS -l select=1:ncpus=4:mem=8gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3, check on simulated players (registration Q19, last part): step 5 of the network code (rnn/run_check.py),
# one job per set and round: 3 sets (pvl, nova, random) x 10 rounds = 30 jobs, 4 threads each. A round that is already
# saved is skipped, so rounds run elsewhere are not redone if output/rnn/check/ is copied here first, and the array
# can be resubmitted.
# First, once: bash kodiak/rnn_setup.sh. The simulated players (output/rnn/sim_*.csv) are committed with the code.
# Submit (from the project folder, after git pull): qsub kodiak/rnn_check.sh
# Afterwards, on the Mac with output/rnn/check/ copied back: python3 rnn/score_check.py
# Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
# The environment was built with Kodiak's Python module (kodiak/rnn_setup.sh); without the module, Python cannot
# find its own library on the compute nodes.
module load python 2>/dev/null || true
source rnn/.venv/bin/activate
python3 -c "import torch" || { echo "the Python environment did not start" >&2; exit 1; }
mkdir -p logs

SETS=(pvl nova random)
SET=${SETS[$((PBS_ARRAY_INDEX / 10))]}
ROUND=$((PBS_ARRAY_INDEX % 10 + 1))
python3 rnn/run_check.py $SET --rounds $ROUND --threads 4 > logs/rnn_check_${SET}_${ROUND}.log 2>&1
