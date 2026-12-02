#!/bin/bash
#PBS -N igt_rnn_real
#PBS -l select=1:ncpus=4:mem=8gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Paper 3 on the real choices (registration https://doi.org/10.17605/OSF.IO/H3DSB), in pieces small enough that every
# job stays well under Kodiak's 12-hour limit. Submitted by kodiak/rnn_real_submit.sh, which sets STAGE and the array:
#   teacher           20 jobs: 2 data sets x 10 rounds                    (rnn/run_real.py --stage teacher)
#   students         220 jobs: 2 data sets x 10 rounds x 11 student types (rnn/run_real.py --stage students)
#   assemble           2 jobs: one per data set, writes the finished rounds (rnn/run_real.py --stage assemble)
#   forward           24 jobs: 2 data sets x 12 networks                  (rnn/run_forward.py --stage train)
#   forward_assemble   2 jobs: one per data set                           (rnn/run_forward.py --stage assemble)
# Every piece is saved as it finishes and never trained again, so a job that stops can simply be submitted again.
# Logs: logs/rnn_real_*.log. Nothing is committed or pushed from Kodiak.
cd $PBS_O_WORKDIR
# The environment was built with Kodiak's Python module (kodiak/rnn_setup.sh); without the module, Python cannot
# find its own library on the compute nodes.
module load python 2>/dev/null || true
source rnn/.venv/bin/activate
python3 -c "import torch" || { echo "the Python environment did not start" >&2; exit 1; }
mkdir -p logs

DATA=(horstmann replication438)
TYPES=(plain1 plain2 plain3 plain4 plain8 plain12 plain20 diagonal4 deckwise1 deckwise2 deckwise3)
NETS=("${TYPES[@]}" plain50)
i=${PBS_ARRAY_INDEX:-0}
case "$STAGE" in
  teacher)
    D=${DATA[$((i / 10))]}; R=$((i % 10 + 1))
    python3 rnn/run_real.py $D --stage teacher --rounds $R --threads 4 > logs/rnn_real_${D}_${R}_teacher.log 2>&1 ;;
  students)
    D=${DATA[$((i / 110))]}; R=$((i % 110 / 11 + 1)); T=${TYPES[$((i % 11))]}
    python3 rnn/run_real.py $D --stage students --rounds $R --types $T --threads 4 > logs/rnn_real_${D}_${R}_${T}.log 2>&1 ;;
  assemble)
    D=${DATA[$i]}
    python3 rnn/run_real.py $D --stage assemble --threads 4 > logs/rnn_real_${D}_assemble.log 2>&1 ;;
  forward)
    D=${DATA[$((i / 12))]}; N=${NETS[$((i % 12))]}
    python3 rnn/run_forward.py $D --stage train --nets $N --threads 4 > logs/rnn_real_forward_${D}_${N}.log 2>&1 ;;
  forward_assemble)
    D=${DATA[$i]}
    python3 rnn/run_forward.py $D --stage assemble > logs/rnn_real_forward_${D}_assemble.log 2>&1 ;;
  *)
    echo "STAGE must be teacher, students, assemble, forward or forward_assemble" >&2; exit 1 ;;
esac
