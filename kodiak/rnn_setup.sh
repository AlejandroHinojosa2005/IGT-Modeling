#!/bin/bash
# Once, on a Kodiak login node, from the project folder: a Python environment for the network code (rnn/), with the
# CPU build of PyTorch. Check the version printed at the end against the one in output/rnn/check/*/log.txt.
set -e
module load python 2>/dev/null || true
python3 -m venv rnn/.venv
source rnn/.venv/bin/activate
pip install --upgrade pip
pip install numpy torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python3 -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"
python3 rnn/fast_gru.py
