"""Paper 3, outside data (predictions/paper3_outside.md): what the networks did, for the described results. Prints the
pretrained network's held-back loss by start, and for each round of an outside sample the teacher's validation loss
before and after training on the sample's own choices, the epoch of its best weights (0 = the pretrained weights were
kept), and the student type chosen. Reads output/rnn/outside/pretrained_600.pt and output/rnn/outside/<data>/round_XX.npz.
Usage (from the project folder): python3 rnn/outside_summary.py ahn2014 > output/outside/ahn2014_networks.txt
"""
import json
import os
import sys

import numpy as np
import torch

data = sys.argv[1]
pre = torch.load("output/rnn/outside/pretrained_600.pt")
print(f"Pretrained on the 600: held-back loss by start {', '.join(f'{v:.4f}' for v in pre['held_back_loss_by_start'])}; "
      f"kept start {pre['start']} ({pre['epochs']} epochs, best at {pre['best_epoch']})")
print(f"\n{data}: round, validation loss of the pretrained network, after training on the sample, best epoch, type chosen")
kept = 0
for f in range(1, 11):
    path = f"output/rnn/outside/{data}/round_{f:02d}.npz"
    if not os.path.exists(path):
        print(f"  round {f:2d}: not written")
        continue
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    kept += m["teacher_best_epoch"] == 0
    print(f"  round {f:2d}: {m['teacher_val_pretrained']:.4f}  {m['teacher_val']:.4f}  epoch {m['teacher_best_epoch']:5d}  "
          f"{z['chosen_type']}")
print(f"rounds that kept the pretrained weights: {kept}")
