"""Paper 3: the networks' predictions on the real choices as plain tables, for the tests in R (scripts/64_rnn_score.R).
    output/rnn/real/<data>_heldout.csv    subj, trial, fold, students (the type chosen in that round), teacher, and each
                                          of the 11 student types: the log-probability of the actual choice, trials
                                          2-100, each from the round that scores it (rnn/run_real.py)
    output/rnn/forward/<data>_forward.csv subj, trial, forward (the network chosen), and each of the 12 networks: the
                                          log-probability of the actual choice, trials 2-100 of everyone in <data>,
                                          from the networks trained on the other sample (rnn/run_forward.py)
A table is written only when everything it needs is there; otherwise the script says what is missing.
Usage (from the project folder): python3 rnn/export_real.py [--quick]
"""
import argparse
import csv
import json
import os

import numpy as np

import igt_rnn as R
from run_forward import NET_NAMES, OTHER
from run_real import N_PEOPLE, TYPE_NAMES


def write(path, header, columns):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in zip(*columns):
            w.writerow([f"{v:.10g}" if isinstance(v, float) else v for v in row])
    print(f"written: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    real_dir = f"output/rnn/{'real_quick' if a.quick else 'real'}"
    fwd_dir = f"output/rnn/{'forward_quick' if a.quick else 'forward'}"
    fold_of = R.trial_folds()
    for data, n in N_PEOPLE.items():
        # Held-out: every scored choice comes from exactly one round
        paths = [os.path.join(real_dir, data, f"round_{f:02d}.npz") for f in range(1, 11)]
        missing = [os.path.basename(p) for p in paths if not os.path.exists(p)]
        if missing:
            print(f"{data} held-out: not ready; missing {', '.join(missing)}")
        else:
            names = ["students", "teacher"] + TYPE_NAMES
            lp = {k: np.full((n, R.N_TRIALS), np.nan) for k in names}
            chosen = []
            for f, p in enumerate(paths, start=1):
                z = np.load(p)
                cols = z["test_trials"] - 1
                assert (fold_of[cols] == f).all()
                ch = str(z["chosen_type"])
                chosen.append(ch)
                lp["students"][:, cols] = z[f"test_lp_{ch}"]
                lp["teacher"][:, cols] = z["teacher_test_lp"]
                for t in TYPE_NAMES:
                    lp[t][:, cols] = z[f"test_lp_{t}"]
            for k in names:
                assert not np.isnan(lp[k][:, 1:]).any() and np.isnan(lp[k][:, 0]).all(), k
            subj, trial = np.meshgrid(np.arange(1, n + 1), np.arange(2, R.N_TRIALS + 1), indexing="ij")
            write(os.path.join(real_dir, f"{data}_heldout.csv"), ["subj", "trial", "fold"] + names,
                  [subj.ravel(), trial.ravel(), fold_of[trial.ravel() - 1]] + [lp[k][:, 1:].ravel().tolist() for k in names])
            print(f"  types chosen in rounds 1-10: {', '.join(chosen)}")
        # Forward: the networks trained on the other sample, scored on this one
        p = os.path.join(fwd_dir, f"{OTHER[data]}_to_{data}.npz")
        if not os.path.exists(p):
            print(f"{data} forward: not ready; missing {os.path.basename(p)}")
            continue
        z = np.load(p)
        ch = str(z["chosen"])
        assert z[f"test_lp_{ch}"].shape == (n, R.N_TRIALS - 1)
        subj, trial = np.meshgrid(np.arange(1, n + 1), np.arange(2, R.N_TRIALS + 1), indexing="ij")
        write(os.path.join(fwd_dir, f"{data}_forward.csv"), ["subj", "trial", "forward"] + NET_NAMES,
              [subj.ravel(), trial.ravel(), z[f"test_lp_{ch}"].ravel().tolist()] +
              [z[f"test_lp_{k}"].ravel().tolist() for k in NET_NAMES])
        meta = json.loads(str(z["meta"]))
        print(f"  forward network (trained on {OTHER[data]}): {ch}; held-back losses: " +
              ", ".join(f"{k} {meta[k]['held_back_loss']:.4f}" for k in NET_NAMES))


if __name__ == "__main__":
    main()
