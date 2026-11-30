"""Paper 3, check on simulated players (registration Q19, last part): step 5 (teacher and students, ten rounds) on
one set of simulated players from scripts/61_rnn_sim_players.R. Each round is saved as soon as it finishes, so a
stopped run picks up where it left off.

Saved per round (output/rnn/check/<set>/round_XX.npz): for the teacher and for every student type, the
log-probability of each actual choice on the scored trials (fold f) and the summed log-probability of the actual
choices on the validation fold; the type chosen; epochs and timings.

Usage (from the project folder):
    python3 rnn/run_check.py <set> [--rounds 1-10] [--threads 2] [--quick]
    set: pvl, nova or random. --quick caps training at 30 epochs, to test the code only (saved under check_quick/).
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

import igt_rnn as R

SET_SEED = {"pvl": 1, "nova": 2, "random": 3}


def load_csv(path):
    a = np.genfromtxt(path, delimiter=",", names=True)
    n = int(a["player"].max())
    get = lambda v: a[v].reshape(n, R.N_TRIALS)
    assert (get("trial") == np.arange(1, R.N_TRIALS + 1)).all()
    return get("choice").astype(int), get("win"), get("loss"), get("lp_true")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=list(SET_SEED))
    ap.add_argument("--rounds", default="1-10")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--types", default="", help="comma-separated student types to train in this run (default: all)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.quick:
        R.MAX_EPOCHS = 30
    lo, hi = (int(v) for v in a.rounds.split("-")) if "-" in a.rounds else (int(a.rounds),) * 2
    out_dir = f"output/rnn/{'check_quick' if a.quick else 'check'}/{a.set}"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.txt")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as fh:
            fh.write(msg + "\n")

    choice, win, loss, _ = load_csv(f"output/rnn/sim_{a.set}.csv")
    x, xd = R.make_inputs(choice, win, loss)
    log(f"{time.strftime('%Y-%m-%d %H:%M')}  set {a.set}: {choice.shape[0]} players, rounds {lo}-{hi}, "
        f"threads {a.threads}, torch {torch.__version__}{', QUICK' if a.quick else ''}")
    for f in range(lo, hi + 1):
        path = os.path.join(out_dir, f"round_{f:02d}.npz")
        if os.path.exists(path):
            log(f"  round {f}: already done")
            continue
        t0 = time.time()
        cache = os.path.join(out_dir, f"round_{f:02d}")
        only = a.types.split(",") if a.types else None
        res = R.run_round(f, x, xd, choice, SET_SEED[a.set], log=log, cache=cache, only=only)
        if res is None:
            continue
        _, _, test = R.round_masks(f)
        ch = choice - 1
        pick = lambda lp: np.take_along_axis(lp, ch[..., None], -1)[..., 0][:, test]   # people x scored trials
        save = {"test_trials": np.flatnonzero(test) + 1, "teacher_test_lp": pick(res["teacher_lp"]),
                "chosen_type": res["chosen_type"]}
        for name, _, _ in R.STUDENT_TYPES:
            save[f"test_lp_{name}"] = pick(res["student_lp"][name])
        meta = {k: v for k, v in res.items() if k not in ("teacher_lp", "student_lp")}
        meta["seconds"] = time.time() - t0
        save["meta"] = json.dumps(meta, default=float)
        np.savez_compressed(path, **save)
        for p in glob.glob(cache + "_*.pkl"):             # the round is whole now; drop its pieces
            os.remove(p)
        log(f"  round {f}: saved ({meta['seconds'] / 60:.1f} min this run)")


if __name__ == "__main__":
    main()
