"""Paper 3 (registration https://doi.org/10.17605/OSF.IO/H3DSB): the held-out protocol on the real choices. The
training code is that of the check on simulated players (rnn/igt_rnn.py, unchanged): in round f the teacher learns
from every participant's training choices, then each of the 11 student types is trained for every participant to
match it, and the type with the highest summed log-probability of the actual validation choices is the one scored.

A round is run in pieces so that every job on Kodiak stays well under its 12-hour limit (kodiak/rnn_real.sh):
    --stage teacher    trains the round's teacher (with and without person codes, three starts each)
    --stage students   trains the student types named by --types (default: all 11), after the teacher
    --stage assemble   once the teacher and all 11 types are saved, writes output/rnn/real/<data>/round_XX.npz
Every piece is saved as it finishes (round_XX_<piece>.pkl), so a stopped job resumes, and a saved piece is never
trained again. The pieces are removed once their round is written.

Seeds: as in the check, every seed is set_seed x 100,000 plus a fixed offset for the round, the start and the type
(rnn/igt_rnn.py, run_round). The set_seed of each real data set is fixed here, before any run on real data:
horstmann 11, replication438 12 (the check used 1-3).

Saved per round, as in rnn/run_check.py: for the teacher and every student type, the log-probability of each actual
choice on the scored trials (fold f); the type chosen; training details (meta).

Usage (from the project folder; first Rscript scripts/63_rnn_real_data.R):
    python3 rnn/run_real.py <horstmann|replication438> --stage <teacher|students|assemble>
        [--rounds 1-10] [--types plain1,deckwise1] [--threads 4] [--quick]
--quick caps training at 30 epochs, to test the code only (saved under output/rnn/real_quick/).
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

import igt_rnn as R

SET_SEED = {"horstmann": 11, "replication438": 12}
N_PEOPLE = {"horstmann": 162, "replication438": 438}
TYPE_NAMES = [name for name, _, _ in R.STUDENT_TYPES]


def load_real(data):
    """Choices (1-4), wins and losses (people x 100) from scripts/63_rnn_real_data.R."""
    a = np.genfromtxt(f"output/rnn/real_{data}.csv", delimiter=",", names=True, usecols=(0, 1, 2, 3, 4))
    n = int(a["player"].max())
    assert n == N_PEOPLE[data], (data, n)
    get = lambda v: a[v].reshape(n, R.N_TRIALS)
    assert (get("trial") == np.arange(1, R.N_TRIALS + 1)).all()
    assert (get("player") == np.arange(1, n + 1)[:, None]).all()
    return get("choice").astype(int), get("win"), get("loss")


def rounds_of(text):
    lo, hi = (int(v) for v in text.split("-")) if "-" in text else (int(text),) * 2
    return range(lo, hi + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=list(SET_SEED))
    ap.add_argument("--stage", choices=["teacher", "students", "assemble"], required=True)
    ap.add_argument("--rounds", default="1-10")
    ap.add_argument("--types", default="", help="comma-separated student types (stage students; default: all)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.quick:
        R.MAX_EPOCHS = 30
    types = a.types.split(",") if a.types else TYPE_NAMES
    unknown = [t for t in types if t not in TYPE_NAMES]
    if unknown:
        raise SystemExit(f"unknown student types: {', '.join(unknown)}")
    out_dir = f"output/rnn/{'real_quick' if a.quick else 'real'}/{a.data}"
    os.makedirs(out_dir, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(os.path.join(out_dir, "log.txt"), "a") as fh:
            fh.write(msg + "\n")

    choice, win, loss = load_real(a.data)
    x, xd = R.make_inputs(choice, win, loss)
    seed = SET_SEED[a.data]
    log(f"{time.strftime('%Y-%m-%d %H:%M')}  {a.data}: {choice.shape[0]} participants, stage {a.stage}, "
        f"rounds {a.rounds}{', types ' + a.types if a.types else ''}, threads {a.threads}, "
        f"torch {torch.__version__}{', QUICK' if a.quick else ''}")
    for f in rounds_of(a.rounds):
        path = os.path.join(out_dir, f"round_{f:02d}.npz")
        if os.path.exists(path):
            log(f"  round {f}: already written")
            continue
        cache = os.path.join(out_dir, f"round_{f:02d}")
        t0 = time.time()
        if a.stage == "teacher":
            R.run_round(f, x, xd, choice, seed, log=log, cache=cache, only=[])
            log(f"  round {f}: teacher saved ({(time.time() - t0) / 60:.1f} min this run)")
        elif a.stage == "students":
            if not os.path.exists(cache + "_teacher.pkl"):
                raise SystemExit(f"round {f}: no teacher saved yet; run --stage teacher first")
            R.run_round(f, x, xd, choice, seed, log=log, cache=cache, only=types)
            log(f"  round {f}: {', '.join(types)} saved ({(time.time() - t0) / 60:.1f} min this run)")
        else:
            missing = [p for p in ["teacher"] + TYPE_NAMES if not os.path.exists(f"{cache}_{p}.pkl")]
            if missing:
                log(f"  round {f}: not ready; missing {', '.join(missing)}")
                continue
            res = R.run_round(f, x, xd, choice, seed, log=log, cache=cache, only=[])
            assert res is not None
            _, _, test = R.round_masks(f)
            ch = choice - 1
            pick = lambda lp: np.take_along_axis(lp, ch[..., None], -1)[..., 0][:, test]   # people x scored trials
            save = {"test_trials": np.flatnonzero(test) + 1, "teacher_test_lp": pick(res["teacher_lp"]),
                    "chosen_type": res["chosen_type"]}
            for name in TYPE_NAMES:
                save[f"test_lp_{name}"] = pick(res["student_lp"][name])
            meta = {k: v for k, v in res.items() if k not in ("teacher_lp", "student_lp")}
            save["meta"] = json.dumps(meta, default=float)
            np.savez_compressed(path, **save)
            for p in glob.glob(cache + "_*.pkl"):         # the round is whole now; drop its pieces
                os.remove(p)
            log(f"  round {f}: written, chosen type {res['chosen_type']}")


if __name__ == "__main__":
    main()
