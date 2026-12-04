"""Paper 3, outside data (predictions/paper3_outside.md): the networks for a sample outside the many-labs pool, trained
on the 600 people of Horstmann and the replication sample first.

--stage pretrain   The teacher's network (rnn/igt_rnn.py's Teacher: a plain 50-unit GRU, here without person codes) is
                   trained on trials 2-100 of all 600 people (Horstmann 162 and replication438 438), with a fifth of them
                   (fixed seed) held back to stop training: Adam, learning rate 0.005, every sequence in one batch,
                   cross-entropy + 1e-5 x the sum of the absolute recurrent weights, stop when the held-back loss has not
                   improved for 200 epochs (at most 10,000), keep the weights with the best held-back loss; three starts,
                   the best one kept (as rnn/run_forward.py trains its plain 50-unit network). Saved:
                   output/rnn/outside/pretrained_600.pt. Done once; every outside sample uses the same network.
--stage teacher    Round f (1-10) on the outside sample: the teacher starts from the pretrained weights and keeps training
                   on the outside people's training choices (every fold but f and f + 1), stopped on their validation
                   fold (f + 1), with the same settings. The validation loss is measured before each update, so the
                   first one measured is the pretrained network's: if the outside choices never improve it, the
                   pretrained weights are kept. One run per round (every sequence in one batch, so starts from the same
                   weights would be identical). No person codes: in H3DSB's 20 rounds the teacher with codes lost every
                   time, and the pretrained network has no codes for new people.
--stage students   rnn/igt_rnn.py's run_round, unchanged: every student type for every outside person, matched to the
                   round's teacher on that person's training choices; the type with the best validation choices is the
                   one scored.
--stage assemble   Once a round's teacher and all 11 types are saved: output/rnn/outside/<data>/round_XX.npz, as
                   rnn/run_real.py writes them.
--stage export     Once all ten rounds are written: output/rnn/outside/<data>_heldout.csv with subj, trial, fold,
                   students, teacher, each of the 11 types (as rnn/export_real.py) and forward (the pretrained network
                   alone, with no training on the outside people): the log-probability of each actual choice, trials
                   2-100.
Every piece is saved as it finishes and never trained again, so a stopped job can be run again.

Seeds, fixed here before the outside data are downloaded: set_seed 13 for every outside sample's rounds (teacher
set_seed x 100,000 + f x 1,000; students as in rnn/igt_rnn.py); pretraining 13 x 100,000 + 95,000 + the start, and the
held-back fifth of the 600 drawn with seed 13 x 1,000 + 5.

The outside sample is read from output/rnn/real_<data>.csv (player, trial, choice 1-4, win, loss in dollars with losses
negative), written by the script that loads it (committed before any fit).
Usage (from the project folder):
    python3 rnn/run_outside.py --stage pretrain [--threads 4] [--quick]
    python3 rnn/run_outside.py <data> --stage <teacher|students|assemble|export> [--rounds 1-10]
        [--types plain1,deckwise1] [--threads 4] [--quick]
--quick caps training at 30 epochs, to test the code only (saved under output/rnn/outside_quick/).
"""
import argparse
import csv
import glob
import json
import math
import os
import pickle
import time

import numpy as np
import torch

import igt_rnn as R
from run_real import TYPE_NAMES, load_real, rounds_of

SET_SEED = 13
OUTSIDE = ["ahn2014"]


def load_outside(data):
    """Choices (1-4), wins and losses (people x 100) of an outside sample."""
    a = np.genfromtxt(f"output/rnn/real_{data}.csv", delimiter=",", names=True, usecols=(0, 1, 2, 3, 4))
    n = int(a["player"].max())
    assert a.shape[0] == n * R.N_TRIALS, (data, a.shape[0], n)
    get = lambda v: a[v].reshape(n, R.N_TRIALS)
    assert (get("trial") == np.arange(1, R.N_TRIALS + 1)).all()
    assert (get("player") == np.arange(1, n + 1)[:, None]).all()
    choice = get("choice").astype(int)
    assert np.isin(choice, [1, 2, 3, 4]).all() and np.isfinite(get("win")).all() and np.isfinite(get("loss")).all()
    return choice, get("win"), get("loss")


def held_back_600(n):
    rng = np.random.default_rng(SET_SEED * 1000 + 5)
    out = np.zeros(n, bool)
    out[rng.choice(n, size=round(n / 5), replace=False)] = True
    return out


def fit_teacher(net, x, choice0, train, val):
    """The teacher's training loop (rnn/igt_rnn.py, train_teacher) from the network's current weights. train and val
    are masks (people x 100). Returns (best validation loss, the first one measured, epochs run, epoch of the best,
    best weights)."""
    people = torch.zeros(x.shape[0], dtype=torch.long)     # no person codes: the input is ignored
    opt = torch.optim.Adam(net.parameters(), lr=R.LR)
    tr = torch.from_numpy(np.ascontiguousarray(train, dtype=np.float32))
    va = torch.from_numpy(np.ascontiguousarray(val, dtype=np.float32))
    best, best_state, best_epoch, first, since, epoch = math.inf, None, -1, None, 0, 0
    while epoch < R.MAX_EPOCHS and since < R.PATIENCE:
        logits = net(x, people)
        with torch.no_grad():
            v = R.masked_ce(logits, choice0, va).item()
        if first is None:
            first = v
        if not math.isfinite(v):
            break
        if v < best:
            best, since, best_epoch = v, 0, epoch
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            since += 1
        loss = R.masked_ce(logits, choice0, tr) + R.L1 * net.l1()
        opt.zero_grad()
        loss.backward()
        opt.step()
        epoch += 1
    return best, first, epoch, best_epoch, best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", choices=OUTSIDE)
    ap.add_argument("--stage", choices=["pretrain", "teacher", "students", "assemble", "export"], required=True)
    ap.add_argument("--rounds", default="1-10")
    ap.add_argument("--types", default="", help="comma-separated student types (stage students; default: all)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.quick:
        R.MAX_EPOCHS = 30
    base = f"output/rnn/{'outside_quick' if a.quick else 'outside'}"
    os.makedirs(base, exist_ok=True)
    pre_path = os.path.join(base, "pretrained_600.pt")
    if a.stage != "pretrain" and a.data is None:
        raise SystemExit("name the outside data set")
    out_dir = os.path.join(base, a.data) if a.data else base
    os.makedirs(out_dir, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(os.path.join(out_dir, "log.txt"), "a") as fh:
            fh.write(msg + "\n")

    # -------------------------------------------------------------------------------------------------- pretraining
    if a.stage == "pretrain":
        if os.path.exists(pre_path):
            log("pretrained network: already saved")
            return
        parts = [load_real(d) for d in ("horstmann", "replication438")]
        choice, win, loss = (np.concatenate([p[k] for p in parts]) for k in range(3))
        assert choice.shape == (600, R.N_TRIALS)
        x, _ = R.make_inputs(choice, win, loss)
        choice0 = torch.from_numpy(choice - 1).long()
        back = held_back_600(600)
        trials = np.arange(1, R.N_TRIALS + 1) > 1
        train, val = (~back)[:, None] & trials[None, :], back[:, None] & trials[None, :]
        log(f"{time.strftime('%Y-%m-%d %H:%M')}  pretraining on the 600 ({int(back.sum())} held back), threads "
            f"{a.threads}, torch {torch.__version__}{', QUICK' if a.quick else ''}")
        kept, losses = None, []
        for s in range(R.N_STARTS):
            t0 = time.time()
            torch.manual_seed(SET_SEED * 100_000 + 95_000 + s)
            net = R.Teacher(600, codes=False)
            v, first, ep, best_ep, state = fit_teacher(net, x, choice0, train, val)
            losses.append(v)
            log(f"  start {s}: epochs {ep:5d}  held-back loss {v:.4f}  ({(time.time() - t0) / 60:.1f} min)")
            if state is not None and (kept is None or v < kept["held_back_loss"]):
                kept = {"state": state, "held_back_loss": v, "epochs": ep, "best_epoch": best_ep, "start": s}
        kept["held_back_loss_by_start"] = losses
        torch.save(kept, pre_path + ".part")
        os.replace(pre_path + ".part", pre_path)
        log(f"  saved: {pre_path} (start {kept['start']}, held-back loss {kept['held_back_loss']:.4f})")
        return

    # ------------------------------------------------------------------------------------------ the outside sample
    choice, win, loss = load_outside(a.data)
    n = choice.shape[0]
    x, xd = R.make_inputs(choice, win, loss)
    choice0 = torch.from_numpy(choice - 1).long()
    log(f"{time.strftime('%Y-%m-%d %H:%M')}  {a.data}: {n} participants, stage {a.stage}, rounds {a.rounds}"
        f"{', types ' + a.types if a.types else ''}, threads {a.threads}, torch {torch.__version__}"
        f"{', QUICK' if a.quick else ''}")
    if not os.path.exists(pre_path):
        raise SystemExit("no pretrained network yet; run --stage pretrain first")
    pre = torch.load(pre_path)

    if a.stage == "export":
        paths = [os.path.join(out_dir, f"round_{f:02d}.npz") for f in range(1, 11)]
        missing = [os.path.basename(p) for p in paths if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"not ready; missing {', '.join(missing)}")
        fold_of = R.trial_folds()
        names = ["students", "teacher"] + TYPE_NAMES
        lp = {k: np.full((n, R.N_TRIALS), np.nan) for k in names}
        for f, p in enumerate(paths, start=1):
            z = np.load(p)
            cols = z["test_trials"] - 1
            assert (fold_of[cols] == f).all()
            lp["students"][:, cols] = z[f"test_lp_{str(z['chosen_type'])}"]
            lp["teacher"][:, cols] = z["teacher_test_lp"]
            for t in TYPE_NAMES:
                lp[t][:, cols] = z[f"test_lp_{t}"]
        net = R.Teacher(n, codes=False)
        net.load_state_dict(pre["state"])
        with torch.no_grad():
            fwd = torch.log_softmax(net(x, torch.zeros(n, dtype=torch.long)), -1).numpy()
        lp["forward"] = np.take_along_axis(fwd, (choice - 1)[..., None], -1)[..., 0]
        names.append("forward")
        for k in names:
            assert not np.isnan(lp[k][:, 1:]).any(), k
        path = os.path.join(base, f"{a.data}_heldout.csv")
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["subj", "trial", "fold"] + names)
            for i in range(n):
                for t in range(2, R.N_TRIALS + 1):
                    w.writerow([i + 1, t, fold_of[t - 1]] + [f"{lp[k][i, t - 1]:.10g}" for k in names])
        log(f"  written: {path}")
        return

    types = a.types.split(",") if a.types else TYPE_NAMES
    unknown = [t for t in types if t not in TYPE_NAMES]
    if unknown:
        raise SystemExit(f"unknown student types: {', '.join(unknown)}")
    for f in rounds_of(a.rounds):
        path = os.path.join(out_dir, f"round_{f:02d}.npz")
        if os.path.exists(path):
            log(f"  round {f}: already written")
            continue
        cache = os.path.join(out_dir, f"round_{f:02d}")
        t0 = time.time()
        if a.stage == "teacher":
            if os.path.exists(cache + "_teacher.pkl"):
                log(f"  round {f}: teacher already saved")
                continue
            train, val, _ = R.round_masks(f)
            torch.manual_seed(SET_SEED * 100_000 + f * 1000)
            net = R.Teacher(n, codes=False)
            net.load_state_dict(pre["state"])
            v, first, ep, best_ep, state = fit_teacher(net, x, choice0, np.broadcast_to(train, choice.shape),
                                                       np.broadcast_to(val, choice.shape))
            net.load_state_dict(state)
            with torch.no_grad():
                teacher_lp = torch.log_softmax(net(x, torch.zeros(n, dtype=torch.long)), -1).numpy()
            tinfo = {"teacher_codes": False, "teacher_val": v, "teacher_val_pretrained": first,
                     "teacher_epochs": ep, "teacher_best_epoch": best_ep, "teacher_lp": teacher_lp}
            with open(cache + "_teacher.pkl.part", "wb") as fh:
                pickle.dump(tinfo, fh)
            os.replace(cache + "_teacher.pkl.part", cache + "_teacher.pkl")
            log(f"  round {f}: teacher saved: validation loss {v:.4f} (pretrained {first:.4f}), best at epoch {best_ep} "
                f"of {ep} ({(time.time() - t0) / 60:.1f} min)")
        elif a.stage == "students":
            if not os.path.exists(cache + "_teacher.pkl"):
                raise SystemExit(f"round {f}: no teacher saved yet; run --stage teacher first")
            R.run_round(f, x, xd, choice, SET_SEED, log=log, cache=cache, only=types)
            log(f"  round {f}: {', '.join(types)} saved ({(time.time() - t0) / 60:.1f} min this run)")
        else:
            missing = [p for p in ["teacher"] + TYPE_NAMES if not os.path.exists(f"{cache}_{p}.pkl")]
            if missing:
                log(f"  round {f}: not ready; missing {', '.join(missing)}")
                continue
            res = R.run_round(f, x, xd, choice, SET_SEED, log=log, cache=cache, only=[])
            assert res is not None
            _, _, test = R.round_masks(f)
            ch = choice - 1
            pick = lambda lp: np.take_along_axis(lp, ch[..., None], -1)[..., 0][:, test]
            save = {"test_trials": np.flatnonzero(test) + 1, "teacher_test_lp": pick(res["teacher_lp"]),
                    "chosen_type": res["chosen_type"]}
            for name in TYPE_NAMES:
                save[f"test_lp_{name}"] = pick(res["student_lp"][name])
            meta = {k: v for k, v in res.items() if k not in ("teacher_lp", "student_lp")}
            save["meta"] = json.dumps(meta, default=float)
            np.savez_compressed(path, **save)
            for p in glob.glob(cache + "_*.pkl"):
                os.remove(p)
            log(f"  round {f}: written, chosen type {res['chosen_type']}")


if __name__ == "__main__":
    main()
