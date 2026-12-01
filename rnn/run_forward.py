"""Paper 3 (registration https://doi.org/10.17605/OSF.IO/H3DSB): the forward protocol (prediction N5). Each of the 11
student types, and a plain 50-unit network, is trained as ONE network for everyone in one sample, on the actual choices
of trials 2-100, with a fifth of the participants (fixed seed) held back to stop training. The network with the best
held-back loss is the forward network. It scores trials 2-100 of everyone in the other sample, with no fitting to the
person.

Training is that of every network in rnn/igt_rnn.py: Adam, learning rate 0.005, all training sequences in one batch,
cross-entropy + 1e-5 x the sum of the absolute recurrent weights, stop when the held-back loss has not improved for 200
epochs (at most 10,000), keep the weights with the best held-back loss; three starts, the best one kept. The three starts
of a student type are trained together, each with its own weights, as the students are in rnn/igt_rnn.py; here each
start's weights are shared by every participant. The plain 50-unit network is the teacher's network without person
codes (rnn/igt_rnn.py, Teacher), its three starts trained one after another.

Pieces, so that every job on Kodiak stays well under its 12-hour limit (kodiak/rnn_forward.sh):
    --stage train      trains the networks named by --nets (default: all 12) on one sample; each is saved as it finishes
                       (output/rnn/forward/<data>_<net>.pkl) and never trained again
    --stage assemble   once all 12 are saved, writes output/rnn/forward/<data>_to_<other>.npz
Seeds, fixed here before any run on real data: set_seed x 100,000 + 90,000 + 100 x the network's place in the list
+ the start, with set_seed 11 (horstmann) or 12 (replication438) as in rnn/run_real.py; the held-back fifth is drawn
with seed set_seed x 1,000 + 5.

Saved: for each of the 12 networks, its held-back loss, epochs and the log-probability of each actual choice on trials
2-100 of everyone in the other sample (people x 99); the network chosen.

Usage (from the project folder; first Rscript scripts/63_rnn_real_data.R):
    python3 rnn/run_forward.py <horstmann|replication438> --stage <train|assemble> [--nets plain1,plain50]
        [--threads 4] [--quick]
--quick caps training at 30 epochs, to test the code only (saved under output/rnn/forward_quick/).
"""
import argparse
import json
import math
import os
import pickle
import time

import numpy as np
import torch

import igt_rnn as R
from run_real import N_PEOPLE, SET_SEED, load_real

NETS = [(name, kind, units) for name, kind, units in R.STUDENT_TYPES] + [("plain50", "teacher", 50)]
NET_NAMES = [name for name, _, _ in NETS]
OTHER = {"horstmann": "replication438", "replication438": "horstmann"}


def held_back(data):
    """The fifth of the participants held back to stop training (a fixed seed per data set)."""
    n = N_PEOPLE[data]
    rng = np.random.default_rng(SET_SEED[data] * 1000 + 5)
    out = np.zeros(n, bool)
    out[rng.choice(n, size=round(n / 5), replace=False)] = True
    return out


def masks(data):
    """Training and held-back masks (people x 100): trials 2-100 of the people trained on, and of those held back."""
    back = held_back(data)
    trials = np.arange(1, R.N_TRIALS + 1) > 1
    return (~back)[:, None] & trials[None, :], back[:, None] & trials[None, :]


def ce_per_start(logits, target, mask, S):
    """Mean cross-entropy of the actual choices over the masked trials, one value per start (rows start-major)."""
    lp = torch.log_softmax(logits, -1).gather(-1, target[..., None])[..., 0]
    lp, m = (lp * mask).view(S, -1).sum(1), mask.view(S, -1).sum(1)
    return -lp / m


def train_shared_type(kind, units, x_in, choice0, train, val, seed):
    """Three starts of one student type, each start one network shared by every participant, trained together.
    Returns (best held-back loss, epochs run, a function giving log-probabilities for new inputs)."""
    S, n = R.N_STARTS, x_in.shape[0]
    gen = torch.Generator().manual_seed(seed)
    base = R.Students(kind, units, S, gen)            # S networks; network s is start s, shared by everyone
    opt = torch.optim.Adam(base.parameters(), lr=R.LR)
    xb = x_in.repeat((S,) + (1,) * (x_in.dim() - 1))   # rows start-major: start s holds rows s*n .. (s+1)*n - 1
    tb = choice0.repeat(S, 1)
    tr = torch.from_numpy(train.astype(np.float32)).repeat(S, 1)
    va = torch.from_numpy(val.astype(np.float32)).repeat(S, 1)

    def run(net_params, x, people):
        return torch.func.functional_call(base, {k: p.repeat_interleave(people, dim=0) for k, p in net_params.items()},
                                          (x,))

    best = torch.full((S,), math.inf)
    best_state = {k: t.detach().clone() for k, t in base.named_parameters()}
    since, epoch = 0, 0
    while epoch < R.MAX_EPOCHS and since < R.PATIENCE:
        logits = run(dict(base.named_parameters()), xb, n)
        with torch.no_grad():
            v = ce_per_start(logits, tb, va, S)
            v = torch.where(torch.isfinite(v), v, torch.full_like(v, math.inf))
            better = v < best
            if better.any():
                best = torch.where(better, v, best)
                for k, t in base.named_parameters():
                    best_state[k][better] = t.detach()[better]
                since = 0
            else:
                since += 1
        loss = (ce_per_start(logits, tb, tr, S) + R.L1 * base.l1()).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        epoch += 1
    s = int(best.argmin())
    kept = {k: t[s:s + 1].clone() for k, t in best_state.items()}

    def predict(x):
        with torch.no_grad():
            return torch.log_softmax(run(kept, x, x.shape[0]), -1).numpy()
    return float(best[s]), epoch, predict, {"start": s, "held_back_loss_by_start": best.tolist()}


def train_plain50(x, choice0, train, val, seed):
    """The plain 50-unit network, three starts one after another (the teacher's training, without person codes and
    with participant masks). Returns (best held-back loss, epochs run, a function giving log-probabilities)."""
    people = torch.arange(x.shape[0])
    tr = torch.from_numpy(train.astype(np.float32))
    va = torch.from_numpy(val.astype(np.float32))
    best_all, info = None, {"held_back_loss_by_start": []}
    for s in range(R.N_STARTS):
        torch.manual_seed(seed + s)
        net = R.Teacher(x.shape[0], codes=False)
        opt = torch.optim.Adam(net.parameters(), lr=R.LR)
        best, best_state, since, epoch = math.inf, None, 0, 0
        while epoch < R.MAX_EPOCHS and since < R.PATIENCE:
            logits = net(x, people)
            with torch.no_grad():
                v = R.masked_ce(logits, choice0, va).item()
            if not math.isfinite(v):
                break
            if v < best:
                best, since = v, 0
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
            else:
                since += 1
            loss = R.masked_ce(logits, choice0, tr) + R.L1 * net.l1()
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch += 1
        info["held_back_loss_by_start"].append(best)
        if best_state is not None and (best_all is None or best < best_all[0]):
            net.load_state_dict(best_state)
            best_all = (best, epoch, net, s)
    best, epoch, net, s = best_all
    info["start"] = s

    def predict(x_new):
        with torch.no_grad():
            return torch.log_softmax(net(x_new, torch.zeros(x_new.shape[0], dtype=torch.long)), -1).numpy()
    return best, epoch, predict, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=list(SET_SEED), help="the sample the networks are trained on")
    ap.add_argument("--stage", choices=["train", "assemble"], required=True)
    ap.add_argument("--nets", default="", help="comma-separated networks to train (default: all 12)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.quick:
        R.MAX_EPOCHS = 30
    nets = a.nets.split(",") if a.nets else NET_NAMES
    unknown = [t for t in nets if t not in NET_NAMES]
    if unknown:
        raise SystemExit(f"unknown networks: {', '.join(unknown)}")
    out_dir = f"output/rnn/{'forward_quick' if a.quick else 'forward'}"
    os.makedirs(out_dir, exist_ok=True)
    other = OTHER[a.data]

    def log(msg):
        print(msg, flush=True)
        with open(os.path.join(out_dir, "log.txt"), "a") as fh:
            fh.write(msg + "\n")

    choice, win, loss = load_real(a.data)
    x, xd = R.make_inputs(choice, win, loss)
    choice_o, win_o, loss_o = load_real(other)
    x_o, xd_o = R.make_inputs(choice_o, win_o, loss_o)
    train, val = masks(a.data)
    choice0 = torch.from_numpy(choice - 1).long()
    log(f"{time.strftime('%Y-%m-%d %H:%M')}  forward, trained on {a.data} ({choice.shape[0]}; {int(held_back(a.data).sum())}"
        f" held back), scored on {other} ({choice_o.shape[0]}): stage {a.stage}"
        f"{', nets ' + a.nets if a.nets else ''}, threads {a.threads}, torch {torch.__version__}"
        f"{', QUICK' if a.quick else ''}")
    final = os.path.join(out_dir, f"{a.data}_to_{other}.npz")
    if os.path.exists(final):
        log("  already written")
        return
    piece = lambda name: os.path.join(out_dir, f"{a.data}_{name}.pkl")

    if a.stage == "train":
        for name in nets:
            if os.path.exists(piece(name)):
                log(f"  {name}: already saved")
                continue
            i = NET_NAMES.index(name)
            _, kind, units = NETS[i]
            seed = SET_SEED[a.data] * 100_000 + 90_000 + 100 * i
            t0 = time.time()
            if kind == "teacher":
                v, ep, predict, info = train_plain50(x, choice0, train, val, seed)
                lp = predict(x_o)
            else:
                v, ep, predict, info = train_shared_type(kind, units, xd if kind == "deckwise" else x, choice0,
                                                         train, val, seed)
                lp = predict(xd_o if kind == "deckwise" else x_o)
            lp_choice = np.take_along_axis(lp, (choice_o - 1)[..., None], -1)[..., 0][:, 1:]   # trials 2-100
            value = {"held_back_loss": v, "epochs": ep, "test_lp": lp_choice, "seconds": time.time() - t0, **info}
            with open(piece(name) + ".part", "wb") as fh:
                pickle.dump(value, fh)
            os.replace(piece(name) + ".part", piece(name))
            log(f"  {name:10s} epochs {ep:5d}  held-back loss {v:.4f}  ({value['seconds'] / 60:.1f} min)")
    else:
        missing = [name for name in NET_NAMES if not os.path.exists(piece(name))]
        if missing:
            log(f"  not ready; missing {', '.join(missing)}")
            return
        res = {}
        for name in NET_NAMES:
            with open(piece(name), "rb") as fh:
                res[name] = pickle.load(fh)
        chosen = min(NET_NAMES, key=lambda name: res[name]["held_back_loss"])
        save = {"chosen": chosen, "held_back": held_back(a.data), "test_trials": np.arange(2, R.N_TRIALS + 1)}
        for name in NET_NAMES:
            save[f"test_lp_{name}"] = res[name]["test_lp"]
        meta = {name: {k: v for k, v in res[name].items() if k != "test_lp"} for name in NET_NAMES}
        save["meta"] = json.dumps(meta, default=float)
        np.savez_compressed(final, **save)
        for name in NET_NAMES:
            os.remove(piece(name))
        log(f"  written: {final}; forward network {chosen}")


if __name__ == "__main__":
    main()
