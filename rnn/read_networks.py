"""Paper 3, the first exploratory step H3DSB planned (notes/paper3_notes.md, "Next: the exploratory part", item 1): read
the networks. The forward protocol's networks (rnn/run_forward.py: one network per type, shared by everyone in a
sample, trained on trials 2-100 with a fifth of the people held back to stop training) are trained again with the same
code, seeds and settings, this time keeping their weights, for the three types the plan names: deckwise1 (one unit per
deck), deckwise2 (two units per deck) and diagonal4 (four units, deck i read from unit i).

--stage train   One sample and one type per call. Trains it exactly as run_forward.py's train stage does
                (train_shared_type below is run_forward.py's, copied unchanged except that it also returns every
                start's best weights), saves output/rnn/read/<data>_<net>.pt, and checks the reproduction against the
                original run: the largest difference between this run's log-probabilities for the other sample and
                those saved in output/rnn/forward/<data>_to_<other>.npz, and the held-back loss against the saved one.
                0 means the same network, bit for bit. Run on Kodiak with --threads 4, as the original was.
--stage read    Once the six networks are saved (a few seconds, any machine). For each network and each of its three
                starts:
                  - the one-trial update of a deck's state: h_next against h, on a grid across the states the network
                    visits, for the deck chosen and not chosen, under each of a set of outcomes
                    (output/rnn/read/<data>_<net>_map.csv; deck-wise networks only, whose decks share one small GRU);
                  - dynamical regression in the sense of Ji-An, Benna & Mattar (2025): on every real trial of both
                    samples, the change in each deck's logit (centered over the four decks) against its logit before
                    the trial, by input (chosen or not; net gain or net loss), in ten bins of the logit
                    (output/rnn/read/<data>_<net>_regression.csv);
                and checks that the step function used for both reproduces the network's own logits.
Usage (from the project folder):
    python3 rnn/read_networks.py <horstmann|replication438> --stage train --net <deckwise1|deckwise2|diagonal4>
        [--threads 4] [--quick]
    python3 rnn/read_networks.py --stage read
--quick caps training at 30 epochs, to test the code only (saved under output/rnn/read_quick/).
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch

import igt_rnn as R
from run_real import SET_SEED, load_real
from run_forward import NETS, NET_NAMES, OTHER, ce_per_start, masks

READ = ["deckwise1", "deckwise2", "diagonal4"]
DATA = ["horstmann", "replication438"]
# Outcomes for the update maps (dollars): the decks' gains with no loss, a typical loss, and a large one
OUTCOMES = [(100, 0), (100, -150), (100, -250), (100, -1250), (50, 0), (50, -50), (50, -250)]


def train_shared_type(kind, units, x_in, choice0, train, val, seed):
    """run_forward.py's train_shared_type, unchanged except for what it returns: also every start's best weights."""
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
    return float(best[s]), epoch, predict, {"start": s, "held_back_loss_by_start": best.tolist()}, best_state


# ------------------------------------------------------------------------------------------- one step, by hand
def gru_step(h, gi, W_hh, b_hh):
    """One GRU step (fast_gru.BatchedGRU's equations). h: N x H; gi: N x 3H (input part, bias included)."""
    H = h.shape[1]
    gh = h @ W_hh.T + b_hh
    r = torch.sigmoid(gi[:, :H] + gh[:, :H])
    z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
    n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
    return n + z * (h - n)


def unroll(kind, P, choice, win, loss):
    """States and logits of one network (one start's weights P) on real sequences. Returns states before each trial
    (people x 100 x 4 x H for deck-wise, people x 100 x 4 for diagonal) and logits (people x 100 x 4)."""
    x, xd = R.make_inputs(choice, win, loss)
    n = choice.shape[0]
    W_ih, W_hh, b_ih, b_hh = P["W_ih"][0], P["W_hh"][0], P["b_ih"][0], P["b_hh"][0]
    H = W_hh.shape[1]
    if kind == "deckwise":
        h = torch.zeros(n * 4, H)
        states, logits = [], []
        for t in range(R.N_TRIALS):
            gi = xd[:, t].reshape(n * 4, 3) @ W_ih.T + b_ih
            h = gru_step(h, gi, W_hh, b_hh)
            hd = h.view(n, 4, H)
            states.append(hd)
            logits.append(hd @ P["w_o"][0] + P["b_o"][0])
        return torch.stack(states, 1), torch.stack(logits, 1)
    h = torch.zeros(n, H)
    states, logits = [], []
    for t in range(R.N_TRIALS):
        h = gru_step(h, x[:, t] @ W_ih.T + b_ih, W_hh, b_hh)
        states.append(h)
        logits.append(P["beta"][0] * h + P["b_o"][0])
    return torch.stack(states, 1), torch.stack(logits, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", choices=DATA)
    ap.add_argument("--stage", choices=["train", "read"], required=True)
    ap.add_argument("--net", choices=READ)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.quick:
        R.MAX_EPOCHS = 30
    out_dir = f"output/rnn/{'read_quick' if a.quick else 'read'}"
    os.makedirs(out_dir, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(os.path.join(out_dir, "log.txt"), "a") as fh:
            fh.write(msg + "\n")

    if a.stage == "train":
        if a.data is None or a.net is None:
            raise SystemExit("name the sample and the network")
        path = os.path.join(out_dir, f"{a.data}_{a.net}.pt")
        if os.path.exists(path):
            log(f"{a.data} {a.net}: already saved")
            return
        other = OTHER[a.data]
        choice, win, loss = load_real(a.data)
        x, xd = R.make_inputs(choice, win, loss)
        choice_o, win_o, loss_o = load_real(other)
        x_o, xd_o = R.make_inputs(choice_o, win_o, loss_o)
        train, val = masks(a.data)
        choice0 = torch.from_numpy(choice - 1).long()
        i = NET_NAMES.index(a.net)                    # the same place in the list, so the same seed, as run_forward.py
        _, kind, units = NETS[i]
        seed = SET_SEED[a.data] * 100_000 + 90_000 + 100 * i
        t0 = time.time()
        v, ep, predict, info, best_state = train_shared_type(kind, units, xd if kind == "deckwise" else x, choice0,
                                                             train, val, seed)
        lp = predict(xd_o if kind == "deckwise" else x_o)
        lp_choice = np.take_along_axis(lp, (choice_o - 1)[..., None], -1)[..., 0][:, 1:]
        orig = np.load(f"output/rnn/forward/{a.data}_to_{other}.npz")
        orig_meta = json.loads(str(orig["meta"]))[a.net]
        diff = float(np.abs(lp_choice - orig[f"test_lp_{a.net}"]).max())
        torch.save({"kind": kind, "units": units, "start": info["start"], "best_state": best_state,
                    "held_back_loss_by_start": info["held_back_loss_by_start"], "epochs": ep,
                    "reproduction": {"max_abs_diff_other_sample": diff, "held_back_loss": v,
                                     "held_back_loss_original": orig_meta["held_back_loss"],
                                     "epochs_original": orig_meta["epochs"], "start_original": orig_meta["start"]},
                    "torch": str(torch.__version__), "threads": a.threads}, path + ".part")
        os.replace(path + ".part", path)
        log(f"{time.strftime('%Y-%m-%d %H:%M')}  {a.data} {a.net}: epochs {ep} (original {orig_meta['epochs']}), "
            f"held-back loss {v:.6f} (original {orig_meta['held_back_loss']:.6f}), start {info['start']} (original "
            f"{orig_meta['start']}); largest difference from the original predictions {diff:.3g} "
            f"({(time.time() - t0) / 60:.1f} min, torch {torch.__version__}, threads {a.threads})")
        return

    # ------------------------------------------------------------------------------------------------- read
    samples = {d: load_real(d) for d in DATA}
    for d in DATA:
        for name in READ:
            path = os.path.join(out_dir, f"{d}_{name}.pt")
            if not os.path.exists(path):
                log(f"{d} {name}: not trained yet")
                continue
            saved = torch.load(path)
            kind, units = saved["kind"], saved["units"]
            base = R.Students(kind, units, 1, torch.Generator().manual_seed(0))
            map_rows, reg_rows = [], []
            for s in range(R.N_STARTS):
                P = {k: t[s:s + 1] for k, t in saved["best_state"].items()}
                with torch.no_grad():
                    # check: the step function reproduces the network's own logits on its training sample
                    c, w, l = samples[d]
                    x, xd = R.make_inputs(c, w, l)
                    own = torch.func.functional_call(base, {k: p.repeat_interleave(c.shape[0], dim=0)
                                                            for k, p in P.items()}, (xd if kind == "deckwise" else x,))
                    states, logits = unroll(kind, P, c, w, l)
                    gap = float((own - logits).abs().max())
                    log(f"{d} {name} start {s}{' (kept)' if s == saved['start'] else ''}: step function against the "
                        f"network, largest logit difference {gap:.2g}")
                    if kind == "deckwise":                # update map on a grid across the visited states
                        H = units
                        lo, hi = states.reshape(-1, H).min(0).values, states.reshape(-1, H).max(0).values
                        if H == 1:
                            grid = torch.linspace(float(lo[0]), float(hi[0]), 101)[:, None]
                        else:
                            g1, g2 = torch.meshgrid(torch.linspace(float(lo[0]), float(hi[0]), 21),
                                                    torch.linspace(float(lo[1]), float(hi[1]), 21), indexing="ij")
                            grid = torch.stack([g1.reshape(-1), g2.reshape(-1)], 1)
                        for chosen in (1, 0):
                            for win_, loss_ in OUTCOMES:
                                xin = torch.tensor([chosen, win_ / 100, loss_ / 100], dtype=torch.float32)
                                gi = (xin @ P["W_ih"][0].T + P["b_ih"][0]).expand(grid.shape[0], -1)
                                nxt = gru_step(grid, gi, P["W_hh"][0], P["b_hh"][0])
                                for g, h2 in zip(grid.tolist(), nxt.tolist()):
                                    map_rows.append([d, name, s, int(s == saved["start"]), chosen, win_, loss_] +
                                                    [round(v, 6) for v in g] + [round(v, 6) for v in h2] +
                                                    [round(float(torch.tensor(g) @ P["w_o"][0]), 6)])
                    # dynamical regression on every real trial of both samples
                    for scored in DATA:
                        c, w, l = samples[scored]
                        _, lg = unroll(kind, P, c, w, l)
                        lg = lg - lg.mean(-1, keepdim=True)            # centered logits (choice depends only on these)
                        before, after = lg[:, :-1], lg[:, 1:]          # logits for trial t, and after trial t's outcome
                        ch = torch.from_numpy(c[:, :-1] - 1)
                        gain = torch.from_numpy((w[:, :-1] + l[:, :-1]) >= 0)
                        chosen = torch.nn.functional.one_hot(ch, 4).bool()
                        for is_chosen in (True, False):
                            for is_gain in (True, False):
                                sel = (chosen == is_chosen) & gain[..., None].expand(-1, -1, 4).eq(is_gain)
                                b, dl = before[sel], (after - before)[sel]
                                if b.numel() < 50:
                                    continue
                                edges = torch.quantile(b, torch.linspace(0, 1, 11))
                                for k in range(10):
                                    m = (b >= edges[k]) & ((b < edges[k + 1]) if k < 9 else (b <= edges[k + 1]))
                                    if m.sum() == 0:
                                        continue
                                    reg_rows.append([d, scored, name, s, int(s == saved["start"]),
                                                     "chosen" if is_chosen else "not chosen",
                                                     "net gain" if is_gain else "net loss", k + 1,
                                                     round(float(b[m].mean()), 6), round(float(dl[m].mean()), 6),
                                                     int(m.sum())])
            if map_rows:
                H = units
                head = ["trained_on", "net", "start", "kept", "chosen", "win", "loss"] + \
                       [f"h{j + 1}" for j in range(H)] + [f"h{j + 1}_next" for j in range(H)] + ["logit_part"]
                with open(os.path.join(out_dir, f"{d}_{name}_map.csv"), "w", newline="") as fh:
                    csv.writer(fh).writerows([head] + map_rows)
            with open(os.path.join(out_dir, f"{d}_{name}_regression.csv"), "w", newline="") as fh:
                csv.writer(fh).writerows([["trained_on", "scored_on", "net", "start", "kept", "deck", "outcome", "bin",
                                           "logit_before", "logit_change", "n"]] + reg_rows)
            log(f"{d} {name}: written ({len(map_rows)} map rows, {len(reg_rows)} regression rows)")


if __name__ == "__main__":
    main()
