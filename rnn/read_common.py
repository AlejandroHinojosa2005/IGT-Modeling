"""Shared pieces for reading the saved networks with numpy only (no torch): the two samples, the step function and
the unroll. The samples are built from data-raw/igt_trials.csv as script 63 builds them (Horstmann, 162; the
replication sample without the second record of each repeated pair, 438); the order is checked against the original
forward predictions (output/rnn/forward/*.npz) before anything else is read."""
import csv
import json

import numpy as np

import npload

DATA = ["horstmann", "replication438"]
NETS = ["deckwise1", "deckwise2", "diagonal4"]


def samples():
    rows = {}
    with open("data-raw/igt_trials.csv") as fh:
        for r in csv.DictReader(fh):
            rows.setdefault((r["sample"], int(r["subj"])), []).append(
                (int(r["trial"]), int(r["choice"]), float(r["win"]), float(r["loss"]), r["study"]))
    out = {}
    for name, key in (("horstmann", "horstmann"), ("replication438", "replication")):
        recs = [sorted(v) for (s, _), v in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1])) if s == key]
        seen, keep = set(), []
        for r in recs:
            sig = tuple((c, w, l) for _, c, w, l, _ in r)
            if name == "replication438" and sig in seen:
                continue
            seen.add(sig)
            keep.append(r)
        c = np.array([[x[1] for x in r] for r in keep])
        w = np.array([[x[2] for x in r] for r in keep])
        l = np.array([[x[3] for x in r] for r in keep])
        study = [r[0][4] for r in keep]
        out[name] = (c, w, l, study)
    return out


def inputs(c, w, l):
    n = c.shape[0]
    x = np.zeros((n, 100, 6), np.float32)
    x[:, 1:, :4] = np.eye(4, dtype=np.float32)[c[:, :-1] - 1]
    x[:, 1:, 4] = w[:, :-1] / 100
    x[:, 1:, 5] = l[:, :-1] / 100
    xd = np.zeros((n, 100, 4, 3), np.float32)
    xd[..., 0] = x[:, :, :4]
    xd[..., 1] = x[:, :, None, 4]
    xd[..., 2] = x[:, :, None, 5]
    return x, xd


def sig(v):
    return 1 / (1 + np.exp(-v))


def step(h, gi, W_hh, b_hh):
    H = h.shape[-1]
    gh = h @ W_hh.T + b_hh
    r = sig(gi[..., :H] + gh[..., :H])
    z = sig(gi[..., H:2 * H] + gh[..., H:2 * H])
    n = np.tanh(gi[..., 2 * H:] + r * gh[..., 2 * H:])
    return n + z * (h - n)


def net(data, name, start=None):
    s = npload.load(f"output/rnn/read/{data}_{name}.pt")
    k = s["start"] if start is None else start
    P = {key: v[k].astype(np.float64) for key, v in s["best_state"].items()}
    P["kind"], P["H"], P["start"], P["kept"] = s["kind"], s["units"], k, s["start"]
    return P


def unroll(P, c, w, l):
    """States (people x 100 x [4 x] H) before each trial and logits (people x 100 x 4)."""
    x, xd = inputs(c, w, l)
    n, H = c.shape[0], P["H"]
    if P["kind"] == "deckwise":
        h = np.zeros((n, 4, H))
        S, L = [], []
        for t in range(100):
            gi = xd[:, t].astype(np.float64) @ P["W_ih"].T + P["b_ih"]
            h = step(h, gi, P["W_hh"], P["b_hh"])
            S.append(h)
            L.append(h @ P["w_o"] + P["b_o"])
        return np.stack(S, 1), np.stack(L, 1)
    h = np.zeros((n, H))
    S, L = [], []
    for t in range(100):
        gi = x[:, t].astype(np.float64) @ P["W_ih"].T + P["b_ih"]
        h = step(h, gi, P["W_hh"], P["b_hh"])
        S.append(h)
        L.append(P["beta"] * h + P["b_o"])
    return np.stack(S, 1), np.stack(L, 1)


def logsoftmax(L):
    m = L.max(-1, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(-1, keepdims=True))


def check(S):
    """Largest difference between these unrolls and the original forward predictions (trained on one sample, scored
    on the other, the kept start), per network."""
    out = []
    for d in DATA:
        other = DATA[1 - DATA.index(d)]
        f = np.load(f"output/rnn/forward/{d}_to_{other}.npz")
        c, w, l, _ = S[other]
        for name in NETS:
            P = net(d, name)
            lp = logsoftmax(unroll(P, c, w, l)[1])
            lpc = np.take_along_axis(lp, (c - 1)[..., None], -1)[..., 0][:, 1:]
            out.append((d, name, float(np.abs(lpc - f[f"test_lp_{name}"]).max())))
    return out
