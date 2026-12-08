"""Data for the research page's habit widget ("How a network pointed to habit"), descriptive, not registered.

Written December 8, 2026, after habit was found and tested (HKAR9, KVMXS). Numpy only. From the project folder:
    python3 rnn/habit_widget.py OUT.json

1. Held-out four-deck probabilities for NOVA and NOVA + habit (group prior, ten folds; scripts 54 and 66b): each
   trial is predicted by the fit of the fold that held it out. Checked against the saved held-out log-probabilities.
2. The per-person networks' ("students") held-out log-probability of each choice (output/rnn/real/*_heldout.csv).
3. Gains over NOVA by how many times the chosen deck had been picked before (bins below), both samples, plus the
   same for trials 35-67 and 68-100 only (a check that the pattern is not just the late part of the session).
4. A replay set: 24 people from the replication sample drawn at random (seed 20261208), with each trial's choice,
   outcome, NOVA's and NOVA + habit's held-out probabilities of all four decks, and the network's held-out
   probability of the deck chosen.
"""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, "rnn")
import rds
import read_common as C
import read_candidates as RC

EDGES = [(0, 4), (5, 9), (10, 19), (20, 29), (30, 44), (45, 99)]


def logsm(L):
    m = L.max(-1, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(-1, keepdims=True))


def fold_params(data, model, f):
    fr = rds.read(f"output/pooled/cv/{data}/{model}_fold{f:02d}.rds")["fit"]
    g = lambda k: np.asarray(fr[k], float)
    return dict(Arew=g("Arew"), Apun=g("Apun"), Kp=g("Kprime"), bF=g("betaF"), bP=g("betaP"), alpha=g("alpha"),
                Q0=g("Q0"), D=g("D"), bH=g("betaH") if "betaH" in fr else np.zeros(len(fr["subj"])))


def heldout_probs(data, model, c, w, l):
    n = c.shape[0]
    out = np.full((n, 100, 4), np.nan)
    worst = 0.0
    for f in range(1, 11):
        LP = logsm(RC.nova_logits(fold_params(data, model, f), c, w, l))
        tr = np.array([t for t in range(2, 101) if (t - 1) % 10 + 1 == f])
        out[:, tr - 1] = LP[:, tr - 1]
        saved = np.asarray(rds.read(f"output/pooled/cv/{data}/{model}_fold{f:02d}.rds")["heldout_lp"])
        mine = LP[np.arange(n)[:, None], tr[None, :] - 1, c[:, tr - 1] - 1]
        worst = max(worst, float(np.abs(mine - saved).max()))
    assert worst < 1e-9, worst
    return out


def heldout_net(data, n):
    a = np.full((n, 100), np.nan)
    with open(f"output/rnn/real/{data}_heldout.csv") as fh:
        for r in csv.DictReader(fh):
            a[int(r["subj"]) - 1, int(r["trial"]) - 1] = float(r["students"])
    return a


def counts_before(c):
    n = c.shape[0]
    K = np.zeros_like(c)
    seen = np.zeros((n, 4), int)
    for t in range(100):
        K[:, t] = seen[np.arange(n), c[:, t] - 1]
        seen[np.arange(n), c[:, t] - 1] += 1
    return K


def gain(a, b, m):
    d = np.where(m, a - b, 0).sum(1)
    se = d.std(ddof=1) * np.sqrt(len(d))
    return round(float(d.sum()), 1), round(float(d.sum() / se), 2)


def bins(c, D, t0=2, t1=100):
    K = counts_before(c)
    T = np.arange(1, 101)[None, :]
    rows = []
    for lo, hi in EDGES:
        m = (K >= lo) & (K <= hi) & (T >= t0) & (T <= t1)
        r = dict(lo=lo, hi=hi, choices=int(m.sum()))
        if r["choices"] == 0:
            continue
        for k in ("nova", "habit", "net"):
            r["p_" + k] = round(float(np.exp(D[k][m]).mean()), 4)
        r["net_gain"], r["net_z"] = gain(D["net"], D["nova"], m)
        r["habit_gain"], r["habit_z"] = gain(D["habit"], D["nova"], m)
        rows.append(r)
    return rows


def main(out_path):
    S = C.samples()
    res = {"made": "rnn/habit_widget.py, December 8, 2026", "bins": EDGES, "samples": {}}
    keep = {}
    for data in ("horstmann", "replication438"):
        c, w, l, study = S[data]
        n = c.shape[0]
        P = {m: heldout_probs(data, m, c, w, l) for m in ("nova", "nova_habit")}
        idx = (np.arange(n)[:, None], np.arange(100)[None, :], c - 1)
        D = dict(nova=P["nova"][idx], habit=P["nova_habit"][idx], net=heldout_net(data, n))
        allm = np.isfinite(D["nova"])
        res["samples"][data] = dict(
            people=n,
            totals=dict(net_vs_nova=gain(D["net"], D["nova"], allm), habit_vs_nova=gain(D["habit"], D["nova"], allm),
                        net_vs_habit=gain(D["net"], D["habit"], allm)),
            by_count=bins(c, D), by_count_trials_35_67=bins(c, D, 35, 67), by_count_trials_68_100=bins(c, D, 68, 100))
        keep[data] = (c, w, l, study, P, D)
    # the replay set
    c, w, l, study, P, D = keep["replication438"]
    pick = np.sort(np.random.default_rng(20261208).choice(c.shape[0], 24, replace=False))
    q = lambda x: [int(round(1000 * v)) for v in x]
    res["players"] = [dict(
        study=study[i], c=c[i].tolist(), win=w[i].astype(int).tolist(), loss=l[i].astype(int).tolist(),
        nova=[q(np.exp(P["nova"][i, t])) for t in range(1, 100)],
        habit=[q(np.exp(P["nova_habit"][i, t])) for t in range(1, 100)],
        net=q(np.exp(D["net"][i, 1:]))) for i in pick]
    with open(out_path, "w") as fh:
        json.dump(res, fh, separators=(",", ":"))
    return res


if __name__ == "__main__":
    main(sys.argv[1])
