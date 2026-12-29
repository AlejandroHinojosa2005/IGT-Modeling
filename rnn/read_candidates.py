"""Paper 3, exploratory (reading the networks, after rnn/read_networks.py): what the saved networks learned that NOVA
does not have, as candidate parameters. numpy only (no torch); runs anywhere in a few seconds.

Each network is read on the real choices of the sample it was trained on, all three starts. Every measure is also
computed for NOVA and NOVA + habit with each person's own fitted parameters (group prior, fold 1 of ten: scripts 54
and 66b), run on the same choices, so a difference from NOVA is a difference in what was learned, not in how the
measure behaves or in who chose what. The logits are the networks' own, without the fixed deck biases (b_o), which are reported apart.

Measures, all on the scale of the logit (choice depends only on differences between decks):
  R   the chosen deck's logit minus the mean of the other three, before the outcome; R' the same after it.
      Within each outcome kind, R' = a + s R: a is where a deck at par with the others ends up (the push), 1 - s the
      share of its old standing that one outcome erases (the learning rate seen in the logit).
  F   among the three decks not chosen, how much of their differences one trial erases (forgetting), by the outcome
      on the chosen deck.
Corrected December 29, 2026 (Alejandro found it): 'after a loss' now means a net outcome (win + loss) below 0, as everywhere else in paper 3. Before, any
card that carried a loss counted, so deck C's cards that pay 0 or +25 in all were called losses.
Usage (from the project folder): python3 rnn/read_candidates.py > output/rnn/read/candidates.txt
"""
import sys

import numpy as np

sys.path.insert(0, "rnn")
import rds
import read_common as C

def nova_params(data, model):
    """Each person's NOVA (or NOVA + habit) parameters with a group prior, fold 1 of ten (script 54 / 66b)."""
    f = rds.read(f"output/pooled/cv/{data}/{model}_fold01.rds")["fit"]
    g = lambda k: np.asarray(f[k], float)
    return dict(Arew=g("Arew"), Apun=g("Apun"), Kp=g("Kprime"), bF=g("betaF"), bP=g("betaP"), alpha=g("alpha"),
                Q0=g("Q0"), D=g("D"), bH=g("betaH") if "betaH" in f else np.zeros(len(f["subj"])))


KINDS = ["A gain", "A loss", "B gain", "B loss", "C gain", "C loss", "D gain", "D loss"]


def nova_logits(p, c, w, l):
    """NOVA's deck values V = Ev + betaF EF + betaP PS (+ betaH H) before each trial, person by person
    (scripts/50_hybrid_model.R, net bending; habit as in script 66)."""
    n = c.shape[0]
    q = {k: np.broadcast_to(np.asarray(v, float), (n,)) for k, v in p.items()}
    K = 3 ** q["Kp"] - 1
    Ev = np.repeat(q["Q0"][:, None], 4, 1)
    EF = np.zeros((n, 4))
    PS = np.zeros((n, 4))
    H = np.zeros((n, 4))
    out = []
    rows = np.arange(n)
    for t in range(100):
        out.append(Ev + q["bF"][:, None] * EF + q["bP"][:, None] * PS + q["bH"][:, None] * H)
        j = c[:, t] - 1
        x = (w[:, t] + l[:, t]) / 100
        sg = np.sign(x)
        u = sg * np.abs(x) ** q["alpha"]
        gain = x >= 0
        ac = np.where(gain, q["Arew"], q["Apun"])[:, None]
        au = np.where(gain, q["Apun"], q["Arew"])[:, None]
        ch = np.zeros((n, 4), bool)
        ch[rows, j] = True
        Ev = np.where(ch, Ev + ac * (u[:, None] - Ev), q["D"][:, None] * Ev)
        EF = np.where(ch, EF + ac * (sg[:, None] - EF), EF + au * (-sg[:, None] / 3 - EF))
        PS = PS / (1 + K[:, None])
        PS[rows, j] = 1 / (1 + K)
        H[rows, j] += 1 / 100
    return np.stack(out, 1)


def raw_logits(P, c, w, l):
    S, L = C.unroll(P, c, w, l)
    return L - P["b_o"]


def trial_table(L, c, w, l):
    """One row per person and trial 1-99: chosen deck j, kind, R, R', the unchosen decks' deviations before and after,
    the number of earlier choices of j, and the trial."""
    n = c.shape[0]
    j = c[:, :99] - 1
    before, after = L[:, :99], L[:, 1:]
    oh = np.eye(4, dtype=bool)[j]
    Lj, Lj2 = np.take_along_axis(before, j[..., None], -1)[..., 0], np.take_along_axis(after, j[..., None], -1)[..., 0]
    mu = (before.sum(-1) - Lj) / 3
    mu2 = (after.sum(-1) - Lj2) / 3
    dev = np.where(oh, np.nan, before - mu[..., None])
    dev2 = np.where(oh, np.nan, after - mu2[..., None])
    prior = np.cumsum(np.eye(4)[c - 1], 1) - np.eye(4)[c - 1]
    cnt = np.take_along_axis(prior[:, :99], j[..., None], -1)[..., 0]
    loss = (w + l)[:, :99] < 0
    kind = np.array([["ABCD"[a] + (" loss" if b else " gain") for a, b in zip(ja, la)] for ja, la in zip(j, loss)])
    trial = np.broadcast_to(np.arange(1, 100), (n, 99))
    net = (w[:, :99] + l[:, :99])
    return dict(j=j.ravel(), kind=kind.ravel(), R=(Lj - mu).ravel(), R2=(Lj2 - mu2).ravel(),
                dev=dev.reshape(-1, 4), dev2=dev2.reshape(-1, 4), cnt=cnt.ravel(), trial=trial.ravel(),
                net=net.ravel(), dL=(after - before).reshape(-1, 4))


def fit(x, y):
    if len(x) < 30 or np.var(x) == 0:
        return np.nan, np.nan
    s = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    return y.mean() - s * x.mean(), s


def fmt(v, w=6, d=2):
    return f"{v:{w}.{d}f}" if np.isfinite(v) else " " * (w - 1) + "-"


def readers(data, S):
    c, w, l, _ = S[data]
    out = []
    for name in C.NETS:
        for s in range(3):
            P = C.net(data, name, s)
            out.append((f"{name} s{s}{'*' if s == P['kept'] else ' '}", raw_logits(P, c, w, l), P))
    out.append(("NOVA         ", nova_logits(nova_params(data, "nova"), c, w, l), None))
    out.append(("NOVA + habit ", nova_logits(nova_params(data, "nova_habit"), c, w, l), None))
    return out


def main():
    S = C.samples()
    print("Paper 3, reading the networks: candidate parameters (rnn/read_candidates.py)\n")
    print("Check: these numpy unrolls against the original forward predictions (largest difference in log-probability):")
    for d, name, v in C.check(S):
        print(f"  {d:15s} {name:10s} {v:.1g}")
    print("Check: NOVA here against the saved held-out log-probabilities of fold 1 (largest difference):")
    for d in C.DATA:
        c, w, l, _ = S[d]
        for m in ("nova", "nova_habit"):
            lp = C.logsoftmax(nova_logits(nova_params(d, m), c, w, l))
            lpc = np.take_along_axis(lp, (c - 1)[..., None], -1)[..., 0][:, 10:100:10]
            saved = np.asarray(rds.read(f"output/pooled/cv/{d}/{m}_fold01.rds")["heldout_lp"])
            print(f"  {d:15s} {m:10s} {np.abs(lpc - saved).max():.1g}")
    print("\nNetworks: one per type and start, trained on one sample; * marks the start kept. Read on the choices of the "
          "sample\nthey were trained on. NOVA and NOVA + habit: each person's own fit (fold 1), on the same choices.")
    for data in C.DATA:
        c, w, l, _ = S[data]
        R = readers(data, S)
        T = {lab: trial_table(L, c, w, l) for lab, L, _ in R}
        print(f"\n{'=' * 118}\n{data}\n{'=' * 118}")

        print("\n1. Fixed deck biases b_o (centered), A B C D:")
        for lab, _, P in R:
            if P is not None:
                b = P["b_o"] - P["b_o"].mean()
                print(f"  {lab} " + " ".join(fmt(v) for v in b))

        for title, which in (("2a. Push a (where a deck at par ends up after the outcome), by deck and outcome", 0),
                             ("2b. Learning rate 1 - s (share of the chosen deck's old standing erased), by deck and "
                              "outcome", 1)):
            print(f"\n{title}:")
            print("  " + " " * 14 + "".join(f"{k:>8s}" for k in KINDS))
            for lab, _, _ in R:
                t = T[lab]
                vals = []
                for k in KINDS:
                    m = t["kind"] == k
                    a, s = fit(t["R"][m], t["R2"][m])
                    vals.append(a if which == 0 else 1 - s)
                print(f"  {lab} " + "".join(fmt(v, 8) for v in vals))
        t0 = T[R[0][0]]
        print("  trials per kind: " + " ".join(f"{k} {int((t0['kind'] == k).sum())}" for k in KINDS))

        print("\n3. By experience with the chosen deck (earlier choices of it): learning rate 1 - s and push a, after "
              "a gain | after a loss")
        bins = [(0, 4), (5, 14), (15, 29), (30, 99)]
        print("  " + " " * 14 + "".join(f"{f'{lo}-{hi}':>8s}" for lo, hi in bins) + "   |" +
              "".join(f"{f'{lo}-{hi}':>8s}" for lo, hi in bins) + "     push: " +
              "".join(f"{f'{lo}-{hi}':>7s}" for lo, hi in bins) + "   |" + "".join(f"{f'{lo}-{hi}':>7s}" for lo, hi in bins))
        for lab, _, _ in R:
            t = T[lab]
            lr, pu = [], []
            for g in (True, False):
                isg = np.char.endswith(t["kind"], "gain") == g
                for lo, hi in bins:
                    m = isg & (t["cnt"] >= lo) & (t["cnt"] <= hi)
                    a, s = fit(t["R"][m], t["R2"][m])
                    lr.append(1 - s)
                    pu.append(a)
            print(f"  {lab} " + "".join(fmt(v, 8) for v in lr[:4]) + "   |" + "".join(fmt(v, 8) for v in lr[4:]) +
                  "     " + " " * 6 + "".join(fmt(v, 7) for v in pu[:4]) + "   |" + "".join(fmt(v, 7) for v in pu[4:]))

        print("\n4. By third of the session (trials 1-33, 34-66, 67-99): learning rate 1 - s and push a, after a gain | "
              "after a loss")
        thirds = [(1, 33), (34, 66), (67, 99)]
        for lab, _, _ in R:
            t = T[lab]
            lr, pu = [], []
            for g in (True, False):
                isg = np.char.endswith(t["kind"], "gain") == g
                for lo, hi in thirds:
                    m = isg & (t["trial"] >= lo) & (t["trial"] <= hi)
                    a, s = fit(t["R"][m], t["R2"][m])
                    lr.append(1 - s)
                    pu.append(a)
            print(f"  {lab} lr " + "".join(fmt(v, 7) for v in lr[:3]) + "  |" + "".join(fmt(v, 7) for v in lr[3:]) +
                  "     push " + "".join(fmt(v, 7) for v in pu[:3]) + "  |" + "".join(fmt(v, 7) for v in pu[3:]))

        print("\n5. Is the update the same for decks above and below par? Learning rate 1 - s for R below 0 | above 0, "
              "after a gain and after a loss")
        for lab, _, _ in R:
            t = T[lab]
            out = []
            for g in (True, False):
                isg = np.char.endswith(t["kind"], "gain") == g
                for side in (t["R"] < 0, t["R"] >= 0):
                    m = isg & side
                    a, s = fit(t["R"][m], t["R2"][m])
                    out.append(1 - s)
            print(f"  {lab} gain {fmt(out[0])} | {fmt(out[1])}    loss {fmt(out[2])} | {fmt(out[3])}")

        print("\n6. Forgetting among the decks not chosen (share of their differences erased in one trial), by the "
              "outcome on the chosen deck")
        print("  " + " " * 14 + "".join(f"{k:>8s}" for k in KINDS))
        for lab, _, _ in R:
            t = T[lab]
            vals = []
            for k in KINDS:
                m = t["kind"] == k
                x, y = t["dev"][m].ravel(), t["dev2"][m].ravel()
                ok = np.isfinite(x)
                _, s = fit(x[ok], y[ok])
                vals.append(1 - s)
            print(f"  {lab} " + "".join(fmt(v, 8) for v in vals))

        print("\n7. Cross-deck: after the chosen deck's outcome, each other deck's change minus the mean change of the "
              "three (mean logit)")
        print("  rows: chosen deck and outcome; columns: the deck changed (A B C D). Only kinds with 200+ trials.")
        for lab, L, P in R:
            if not (lab.startswith("diagonal4") or lab.startswith("NOVA")):
                continue
            t = T[lab]
            print(f"  {lab}")
            for k in KINDS:
                m = t["kind"] == k
                if m.sum() < 200:
                    continue
                d = t["dL"][m]
                j = t["j"][m]
                oh = np.eye(4, dtype=bool)[j]
                mu = np.where(oh, 0, d).sum(1) / 3
                rel = np.where(oh, np.nan, d - mu[:, None])
                print(f"    {k:7s} " + " ".join(fmt(v, 7) for v in np.nanmean(rel, 0)))


if __name__ == "__main__":
    main()
