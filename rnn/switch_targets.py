"""Paper 3, exploratory: when people stay and where they go when they switch, against NOVA + habit's held-out
predictions. For every held-out choice (trials 2-100), NOVA + habit's full probabilities over the four decks are rebuilt
from each fold's fitted parameters (checked against the saved held-out log-probabilities). Within kinds of choice, the
number observed is set against the number expected (the sum of predicted probabilities), and the teacher's edge on those
choices is shown. Part 1: kinds of switch (by study in the replication sample). Part 2: every move from one deck to
another, by third of the session. Part 3: going back to the deck of two trials before, by the outcomes on both decks.
Part 4: the share who stayed, observed against predicted, by run length, by deck and outcome, and by third. numpy only.
Corrected December 29, 2026 (Alejandro found it): 'after a loss' now means a net outcome (win + loss) below 0, as everywhere else in paper 3. Before, any
card that carried a loss counted, so deck C's cards that pay 0 or +25 in all were called losses.
Usage (from the project folder): python3 rnn/switch_targets.py > output/rnn/read/switch_targets.txt
"""
import sys

import numpy as np

sys.path.insert(0, "rnn")
import rds
import read_common as C
from edge_breakdown import heldout, network
from read_candidates import nova_logits, nova_params


def nova_heldout_probs(data, model, c, w, l):
    n = c.shape[0]
    P = np.full((n, 100, 4), np.nan)
    for f in range(1, 11):
        f_rds = rds.read(f"output/pooled/cv/{data}/{model}_fold{f:02d}.rds")
        fit = f_rds["fit"]
        g = lambda k: np.asarray(fit[k], float)
        p = dict(Arew=g("Arew"), Apun=g("Apun"), Kp=g("Kprime"), bF=g("betaF"), bP=g("betaP"), alpha=g("alpha"),
                 Q0=g("Q0"), D=g("D"), bH=g("betaH") if "betaH" in fit else np.zeros(n))
        lp = C.logsoftmax(nova_logits(p, c, w, l))
        trials = np.array([t for t in range(2, 101) if (t - 1) % 10 + 1 == f]) - 1
        P[:, trials] = np.exp(lp[:, trials])
    return P


def main():
    S = C.samples()
    print("Paper 3, exploratory: where people go when they switch, against NOVA + habit (rnn/switch_targets.py)")
    print("observed: choices of that kind; expected: NOVA + habit's predicted number (held out); teacher: its edge over"
          " NOVA + habit\non the choices of that kind (log-probability, summed).")
    for data in C.DATA:
        c, w, l, study = S[data]
        n = c.shape[0]
        P = nova_heldout_probs(data, "nova_habit", c, w, l)
        lpc = np.log(np.take_along_axis(P, (c - 1)[..., None], -1)[..., 0])[:, 1:]
        saved = heldout(data, "nova_habit", n)[:, 1:]
        teach = network(data, n, "teacher")[:, 1:] - saved
        print(f"\n{'=' * 100}\n{data}  (check: rebuilt against saved log-probabilities, largest difference "
              f"{np.abs(lpc - saved).max():.1g})\n{'=' * 100}")
        prev, cur = c[:, :-1] - 1, c[:, 1:] - 1
        Pn = P[:, 1:]                                    # predictions for trials 2-100
        stay_p = np.take_along_axis(Pn, prev[..., None], -1)[..., 0]
        stayed = cur == prev
        # deck of two trials before, and the last time each deck was chosen
        lag2 = np.concatenate([np.full((n, 1), -1), c[:, :-2] - 1], 1)
        last = np.full((n, 4), -1)
        since = np.zeros((n, 99, 4), int)
        for k in range(1, 100):
            last[np.arange(n), c[:, k - 1] - 1] = k - 1
            since[:, k - 1] = np.where(last < 0, 999, k - last)
        studies = sorted(set(study))
        groups = [("all", np.ones(n, bool))] + ([(s, np.array(study) == s) for s in studies] if len(studies) > 1 else [])

        def row(label, obs_mask, exp_prob, who):
            o = (obs_mask & who[:, None]).sum()
            e = np.where(who[:, None], exp_prob, 0).sum()
            ed = np.where(obs_mask & who[:, None], teach, 0).sum()
            print(f"  {label:44s} {int(o):7d} {e:9.1f} {o / e if e > 0 else np.nan:7.2f} {ed:+9.1f}")

        print("\nPart 1. Kinds of switch")
        for gname, who in groups:
            print(f"\n{gname} ({int(who.sum())} people)")
            print(f"  {'':44s} {'observed':>7s} {'expected':>9s} {'ratio':>7s} {'teacher':>9s}")
            row("stayed", stayed, stay_p, who)
            row("switched", ~stayed, 1 - stay_p, who)
            for d in (1, 2, 3):
                dist = np.abs(np.arange(4)[None, None, :] - prev[..., None]) == d
                row(f"switched to a deck {d} away (A B C D order)", ~stayed & (np.abs(cur - prev) == d),
                    np.where(dist, Pn, 0).sum(-1), who)
            for sgn, name in ((1, "to the right (A to B, B to C, ...)"), (-1, "to the left")):
                tgt = prev + sgn
                ok = (tgt >= 0) & (tgt <= 3)
                pr = np.where(ok, np.take_along_axis(Pn, np.clip(tgt, 0, 3)[..., None], -1)[..., 0], 0)
                row(f"switched one step {name}", ok & (cur == tgt), pr, who)
            ok = (lag2 >= 0) & (lag2 != prev)
            pr = np.where(ok, np.take_along_axis(Pn, np.clip(lag2, 0, 3)[..., None], -1)[..., 0], 0)
            row("switched back to the deck of two trials before", ok & (cur == lag2), pr, who)
            nov = since == 999
            row("switched to a deck never chosen before", np.take_along_axis(nov, cur[..., None], -1)[..., 0],
                np.where(nov, Pn, 0).sum(-1), who)
            for lo, hi in ((2, 2), (3, 5), (6, 20), (21, 99)):
                m = (since >= lo) & (since <= hi)
                row(f"switched to a deck last chosen {lo}-{hi} trials before", np.take_along_axis(m, cur[..., None], -1)[..., 0],
                    np.where(m, Pn, 0).sum(-1), who)
            # the target's rank among the three other decks by NOVA + habit's own probabilities
            oth = np.where(np.arange(4)[None, None, :] == prev[..., None], -1, Pn)
            order = np.argsort(-oth, -1)
            for r in range(3):
                tgt = order[..., r]
                row(f"switched to NOVA + habit's {['1st', '2nd', '3rd'][r]} choice among the other three",
                    ~stayed & (cur == tgt), np.take_along_axis(Pn, tgt[..., None], -1)[..., 0], who)

        t = np.arange(2, 101)[None].repeat(n, 0)
        thirds = ((2, 34), (35, 67), (68, 100))
        print("\nPart 2. Every move from one deck to another: observed, expected, ratio, teacher | ratio by third "
              "(observed)")
        for a in range(4):
            for b in range(4):
                if a == b:
                    continue
                m = prev == a
                o = m & (cur == b)
                e = np.where(m, Pn[..., b], 0)
                th = []
                for lo, hi in thirds:
                    mm = (t >= lo) & (t <= hi)
                    th.append(f"{(o & mm).sum() / np.where(mm, e, 0).sum():5.2f} ({(o & mm).sum():4d})")
                print(f"  {'ABCD'[a]} -> {'ABCD'[b]}  {o.sum():6d} {e.sum():8.1f} {o.sum() / e.sum():5.2f} "
                      f"{np.where(o, teach, 0).sum():+8.1f}   | " + "  ".join(th))

        print("\nPart 3. Going back to the deck of two trials before (X, then Y, then X again), by the outcomes on X "
              "and on Y")
        lossX = np.concatenate([np.zeros((n, 1), bool), (w + l)[:, :-2] < 0], 1)
        lossY = (w + l)[:, :-1] < 0
        ok = (lag2 >= 0) & (lag2 != prev)
        pr = np.where(ok, np.take_along_axis(Pn, np.clip(lag2, 0, 3)[..., None], -1)[..., 0], 0)
        for lx in (False, True):
            for ly in (False, True):
                m = ok & (lossX == lx) & (lossY == ly)
                o = m & (cur == lag2)
                e = np.where(m, pr, 0).sum()
                print(f"  X {'loss' if lx else 'gain'}, Y {'loss' if ly else 'gain'}: observed {o.sum():5d}, expected "
                      f"{e:8.1f}, ratio {o.sum() / e:5.2f} (of {m.sum()} such trials); teacher "
                      f"{np.where(o, teach, 0).sum():+7.1f}")

        print("\nPart 4. The share who stayed on the deck before: observed, NOVA + habit and NOVA (held out); teacher's"
              " edge (all choices)")
        Pnova = nova_heldout_probs(data, "nova", c, w, l)[:, 1:]
        pn = np.take_along_axis(Pnova, prev[..., None], -1)[..., 0]
        run = np.ones((n, 100), int)
        for k in range(1, 100):
            run[:, k] = np.where(c[:, k] == c[:, k - 1], run[:, k - 1] + 1, 1)
        rl = run[:, :-1]
        loss = (w + l)[:, :-1] < 0

        def share(lab, m):
            print(f"  {lab:24s} n {m.sum():6d}  observed {stayed[m].mean():.3f}  NOVA + habit {stay_p[m].mean():.3f}  "
                  f"NOVA {pn[m].mean():.3f}   teacher {teach[m].sum():+7.1f}")
        for lo, hi in ((1, 1), (2, 3), (4, 7), (8, 15), (16, 99)):
            share(f"run of {lo}-{hi}", (rl >= lo) & (rl <= hi))
        for d in range(4):
            for lz in (False, True):
                share(f"{'ABCD'[d]} {'loss' if lz else 'gain'}", (prev == d) & (loss == lz))
        for lo, hi in thirds:
            for lz in (False, True):
                share(f"trials {lo}-{hi}, {'loss' if lz else 'gain'}", (t >= lo) & (t <= hi) & (loss == lz))


if __name__ == "__main__":
    main()
