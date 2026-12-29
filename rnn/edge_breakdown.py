"""Paper 3, exploratory: where a network still beats NOVA + habit, choice by choice. On held-out choices (trials
2-100, each scored by fits that never saw it; the same ten trial folds for both), a network from the real run
(rnn/run_real.py, output/rnn/real/<data>_heldout.csv: the teacher, the students or one type) against NOVA + habit
(group prior; script 66b). The difference in log-probability of each choice is summed within kinds of history, defined
before the choice is made, so a kind's edge is a real gain in prediction there; the edge on stays and on switches is
also shown (which way the network leans). numpy only.
Usage (from the project folder):
    python3 rnn/edge_breakdown.py [teacher|students|...] > output/rnn/read/edge_<network>.txt
"""
import csv
import sys

import numpy as np

sys.path.insert(0, "rnn")
import rds
import read_common as C


def heldout(data, model, n):
    lp = np.full((n, 100), np.nan)
    for f in range(1, 11):
        x = np.asarray(rds.read(f"output/pooled/cv/{data}/{model}_fold{f:02d}.rds")["heldout_lp"])
        trials = [t for t in range(2, 101) if (t - 1) % 10 + 1 == f]
        lp[:, np.array(trials) - 1] = x
    return lp


def network(data, n, col):
    lp = np.full((n, 100), np.nan)
    with open(f"output/rnn/real/{data}_heldout.csv") as fh:
        for r in csv.DictReader(fh):
            lp[int(r["subj"]) - 1, int(r["trial"]) - 1] = float(r[col])
    return lp


def kinds(c, w, l, study):
    """Kinds of history for trials 2-100 (people x 99), each known before the choice."""
    n = c.shape[0]
    K = {}
    prev, loss = c[:, :-1], (w + l)[:, :-1] < 0          # a net loss, as in the paper (corrected December 29, 2026; before: any card that carried a loss)
    K["deck and outcome on the trial before"] = np.array(
        [["ABCD"[a - 1] + (" loss" if b else " gain") for a, b in zip(pa, la)] for pa, la in zip(prev, loss)])
    t = np.arange(2, 101)[None, :].repeat(n, 0)
    K["third of the session"] = np.where(t <= 34, "trials 2-34", np.where(t <= 67, "trials 35-67", "trials 68-100"))
    run = np.ones((n, 100), int)
    for k in range(1, 100):
        run[:, k] = np.where(c[:, k] == c[:, k - 1], run[:, k - 1] + 1, 1)
    rl = run[:, :-1]
    K["run on the deck before (times in a row)"] = np.where(rl == 1, "1", np.where(rl <= 3, "2-3", np.where(rl <= 7, "4-7", "8+")))
    same2 = np.concatenate([np.zeros((n, 1), bool), c[:, 1:-1] == c[:, :-2]], 1)
    l2 = np.concatenate([np.zeros((n, 1), bool), (w + l)[:, :-2] < 0], 1)
    K["last two outcomes, same deck"] = np.where(same2, np.char.add(np.char.add(np.where(l2, "loss", "gain"), " then "),
                                                 np.where(loss, "loss", "gain")), "deck changed")
    cnt = np.cumsum(np.eye(4, dtype=int)[c - 1], 1)          # choices of each deck up to and including trial t
    cb = cnt[:, :-1]
    tried = (cb > 0).sum(-1)
    K["decks tried so far"] = np.char.add(tried.astype(str), " of 4")
    pj = np.take_along_axis(cb, (prev - 1)[..., None], -1)[..., 0]
    rank = (cb > pj[..., None]).sum(-1)
    K["rank of the deck before by choices so far"] = np.char.add("rank ", rank.astype(str))
    K["study"] = np.array(study)[:, None].repeat(99, 1)
    return K


def main():
    col = sys.argv[1] if len(sys.argv) > 1 else "teacher"
    S = C.samples()
    print(f"Paper 3, exploratory: where the {col} still beats NOVA + habit (rnn/edge_breakdown.py {col})")
    print("Held-out log-probability of each choice, trials 2-100; edge = network minus NOVA + habit. Kinds are known "
          "before the choice.\nz: the edge summed within each person, over people. stays | switches: the edge on "
          "choices that stayed on the deck before\nand on those that switched (where the network leans).")
    for data in C.DATA:
        c, w, l, study = S[data]
        n = c.shape[0]
        nn_ = network(data, n, col)[:, 1:]
        nh = heldout(data, "nova_habit", n)[:, 1:]
        nv = heldout(data, "nova", n)[:, 1:]
        assert np.isfinite(nn_).all() and np.isfinite(nh).all()
        e = nn_ - nh
        stay = c[:, 1:] == c[:, :-1]
        pp = e.sum(1)
        print(f"\n{'=' * 104}\n{data}: {n} people, {e.size} choices. {col} - NOVA + habit {e.sum():+.1f} "
              f"(z {pp.sum() / (pp.std(ddof=1) * np.sqrt(n)):.2f}, better for {int((pp > 0).sum())} of {n}); "
              f"{col} - NOVA {(nn_ - nv).sum():+.1f}\n{'=' * 104}")
        for title, lab in kinds(c, w, l, study).items():
            print(f"\n{title}:")
            print(f"  {'':22s} {'n':>6s} {'edge':>8s} {'/choice':>8s} {'z':>6s}   {'stays':>8s} | {'switches':>8s}   "
                  f"{'share stayed':>12s}")
            for k in sorted(np.unique(lab)):
                m = lab == k
                ev = np.where(m, e, 0).sum(1)
                z = ev.sum() / (ev.std(ddof=1) * np.sqrt(n)) if ev.std() > 0 else np.nan
                print(f"  {k:22s} {int(m.sum()):6d} {e[m].sum():+8.1f} {e[m].mean():+8.4f} {z:6.2f}   "
                      f"{e[m & stay].sum():+8.1f} | {e[m & ~stay].sum():+8.1f}   {stay[m].mean():12.3f}")


if __name__ == "__main__":
    main()
