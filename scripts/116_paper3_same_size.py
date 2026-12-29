"""Paper 3, exploratory: networks against the cognitive models that carry as many numbers from trial to trial.
Registration 1 (H3DSB) lists this comparison in its exploratory plan: "8 against VSE and EEF, 12 against ORL, ORL + alpha
and NOVA". Only the part against NOVA had been run (rnn/network_size.py). Set December 28, 2026, after every registered
result was in, and before these totals were seen. It is described, with no pass mark.

  8 dynamical variables:  the plain network with 8 units and the deck-wise network with 2 units per deck, against VSE and EEF
  12 dynamical variables: the plain network with 12 units and the deck-wise network with 3 units per deck, against ORL,
                          ORL + alpha and NOVA
  Each model twice: fit with a group prior (as NOVA is in N1), and fit to each person alone (as in the mix of nine).
  Same held-out choices (ten folds, trials 2 to 100), two samples, the type of network held fixed in all rounds.
  Total = sum over people of the difference in log-probability; SE = sd x sqrt(N); z = total / SE, as in the paper.

No model is fit and no data-raw file is read: only the saved predictions of scripts 46, 54, 64 and the networks.
Usage (from the project folder; seconds):
  ~/.venvs/p4/bin/python scripts/116_paper3_same_size.py check     loads and lines up the files, repeats six numbers that are
                                                                   already in output/rnn/real_results.txt, shows nothing new
  ~/.venvs/p4/bin/python scripts/116_paper3_same_size.py > output/pooled/paper3_same_size.txt
"""
import csv
import math
import sys

import numpy as np

sys.path.insert(0, "rnn")
import rds  # noqa: E402

SAMPLES = {"horstmann": 162, "replication438": 438}
SIZES = {8: (("plain8", "plain, 8 units"), ("deckwise2", "deck-wise, 2 units per deck"), ("vse", "eef")),
         12: (("plain12", "plain, 12 units"), ("deckwise3", "deck-wise, 3 units per deck"), ("orl", "orl_alpha", "nova"))}
NAMES = {"vse": "VSE", "eef": "EEF", "orl": "ORL", "orl_alpha": "ORL + alpha", "nova": "NOVA"}
KNOWN = {("deckwise3", "nova", "group"): (-312.5, 440.2), ("students", "orl_alpha", "group"): (-99.0, 735.6),
         ("students", "nova", "alone"): (126.9, 1461.8)}


def networks(sample, n):
    """Each type's summed log-probability for each person, and how many choices it rests on."""
    with open(f"output/rnn/real/{sample}_heldout.csv") as fh:
        rows = list(csv.DictReader(fh))
    s = np.array([int(r["subj"]) for r in rows])
    t = np.array([int(r["trial"]) for r in rows])
    f = np.array([int(r["fold"]) for r in rows])
    assert len(rows) == n * 99 and set(s) == set(range(1, n + 1)) and (np.bincount(s)[1:] == 99).all()
    assert ((t - 1) % 10 + 1 == f).all() and t.min() == 2 and t.max() == 100
    kinds = [k for k in rows[0] if k not in ("subj", "trial", "fold")]
    out = {k: np.bincount(s, np.array([float(r[k]) for r in rows]))[1:] for k in kinds}
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def group(sample, model, n):
    tot = np.zeros(n)
    count = 0
    for f in range(1, 11):
        r = rds.read(f"output/pooled/cv/{sample}/{model}_fold{f:02d}.rds")
        s = np.asarray(r["fit"]["subj"], int)  # numbers in the full sample; the two repeated records are left out
        assert len(set(s)) == n
        o = s.argsort().argsort()  # place among the people kept, as in script 54b
        lp = np.asarray(r["heldout_lp"], float)
        assert np.isfinite(lp).all() and lp.shape[0] == n
        x = np.asarray(r["fit"]["heldout_ll"], float)
        assert np.abs(lp.sum(1) - x).max() < 1e-6
        tot[o] += x
        count += lp.shape[1]
    assert count == 99
    return tot


def alone(sample, n):
    d = rds.read(f"output/prereg/stacking_{sample}.rds")
    s = np.asarray(d["rows"]["subj"], int)
    assert len(s) == n * 99 and (np.bincount(s)[1:] == 99).all()
    c = d["lpd"].dimnames[1]
    out = {m: np.bincount(s, np.asarray(d["lpd"][:, c.index(m)], float))[1:] for m in ("vse", "eef", "orl", "orl_alpha")}
    if sample == "horstmann":
        h = rds.read("output/hybrid/score_horstmann.rds")["lpd_h"]
        nova = np.asarray(h[:, h.dimnames[1].index("hybrid")], float)
    else:
        nova = np.asarray(rds.read(f"output/hybrid/nova_{sample}.rds")["nova"], float)
    assert len(nova) == len(s)
    out["nova"] = np.bincount(s, nova)[1:]
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def test(d):
    se = d.std(ddof=1) * math.sqrt(len(d))
    return d.sum(), se, d.sum() / se, int((d > 0).sum()), len(d)


def main(check):
    if not check:
        print("Paper 3, exploratory: networks against models that carry as many numbers (scripts/116_paper3_same_size.py)")
        print("Each line: network minus model, summed log-probability of the held-out choices; described, no pass mark")
    good = True
    for i, (sample, n) in enumerate(SAMPLES.items()):
        net = networks(sample, n)
        fits = {"group": {m: group(sample, m, n) for m in NAMES}, "alone": alone(sample, n)}
        if check:
            print(f"{sample}: files line up, {n} people, 99 choices each, no missing values")
            for (k, m, how), want in KNOWN.items():
                got = (net[k] - fits[how][m]).sum()
                ok = abs(got - want[i]) < 0.06
                good &= ok
                print(f"  {'PASS' if ok else 'FAIL'}  {k} minus {NAMES[m]} ({how}): {got:+.1f}, already reported {want[i]:+.1f}")
            continue
        for size, (a, b, models) in SIZES.items():
            print(f"\n{sample} ({n} people), {size} dynamical variables")
            for how, words in (("group", "group prior"), ("alone", "each person alone")):
                for m in models:
                    for k, label in (a, b):
                        s, se, z, better, N = test(net[k] - fits[how][m])
                        print(f"  {label:28s} - {NAMES[m]:11s} ({words:17s}) {s:+9.1f}  SE {se:6.1f}  z {z:6.2f}  better for {better:3d} of {N}")
    if check:
        print("THE CHECK PASSED" if good else "THE CHECK FAILED")


main(len(sys.argv) > 1 and sys.argv[1] == "check")
