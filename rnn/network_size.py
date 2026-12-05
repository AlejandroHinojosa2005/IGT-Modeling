"""Paper 3, exploratory (H3DSB's planned exploratory analyses, item 4, the three parts that need no new runs). Set
before it is run (notes/paper3_notes.md, "Before writing", December 5, 2026). From saved predictions only:

  Part 1. How held-out prediction changes with the number of the networks' dynamical variables (units): each network
          type of the real run (per-person students of each type, distilled from the teacher, rnn/run_real.py), and the
          teacher, against NOVA + habit and NOVA (group prior, ten folds; scripts 66b and 54), on every held-out choice.
          Dynamical variables: plain k = k; diagonal4 = 4; deckwise k = 4k (k per deck); teacher = 50. For reference,
          NOVA carries 12 (each deck's EV, EF and perseverance) and NOVA + habit 16.
  Part 2. The same for the forward networks (one network per type, shared by a whole sample, trained on the other
          sample; rnn/run_forward.py), against NOVA's and NOVA + habit's forward predictions (script 57: each choice
          predicted from a fit to the earlier trials only, under the other sample's group prior). NOVA + habit's are
          used once they exist (kodiak/forward_habit.sh).
  Part 3. On the 104 participants Centaur never trained on (17 Horstmann, 87 replication; centaur/centaur70b_scores.csv,
          as script 57b), the forward networks against Centaur, NOVA and NOVA + habit, on the same choices.
Each comparison: per-person sum of log-probability differences, summed over people; SE = sd x sqrt(n); z; how many
people are better off. Part 1's "networks with as many numbers as NOVA" are deckwise3 and plain12 (12 each).
numpy only. Usage (from the project folder): python3 rnn/network_size.py > output/rnn/network_size.txt
"""
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, "rnn")
import rds

DUPLICATES = {17, 299}          # replication rows left out of replication438 (script 43's duplicate_rows)
N = {"horstmann": 162, "replication438": 438}
TYPES = ["plain1", "plain2", "plain3", "plain4", "plain8", "plain12", "plain20", "diagonal4", "deckwise1",
         "deckwise2", "deckwise3", "plain50"]
UNITS = {"plain1": 1, "plain2": 2, "plain3": 3, "plain4": 4, "plain8": 8, "plain12": 12, "plain20": 20, "plain50": 50,
         "diagonal4": 4, "deckwise1": 4, "deckwise2": 8, "deckwise3": 12, "teacher": 50}


def heldout_model(data, model, n):
    lp = np.full((n, 99), np.nan)
    for f in range(1, 11):
        x = np.asarray(rds.read(f"output/pooled/cv/{data}/{model}_fold{f:02d}.rds")["heldout_lp"])
        trials = [t for t in range(2, 101) if (t - 1) % 10 + 1 == f]
        lp[:, np.array(trials) - 2] = x
    return lp


def heldout_networks(data, n):
    cols = {}
    with open(f"output/rnn/real/{data}_heldout.csv") as fh:
        rows = list(csv.DictReader(fh))
    for c in rows[0]:
        if c in ("subj", "trial", "fold"):
            continue
        a = np.full((n, 99), np.nan)
        for r in rows:
            a[int(r["subj"]) - 1, int(r["trial"]) - 2] = float(r[c])
        cols[c] = a
    return cols


def forward_model(fw_dir, model):
    """Script 57's forward predictions (all parts): rows keyed by the source data set's participant number."""
    files = sorted(f for f in glob.glob(f"output/forward/{fw_dir}/{model}_part*.rds") if "_quick" not in f)
    if not files:
        return None
    out = {}
    for f in files:
        x = rds.read(f)
        lp = np.asarray(x["lp"])
        names = x["lp"].dimnames[0]
        for i, s in enumerate(names):
            out[int(float(s))] = lp[i]
    return out


def compare(a, b, label, w=None):
    """a, b: people x trials log-probabilities; w: which choices count (default: all)."""
    m = np.ones_like(a, bool) if w is None else w
    d = np.where(m, a - b, 0).sum(1)
    keep = m.any(1)
    d = d[keep]
    n = len(d)
    se = d.std(ddof=1) * np.sqrt(n)
    print(f"  {label:44s} {d.sum():+9.1f}  SE {se:6.1f}  z {d.sum() / se:6.2f}  better for {int((d > 0).sum()):3d} of {n}")


def main():
    print("Paper 3, exploratory: the networks by size, and against Centaur (rnn/network_size.py)")
    print("Each line: first minus second, summed log-probability of the choices made; SE, z, people better off.")

    print("\nPart 1. Per-person networks (held out, ten folds) by number of dynamical variables")
    for data in ("horstmann", "replication438"):
        n = N[data]
        nets = heldout_networks(data, n)
        nh, nv = heldout_model(data, "nova_habit", n), heldout_model(data, "nova", n)
        assert np.isfinite(nh).all() and np.isfinite(nv).all()
        print(f"\n{data} ({n} people). NOVA + habit total {nh.sum():.1f}; NOVA {nv.sum():.1f}")
        order = sorted([c for c in nets if c in UNITS], key=lambda c: (UNITS[c], c)) + ["students"]
        for c in order:
            u = UNITS.get(c)
            tag = f"{c} ({u} variables)" if u else f"{c} (the type chosen in each round)"
            compare(nets[c], nh, f"{tag} - NOVA + habit")
            compare(nets[c], nv, f"{'':{len(tag)}s} - NOVA")

    print("\nPart 2. Forward networks (one per type, trained on the other sample) against forward NOVA and NOVA + habit")
    fw = {"horstmann": ("replication438_to_horstmann", "horstmann_prior-replication438", None),
          "replication438": ("horstmann_to_replication438", "replication", DUPLICATES)}
    keep_ids = {"horstmann": list(range(1, 163)),
                "replication438": [i for i in range(1, 441) if i not in DUPLICATES]}
    F = {}
    for data, (npz, fw_dir, _) in fw.items():
        z = np.load(f"output/rnn/forward/{npz}.npz")
        ids = keep_ids[data]
        models = {}
        for mname in ("nova", "nova_habit"):
            fm = forward_model(fw_dir, mname)
            if fm is not None and all(i in fm for i in ids):
                models[mname] = np.array([fm[i] for i in ids])
        F[data] = (z, ids, models)
        print(f"\n{data} ({len(ids)} people), trained on the other sample; chosen type: {z['chosen']}")
        if "nova_habit" not in models:
            print("  (NOVA + habit's forward predictions not there yet: run kodiak/forward_habit.sh)")
        for t in [t for t in TYPES if f"test_lp_{t}" in z.files]:
            a = z[f"test_lp_{t}"]
            for mname, b in models.items():
                compare(a, b, f"{t} ({UNITS[t]} variables) - forward {mname}")

    print("\nPart 3. The 104 participants Centaur never trained on: forward networks, NOVA, NOVA + habit and Centaur")
    cz = {}
    with open("centaur/centaur70b_scores.csv") as fh:
        for r in csv.DictReader(fh):
            if 2 <= int(r["trial"]) <= 100:
                cz[(r["sample"], int(r["subj"]), int(r["trial"]))] = float(r["lp_4"])
    for data, sample in (("horstmann", "horstmann"), ("replication438", "replication")):
        z, ids, models = F[data]
        people = sorted({s for (smp, s, _) in cz if smp == sample})
        dropped = [s for s in people if s not in ids]
        people = [s for s in people if s in ids]
        rows = [ids.index(s) for s in people]
        C = np.array([[cz.get((sample, s, t), np.nan) for t in range(2, 101)] for s in people])
        w = np.isfinite(C)
        C = np.where(w, C, 0)
        print(f"\n{data}: {len(people)} people Centaur scored ({int(w.sum())} choices)"
              f"{'; left out as repeated records: ' + str(dropped) if dropped else ''}")
        print(f"  Centaur total {C[w].sum():.1f}")
        chosen = str(z["chosen"])
        for t in [chosen] + [t for t in ("deckwise3", "plain12") if t != chosen and f"test_lp_{t}" in z.files]:
            a = z[f"test_lp_{t}"][rows]
            compare(a, C, f"forward {t} - Centaur", w)
            for mname, b in models.items():
                compare(a, b[rows], f"forward {t} - forward {mname}", w)
        for mname, b in models.items():
            compare(b[rows], C, f"forward {mname} - Centaur", w)
        if len(models) == 2:
            compare(models["nova_habit"][rows], models["nova"][rows], "forward NOVA + habit - forward NOVA", w)


if __name__ == "__main__":
    main()
