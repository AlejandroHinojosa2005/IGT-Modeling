"""Paper 3, exploratory: the checks a critic would ask for, from predictions that were already saved. Set December 28,
2026, after every registered result was in, so nothing here is a registered test. No model is fit, no data-raw file is
read: every number comes from the per-person and per-choice results that scripts 54, 64, 66b, 66g and 67b saved.

  1. Is habit's gain in the two test samples (T1, T2) as large per person as in the build sample? Is it one effect?
     How many people does it rest on? (also against NOVA refit the same way as NOVA + habit)
  2. "Habit gained 46% as much as the networks": how sure is that share?
  3. Is the difference between the substance users and the controls itself a difference?
  4. N4 (the loss-stay index) without the 104 people on whom Centaur's lead after losses was first seen
  5. N4 looks only at choices where the person stayed, so a predictor that says "stay" more often gains there and pays
     when people leave. The fair question uses only what was known before the choice: after a loss (stay or switch), who
     predicts better? For the students against NOVA, the mix of ten against the mix of nine, and NOVA + habit against
     NOVA, by situation.
  6. The registered tests under a correction for their number (Bonferroni, ten predictions that were run)

Every total is a sum over people, SE = sd x sqrt(N), z = total / SE, as in the paper.
Usage (from the project folder; about one minute):
  ~/.venvs/p4/bin/python scripts/114_paper3_defences.py > output/pooled/paper3_defences.txt
"""
import csv
import math
import sys

import numpy as np

sys.path.insert(0, "rnn")
import rds  # noqa: E402

rng = np.random.default_rng(114)
BOOT = 20000


def p1(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def test(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    se = d.std(ddof=1) * math.sqrt(len(d))
    return dict(sum=d.sum(), se=se, z=d.sum() / se, better=int((d > 0).sum()), n=len(d))


def line(label, d):
    r = test(d)
    print(f"  {label:58s} {r['sum']:+9.1f}  SE {r['se']:6.1f}  z {r['z']:6.2f}  better for {r['better']:3d} of {r['n']:3d}")
    return r


def signed_rank(d):
    """Wilcoxon's signed-rank test, one-sided, normal approximation (no ties in these data)."""
    d = np.asarray(d, float)
    r = np.abs(d).argsort().argsort() + 1.0
    n = len(d)
    w = r[d > 0].sum()
    return (w - n * (n + 1) / 4) / math.sqrt(n * (n + 1) * (2 * n + 1) / 24)


def cv(sample, model):
    tot, people, lp = None, None, {}
    for f in range(1, 11):
        r = rds.read(f"output/pooled/cv/{sample}/{model}_fold{f:02d}.rds")
        o = np.argsort(r["fit"]["subj"])
        x = np.asarray(r["fit"]["heldout_ll"])[o]
        tot = x if tot is None else tot + x
        people = np.asarray(r["fit"]["subj"])[o]
        lp[f] = np.asarray(r["heldout_lp"])[o]
    return tot, people, lp


names = {"replication438": "build sample (438)", "horstmann": "T1, Horstmann (162)", "ahn2014": "T2, Ahn et al. (125)"}
gain, gain_refit, folds = {}, {}, {}
for s in names:
    nova, people, _ = cv(s, "nova")
    habit, p2, lp = cv(s, "nova_habit")
    refit, p3, _ = cv(s, "nova_refit")
    assert (people == p2).all() and (people == p3).all()
    gain[s], gain_refit[s], folds[s] = habit - nova, habit - refit, lp

print("Paper 3, exploratory: checks a critic would ask for (scripts/114_paper3_defences.py)\n")
print("1. Habit's gain over NOVA in the three samples (held out)")
for s, n in names.items():
    r = line(n, gain[s])
    d = gain[s]
    print(f"      per person: mean {d.mean():.3f} (SE {r['se'] / r['n']:.3f}), median {np.median(d):.3f}; "
          f"one-sided p {p1(r['z']):.3f}; signed-rank z {signed_rank(d):.2f}, p {p1(signed_rank(d)):.3f}")
two = np.r_[gain["horstmann"], gain["ahn2014"]]
a, b = test(gain["horstmann"]), test(gain["ahn2014"])
total, se = a["sum"] + b["sum"], math.hypot(a["se"], b["se"])
print(f"  T1 and T2 together (sum of the two totals)                {total:+9.1f}  SE {se:6.1f}  z {total / se:6.2f}  "
      f"one-sided p {p1(total / se):.4f}; better for {(two > 0).sum()} of {len(two)}")
print(f"      median {np.median(two):.3f}; signed-rank z {signed_rank(two):.2f}, p {p1(signed_rank(two)):.3f}")
top = np.sort(two)[::-1]
print(f"      without the 5 people who gained most: {two.sum() - top[:5].sum():+.1f}; "
      f"without the 5 who gained and the 5 who lost most: {top[5:-5].sum():+.1f}")
a, b = test(gain_refit["horstmann"]), test(gain_refit["ahn2014"])
total, se = a["sum"] + b["sum"], math.hypot(a["se"], b["se"])
print(f"  the same two, against NOVA refit the same way             {total:+9.1f}  SE {se:6.1f}  z {total / se:6.2f}  one-sided p {p1(total / se):.4f}")
m = np.array([gain[s].mean() for s in names])
v = np.array([gain[s].var(ddof=1) / len(gain[s]) for s in names])
mu = (m / v).sum() / (1 / v).sum()
Q = ((m - mu) ** 2 / v).sum()
print(f"  one effect in the three samples? weighted mean per person {mu:.3f} (SE {math.sqrt(1 / (1 / v).sum()):.3f}); "
      f"heterogeneity Q {Q:.2f} on 2 df, p {math.exp(-Q / 2):.2f}")
b0 = test(gain["replication438"])
for s in ("horstmann", "ahn2014"):
    e = b0["z"] * math.sqrt(len(gain[s]) / 438)
    print(f"  if habit gained as much per person in {names[s]} as in the build sample, z would be about {e:.2f}, "
          f"and the test would be met {100 * p1(1.645 - e):.0f}% of the time")

R = rds.read("output/rnn/real_results.rds")["res"]
per = R["replication438"]["per"]
cols = per.dimnames[1]
stud = np.asarray(per[:, cols.index("students")] - per[:, cols.index("nova_pooled")], float)
h = gain["replication438"]
share, below = [], []
for _ in range(BOOT):
    i = rng.integers(0, 438, 438)
    share.append(h[i].sum() / stud[i].sum())
    below.append(stud[i].sum() <= 0)
share = np.array(share)
print("\n2. Habit's gain as a share of the students' gain over NOVA (build sample)")
print(f"  {h.sum():.1f} / {stud.sum():.1f} = {h.sum() / stud.sum():.2f}; 95% bootstrap interval over people "
      f"{np.percentile(share, 2.5):.2f} to {np.percentile(share, 97.5):.2f}")
A2 = stud.sum() ** 2 - 1.96 ** 2 * len(stud) * stud.var(ddof=1)
print(f"  the students' gain is 0 or less in {100 * np.mean(below):.1f}% of the resamples, so the share has no reliable interval; "
      f"Fieller's 95% interval is {'unbounded' if A2 < 0 else 'bounded'}")

A = rds.read("output/outside/ahn2014_results.rds")
g = np.array(A["group"])
c = A["per"].dimnames[1]
t2 = np.asarray(A["per"][:, c.index("nova_habit")] - A["per"][:, c.index("nova_pooled")], float)
assert np.abs(t2 - gain["ahn2014"]).max() < 1e-9
u, k = t2[g != "control"], t2[g == "control"]
d, s = u.mean() - k.mean(), math.sqrt(u.var(ddof=1) / len(u) + k.var(ddof=1) / len(k))
print("\n3. Habit's gain in Ahn et al.'s sample, users against controls")
line("the 78 users", u)
line("the 47 controls", k)
print(f"  mean per person, users {u.mean():.3f}, controls {k.mean():.3f}; difference {d:.3f} (SE {s:.3f}), z {d / s:.2f}, "
      f"two-sided p {2 * p1(abs(d / s)):.2f}")

print("\n4. N4 without the 104 people Centaur was scored on")
e_h, e_r = (np.asarray(R[x]["e_nova"], float) for x in ("horstmann", "replication438"))
seen_h = set(rds.read("output/forward/compare_horstmann_prior-replication438_habit_centaur.rds")["per"].dimnames[0])
seen_r = set(rds.read("output/forward/compare_replication_habit_centaur.rds")["per"].dimnames[0])
all_r = rds.read("output/forward/compare_replication438_habit.rds")["per"].dimnames[0]
out = np.r_[[str(i + 1) in seen_h for i in range(162)], [x in seen_r for x in all_r]].astype(bool)
assert out.sum() == 104
e = np.r_[e_h, e_r]
line("N4, everyone", e)
line("N4, without the 104", e[~out])
line("N4, the 104 only", e[out])

print("\n5. Who predicts better in each situation? Total gain, and the gain per choice (total / choices, 95% interval)")
print("   'after a loss' and 'after a gain' use only what was known before the choice; 'stayed' and 'switched' split by the choice itself")
for s, n in (("horstmann", "Horstmann (162)"), ("replication438", "replication (438)")):
    P = {q: np.asarray(x, float) for q, x in R[s]["P"].items()}
    subj = np.asarray(R[s]["rows"]["subj"]).astype(int)
    trial = np.asarray(R[s]["rows"]["trial"]).astype(int)
    rows = list(csv.DictReader(open(f"output/rnn/nova_misses_{s}.csv")))
    ids = {x: i + 1 for i, x in enumerate(sorted({int(q["subj"]) for q in rows}))}
    info = {(ids[int(q["subj"])], int(q["trial"])): (float(q["prev_net"]), q["stayed"] == "TRUE", float(q["nova_p_stay"])) for q in rows}
    net, stay, pstay = (np.array(x) for x in zip(*[info[(i, t)] for i, t in zip(subj, trial)]))
    stay = stay.astype(bool)
    assert np.abs(np.exp(P["nova_pooled"][stay]) - pstay[stay]).max() < 1e-9      # the same choices, in the same order
    hab = np.empty(len(subj))
    for f in range(1, 11):
        t_f = np.array([t for t in range(f, 101, 10) if t > 1])
        look = {t: j for j, t in enumerate(t_f)}
        for i in np.where((trial - 1) % 10 + 1 == f)[0]:
            hab[i] = folds[s][f][subj[i] - 1, look[trial[i]]]
    pairs = {"students - NOVA": P["students"] - P["nova_pooled"], "teacher - NOVA": P["teacher"] - P["nova_pooled"],
             "mix of ten - mix of nine": P["mix10"] - P["mix9"], "NOVA + habit - NOVA": hab - P["nova_pooled"]}
    loss = net < 0
    kinds = {"after a gain": ~loss, "  stayed": ~loss & stay, "  switched": ~loss & ~stay,
             "after a loss": loss, "  stayed ": loss & stay, "  switched ": loss & ~stay}
    print(f"\n {n}: choices " + ", ".join(f"{q.strip()} {x.sum()}" for q, x in kinds.items()))
    for q, d in pairs.items():
        print(f"  {q} (all choices {d.sum():+.1f})")
        for w, x in kinds.items():
            r = test(np.bincount(subj[x] - 1, d[x], minlength=subj.max()))
            m_ = x.sum()
            print(f"    {w:14s} {r['sum']:+8.1f}  SE {r['se']:6.1f}  z {r['z']:6.2f}  better for {r['better']:3d} of {r['n']:3d}   "
                  f"per choice {r['sum'] / m_:+.4f} ({(r['sum'] - 1.96 * r['se']) / m_:+.4f} to {(r['sum'] + 1.96 * r['se']) / m_:+.4f})")

print("\n6. The ten registered predictions that were run, corrected for their number (Bonferroni: z > 2.576 instead of 1.645)")
reg = {"N1": (-3.68, 1.87), "N2": (-8.08, -5.21), "N3": (10.09, 18.39), "N4": (8.17,), "N5": (4.33, 1.80), "T1": (1.69,),
       "T1b": (0.16,), "T2": (1.87,), "S1": (10.36,), "S2": (5.57,)}
for q, z in reg.items():
    print(f"  {q:4s} z {', '.join(f'{x:.2f}' for x in z):14s} as registered: {'met' if min(z) > 1.645 else 'not met':8s} corrected: "
          f"{'met' if min(z) > 2.576 else 'not met'}")
