"""Paper 3, check on simulated players: score step 5's held-out predictions against the pass rules (registration Q19).

It passes if
  1. on the PVL-Delta and NOVA players, the students close at least half the gap between guessing (log 1/4 per
     choice) and the generating model with its true parameters, summed over every scored choice (trials 2-100);
  2. on the random players, the students do not beat guessing: z <= 1.645 for the students minus log 1/4.
Also reported, without a pass mark: the students against the refit generating model (when its ten-fold refit is in
output/rnn/refit/), the teacher, every student type held fixed across rounds, and the number of dynamical
variables after which more stop helping: the fewest among the types whose held-out score is not worse than the best
type's (one-sided z <= 1.645, paired by person).

Usage (from the project folder): python3 rnn/score_check.py [pvl nova random]
"""
import json
import os
import sys

import numpy as np

import igt_rnn as R
from run_check import load_csv

LOG4 = np.log(0.25)


def z_of(d):
    """Sum, standard error (sd x sqrt(N)) and z of per-person differences d."""
    se = d.std(ddof=1) * np.sqrt(len(d))
    return d.sum(), se, d.sum() / se


def assemble(set_name, base="output/rnn/check"):
    """Held-out log-probabilities (people x 100, NaN where not scored) for the students, the teacher and each type."""
    choice, _, _, lp_true = load_csv(f"output/rnn/sim_{set_name}.csv")
    n = choice.shape[0]
    blank = lambda: np.full((n, R.N_TRIALS), np.nan)
    students, teacher = blank(), blank()
    by_type = {name: blank() for name, _, _ in R.STUDENT_TYPES}
    chosen, metas = [], []
    for f in range(1, 11):
        path = os.path.join(base, set_name, f"round_{f:02d}.npz")
        if not os.path.exists(path):
            return None
        z = np.load(path)
        cols = z["test_trials"] - 1
        ct = str(z["chosen_type"])
        chosen.append(ct)
        students[:, cols] = z[f"test_lp_{ct}"]
        teacher[:, cols] = z["teacher_test_lp"]
        for name in by_type:
            by_type[name][:, cols] = z[f"test_lp_{name}"]
        metas.append(json.loads(str(z["meta"])))
    assert not np.isnan(students[:, 1:]).any() and np.isnan(students[:, 0]).all()
    return dict(choice=choice, lp_true=lp_true, students=students, teacher=teacher, by_type=by_type,
                chosen=chosen, metas=metas)


def refit_lp(set_name, n):
    """The generating model refit with paper 2's ten folds (scripts/62_rnn_check_refit.R), if it has been run."""
    out = np.full((n, R.N_TRIALS), np.nan)
    for f in range(1, 11):
        path = f"output/rnn/refit/{set_name}_fold{f:02d}.csv"
        if not os.path.exists(path):
            return None
        a = np.genfromtxt(path, delimiter=",", names=True)
        out[a["player"].astype(int) - 1, a["trial"].astype(int) - 1] = a["lp"]
    return out


def score(set_name):
    a = assemble(set_name)
    if a is None:
        print(f"{set_name}: not every round is done yet")
        return None
    per = lambda lp: np.nansum(lp[:, 1:], axis=1)          # per person, trials 2-100
    n_choices = 99 * a["choice"].shape[0]
    s, t = per(a["students"]), per(a["teacher"])
    guess = np.full_like(s, 99 * LOG4)
    res = {"set": set_name, "chosen_types": a["chosen"],
           "students_mean_p": float(np.exp(s.sum() / n_choices)),
           "teacher_mean_p": float(np.exp(t.sum() / n_choices))}
    if set_name == "random":
        tot, se, z = z_of(s - guess)
        res.update(students_minus_guess=float(tot), se=float(se), z=float(z), passed=bool(z <= 1.645))
    else:
        g = per(a["lp_true"])
        gap = g.sum() - guess.sum()
        closed = (s.sum() - guess.sum()) / gap
        res.update(true_mean_p=float(np.exp(g.sum() / n_choices)), gap_closed=float(closed), passed=bool(closed >= 0.5))
        rf = refit_lp(set_name, a["choice"].shape[0])
        if rf is not None:
            tot, se, z = z_of(s - per(rf))
            res.update(students_minus_refit=float(tot), refit_se=float(se), refit_z=float(z),
                       refit_mean_p=float(np.exp(per(rf).sum() / n_choices)))
    # Every type held fixed across rounds, and the number of dynamical variables after which more stop helping
    totals = {name: per(lp) for name, lp in a["by_type"].items()}
    best = max(totals, key=lambda k: totals[k].sum())
    table = []
    for name, kind, units in R.STUDENT_TYPES:
        d = totals[name] - totals[best]
        z = 0.0 if name == best else z_of(d)[2]
        table.append(dict(type=name, dynamical=R.n_dynamical(kind, units), total=float(totals[name].sum()),
                          minus_best=float(d.sum()), z=float(z), times_chosen=a["chosen"].count(name)))
    ok = [r for r in table if r["z"] >= -1.645]
    res["best_type"] = best
    res["dynamical_after_which_more_stop_helping"] = min(r["dynamical"] for r in ok)
    res["types"] = table
    return res


def main():
    sets = sys.argv[1:] or ["pvl", "nova", "random"]
    out = {}
    for s in sets:
        r = score(s)
        if r is None:
            continue
        out[s] = r
        print(f"\n== {s} ==")
        for k, v in r.items():
            if k != "types":
                print(f"  {k}: {v}")
        print("  type        dyn.vars   held-out total   minus best      z   chosen")
        for t in r["types"]:
            print(f"  {t['type']:10s} {t['dynamical']:8d} {t['total']:16.1f} {t['minus_best']:12.1f} {t['z']:6.2f} "
                  f"{t['times_chosen']:6d}")
    if out:
        with open("output/rnn/check_results.json", "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
