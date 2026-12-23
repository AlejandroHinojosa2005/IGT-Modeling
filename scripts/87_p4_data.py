#!/usr/bin/env python3
"""Paper 4: load a data set for the networks. Training and validation people only. Written December 23, 2026.

  d = load_p4_data.fan("train")          # or "validation". Test people are refused (p4_split.py)
gives a dict of arrays as script 80 wants it, plus
  person    for each row, whose row it is (0, 1, 2, ...)
  cue       rows x trials: what the screen shows before the choice, as a whole number
  screen    rows x trials x numbers: the same for the ceiling model
One rule for the size of outcomes: gains and losses of a task are divided by ONE number, their typical size (root mean square) over the training people. Never
two numbers: then nobody could say any more if losses weigh more than gains.
Rules of the plan that this script keeps: first sessions only (second sessions wait for paper 5); no questionnaire or symptom score is read, only the columns
named here; a row of a test person is skipped before anything in it but the id is looked at.

  ~/.venvs/p4/bin/python scripts/87_p4_data.py          # loads each data set and writes counts to output/p4/data_check.txt
Data sets so far: fan (Fan et al., 2023). The others follow.
"""
import csv, glob, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RAW = os.path.join(ROOT, "data-raw"); sys.path.insert(0, HERE)
from p4_split import people

def find(pattern):
    p = sorted(glob.glob(os.path.join(RAW, pattern), recursive=True)); return p[0] if p else sys.exit(f"Not found: data-raw/{pattern}")
_fan = {}
def fan_rows():
    """{part: {id: rows (block, trial, choice, condition, outcome)}} for training and validation people. Read once."""
    if _fan: return _fan
    ok = {i: part for part in ("train", "validation") for i in people("fan", part)}; _fan.update(train={}, validation={})
    for k in (1, 2):
        with open(find(f"fan_2023/**/exp{k}_bandit_task_scale.csv"), newline="", encoding="utf-8-sig") as f:
            r = csv.reader(f); h = next(r); who = h.index("sub"); cols = [h.index(c) for c in ("block", "trial", "C", "cond", "reward")]
            for x in r:
                i = f"{k}-{x[who]}"
                if i in ok: _fan[ok[i]].setdefault(i, []).append([float(x[c]) for c in cols])
    return _fan
def fan(part):
    """Two options, 30 blocks of 10 choices, new options in every block. Each option is labeled on the screen as steady or fluctuating. One row = one block."""
    R = fan_rows(); size = np.sqrt(np.mean(np.concatenate([np.array(v)[:, 4] for v in R["train"].values()]) ** 2)); ids = sorted(R[part]); X = []
    for i in ids: a = np.array(R[part][i]); X.append(a[np.lexsort((a[:, 1], a[:, 0]))].reshape(30, 10, 5))          # stops here if someone does not have 30 blocks of 10
    X = np.concatenate(X); assert (X[..., 1] == np.arange(1, 11)).all() and (X[..., 0] == X[:, :1, 0]).all() and np.isin(X[..., 2], (0, 1)).all() and np.isin(X[..., 3], (1, 2, 3, 4)).all() and (X[..., 3] == X[:, :1, 3]).all(), "Fan's rows are not what the README says"
    y = X[..., 4] / size; one = np.ones(y.shape, np.float32); reset = 0 * one; reset[:, 0] = 1; cond = X[..., 3].astype(int); drifts = np.stack([np.isin(cond, (1, 3)), np.isin(cond, (2, 3))], -1).astype(np.float32)          # 1 FS, 2 SF, 3 FF, 4 SS: left, right
    return dict(choice=X[..., 2].astype(np.int32), gain=np.maximum(y, 0).astype(np.float32), loss=np.maximum(-y, 0).astype(np.float32), left=0 * one, reset=reset, score=one, seen=one, n_options=2, batch=960,
                person=np.repeat(np.arange(len(ids)), 30), cue=cond - 1, screen=drifts, size=float(size))
SETS = {"fan": fan}

def main():
    S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4, what the loader gives, {time.strftime('%Y-%m-%d %H:%M')}. Counts only.")
    for name, f in SETS.items():
        for part in ("train", "validation"):
            d = f(part); n = d["person"].max() + 1; say(f"{name}, {part}: {n} people, {int(d['score'].sum())} choices, {d['choice'].shape[0]} rows of {d['choice'].shape[1]}; outcomes above zero {np.mean(d['gain'] > 0):.0%}, below zero {np.mean(d['loss'] > 0):.0%}; divided by {d['size']:.2f} points; largest after that {max(d['gain'].max(), d['loss'].max()):.1f}; cues on the screen: {len(np.unique(d['cue']))}")
        try: people(name, "test"); say("  PROBLEM: test people were given out"); sys.exit(1)
        except PermissionError: say(f"  {name}: test people are refused, as they should be")
    out = os.path.join(ROOT, "output", "p4"); os.makedirs(out, exist_ok=True); open(os.path.join(out, "data_check.txt"), "w").write("\n".join(S) + "\n")
if __name__ == "__main__": main()
