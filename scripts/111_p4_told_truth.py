#!/usr/bin/env python3
"""Paper 4: is H2 worth keeping? Written December 27, 2026, after script 110 and before the registration.

H2 in its first form is broken (see script 110). This is the modified form: the same trained model is told the TRUE number of choices left, and then the WRONG one (6 instead of 1, 1 instead of 6).
Nothing else changes: the same person, the same game, the same four shown outcomes. If people use the number, and the model has learned how, the true number predicts their first free choice better.
The difference is taken for every person, so z is over people, and the games themselves cannot make it.
Fixed before the run: H2 stays only if our network (each game its own network, price 0.0003) gains with z > 1.645 AND at least a quarter of a percent of what it can predict at that choice (the size
bar of the other tests). Otherwise H2 is dropped. The other models are there to compare.
Validation people (session 1) only; test people are not read.

  ~/.venvs/p4/bin/python scripts/111_p4_told_truth.py          # about a minute
Writes output/p4/told_truth.txt. Needs scripts 93, 94, 95 and 110 and the weights of job 12.
"""
import os, sys
import importlib.util, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OLD = os.path.join(ROOT, "output", "p4", "explore", "weights"); BAR = .0025
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
def first_loss(f, d):
    """The loss of each game's first free choice, told the truth and told the other number. f(d): the chance of option 1 at every choice."""
    X = load("p4horizon", "110_p4_horizon_look.py"); long_ = d["left"][:, 0] > .5; y = d["choice"][:, 4]; short6, short1 = f(X.told(d, True))[:, 4], f(X.told(d, False))[:, 4]; loss = lambda p: -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1)); a, b = loss(short6), loss(short1); return np.where(long_, a, b), np.where(long_, b, a), long_
def verdict(true, wrong, d, only=None):
    use = (d["score"][:, 4] > 0) & (True if only is None else only); P = d["person"]; n = P.max() + 1; per = lambda x: np.bincount(P[use], x[use], n) / np.maximum(np.bincount(P[use], minlength=n), 1); g = per(wrong - true); s = g.std(ddof=1); return dict(gain=g.mean(), z=g.sum() / (s * np.sqrt(n)) if s > 1e-12 else 0., up=(g > 0).mean(), share=g.mean() / (np.log(2) - per(true).mean()), loss=per(true).mean())
def main():
    E = load("p4explore", "95_p4_explore.py"); T = load("p4tasks", "93_p4_tasks.py"); H = E.H; d = T.load("horizon", "validation"); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); file = lambda n: os.path.join(OLD, n.replace(" ", "-").replace("'", "") + ".pkl"); get = lambda n: pickle.load(open(file(n), "rb")); has = lambda n: os.path.exists(file(n))
    key = np.concatenate([d["choice"][:, :4], np.round(d["gain"][:, :4], 5)], 1); both = np.concatenate([key, d["left"][:, :1]], 1); k, kb = len(np.unique(key, axis=0)), len(np.unique(both, axis=0))
    say(f"Paper 4: does the true number of choices left predict the first free choice better than the wrong one? {time.strftime('%Y-%m-%d %H:%M')}. {d['person'].max() + 1} validation people, session 1; test people were not read."); say(f"{k} different games, {kb} pairs of a game and its number of choices left: {'every game always had the same number, so a model could also know the number from the game' if k == kb else 'the same game was given with both numbers'}.\n")
    say(f"  {'':44s}{'loss, told the truth':>22s}{'gain over the wrong number':>28s}{'z':>7s}{'people up':>11s}{'part of what it predicts':>26s}{'z, 1 left':>11s}{'z, 6 left':>11s}"); keep = None
    def row(name, f):
        a, b, long_ = first_loss(f, d); v = verdict(a, b, d); s1, s6 = verdict(a, b, d, ~long_), verdict(a, b, d, long_); say(f"  {name:44s}{v['loss']:22.4f}{v['gain']:+28.4f}{v['z']:7.1f}{v['up']:11.0%}{v['share']:26.2%}{s1['z']:11.1f}{s6['z']:11.1f}"); return v
    net = lambda who, b: [get(f"{who}_network_{b}_{s}")["p"] for s in E.STARTS if has(f"{who}_network_{b}_{s}")]
    for who, name in (("horizon", "our network"), ("together", "one network for all games")):
        for b in E.BETAS[:2]:
            ps = net(who, b)
            if ps: v = row(f"{name}, price {b:g}", lambda q: np.mean([E.probs("network", p, q) for p in ps], 0)); keep = v if keep is None else keep
    for m in H.models_of("horizon"):
        q = [get(f"horizon_standard_{m}_{s}") for s in E.STARTS if has(f"horizon_standard_{m}_{s}")]
        if q and m != "last outcome only": p = min(q, key=lambda x: x["of"]["horizon"]["L"].sum())["p"]; row(m, lambda x: E.probs(H.MODELS[m][0], p, x))
    ok = keep["z"] > 1.645 and keep["share"] >= BAR; say(f"\nThe rule set before the run: {'H2 STAYS, in the modified form' if ok else 'H2 IS DROPPED'} (z {keep['z']:.1f}, needed more than 1.645; {keep['share']:.2%} of what the network predicts, needed {BAR:.2%})."); open(os.path.join(ROOT, "output", "p4", "told_truth.txt"), "w").write("\n".join(S) + "\n"); print("-> output/p4/told_truth.txt")
if __name__ == "__main__": main()
