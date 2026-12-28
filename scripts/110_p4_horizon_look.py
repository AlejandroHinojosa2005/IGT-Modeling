#!/usr/bin/env python3
"""Paper 4: what do people do in the Horizon game when more choices are left? Written December 27, 2026, before the registration, because H2 cannot stay as it is.

H2 says: told that more choices are left, the network chooses more freely. The run of the scoring on validation people (job 13) showed two problems:
  1  everyone in session 1 was shown the same 80 games, so at the first free choice the network says the same for every person. A z over people then means nothing (it was minus infinity)
  2  the direction was wrong: the option with the lower average got 18.9% with 1 choice left and 16.1% with 6, and the people themselves 13.1% and 11.2%
This script looks before anything is changed. Two measures at the first free choice (Wilson et al., 2014), each with 1 and with 6 choices left:
  random      both options seen twice: how often the option with the lower average is chosen
  curious     one option seen once, the other three times: how often the option seen once is chosen
People: a z over people. Models: the same games are given twice, once with "1 left" and once with "6 left", and nothing else changed; the difference is the effect of being told, one number for each
game, z over the games. So the games themselves cannot make the difference.
Training and validation people (session 1); test people are not read.

  ~/.venvs/p4/bin/python scripts/110_p4_horizon_look.py          # a minute
Writes output/p4/horizon_look.txt. Needs scripts 93, 94 and 95 and the weights of job 12.
"""
import os, sys
import importlib.util, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OLD = os.path.join(ROOT, "output", "p4", "explore", "weights")
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
def kinds(d):
    """For each game: which measure it belongs to, whether option 1 is the one that the measure counts, and whether 6 choices are left."""
    c, y = d["choice"][:, :4], d["gain"][:, :4] - d["loss"][:, :4]; n1 = (c == 1).sum(1); mean = np.stack([(y * (c == k)).sum(1) / np.maximum((c == k).sum(1), 1) for k in (0, 1)], 1); even = (n1 == 2) & (mean[:, 0] != mean[:, 1]); return even, np.isin(n1, (1, 3)), np.where(even, mean[:, 1] < mean[:, 0], n1 == 1), d["left"][:, 0] > .5
def z_of(x): x = np.asarray(x, float); s = x.std(ddof=1); return x.sum() / (s * np.sqrt(len(x))) if s > 1e-9 else np.nan
def people(d):
    even, odd, one, long_ = kinds(d); q = np.where(one, d["choice"][:, 4] == 1, d["choice"][:, 4] == 0) * 1.; P = d["person"]; n = P.max() + 1; avg = lambda w: np.bincount(P[w], q[w], n) / np.maximum(np.bincount(P[w], minlength=n), 1); r = []
    for w in (even, odd): a, b = avg(w & ~long_), avg(w & long_); r.append((a.mean(), b.mean(), z_of(b - a), n, (b > a).mean()))
    return r
def told(d, long_):
    """The same games, told that 1 or 6 choices are left. Our network gets this number with each of the four shown outcomes (left), Wilson's model from the screen."""
    q = {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in d.items()}; q["left"][:, :4] = 1. if long_ else 1 / 6; q["screen"][:, :5, 0] = 1. if long_ else 1 / 6; q["screen"][:, :5, 1] = float(long_); return q
def model(f, d):
    """f(d): the chance of option 1 at every choice. One row for each game that was shown."""
    even, odd, one, _ = kinds(d); a, b = (np.where(one, p, 1 - p) for p in (f(told(d, False))[:, 4], f(told(d, True))[:, 4])); key = np.concatenate([d["choice"][:, :4], np.round(d["gain"][:, :4], 5), np.round(d["loss"][:, :4], 5)], 1); _, first = np.unique(key, axis=0, return_index=True); r = []
    for w in (even, odd): i = first[w[first]]; r.append((a[i].mean(), b[i].mean(), z_of(b[i] - a[i]), len(i), (b[i] > a[i]).mean()))
    return r
def main():
    E = load("p4explore", "95_p4_explore.py"); T = load("p4tasks", "93_p4_tasks.py"); H, M = E.H, E.M; tr, va = T.load("horizon", "train"), T.load("horizon", "validation"); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); get = lambda n: pickle.load(open(os.path.join(OLD, n.replace(" ", "-").replace("'", "") + ".pkl"), "rb")); has = lambda n: os.path.exists(os.path.join(OLD, n.replace(" ", "-").replace("'", "") + ".pkl"))
    say(f"Paper 4: the first free choice of the Horizon game, {time.strftime('%Y-%m-%d %H:%M')}. Training and validation people, session 1; test people were not read."); key = np.concatenate([va["choice"][:, :4], np.round(va["gain"][:, :4], 5), np.round(va["loss"][:, :4], 5)], 1); n = va["person"].max() + 1; say(f"The {n} validation people were shown {len(np.unique(key, axis=0))} different games in {len(key)} games played: {'everyone saw the same games' if len(np.unique(key, axis=0)) <= 1.05 * len(key) / n else 'the games differ between people'}.")
    say("\n  random: both seen twice, the option with the lower average is chosen. curious: seen once against three times, the option seen once is chosen. 1 left -> 6 left (z; share of people or games that go up)"); say(f"  {'':44s}{'random':>34s}{'curious':>36s}"); cell = lambda r: f"{r[0]:7.1%} -> {r[1]:5.1%} (z {r[2]:5.1f}; {r[4]:.0%} of {r[3]})"; row = lambda name, r: say(f"  {name:44s}{cell(r[0]):>34s}{cell(r[1]):>36s}")
    row("people, training", people(tr)); row("people, validation", people(va)); net = lambda who, b: [get(f"{who}_network_{b}_{s}")["p"] for s in E.STARTS if has(f"{who}_network_{b}_{s}")]; mean = lambda ps: lambda d: np.mean([E.probs("network", p, d) for p in ps], 0); say("  told, everything else the same:")
    for b in E.BETAS:
        for who, name in (("horizon", "our network"), ("together", "one network for all games")):
            if net(who, b): row(f"{name}, price {b:g}", model(mean(net(who, b)), va))
    r = get("horizon_rule"); row("the smallest rule of job 12", model(lambda d: E.probs(E.run, r["rule"], d), va))
    for m in H.models_of("horizon"):
        q = [get(f"horizon_standard_{m}_{s}") for s in E.STARTS if has(f"horizon_standard_{m}_{s}")]
        if q and m != "last outcome only": p = min(q, key=lambda x: x["of"]["horizon"]["L"].sum())["p"]; row(m, model(lambda d: E.probs(H.MODELS[m][0], p, d), va))
    open(os.path.join(ROOT, "output", "p4", "horizon_look.txt"), "w").write("\n".join(S) + "\n"); print("-> output/p4/horizon_look.txt")
if __name__ == "__main__": main()
