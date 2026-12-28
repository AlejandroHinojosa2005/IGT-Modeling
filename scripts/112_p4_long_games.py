#!/usr/bin/env python3
"""Paper 4: what is behind the network's lead in the long games, and do the games need different parts? Written December 27, 2026, before H6 is changed.

Job 12: in the three short games (new options every 10 choices) a rule that we can write down keeps 99% of what the best model predicts. In the three long games (150 to 200 choices with the same four
options) it keeps 92 to 95%: our network has something that the rule has not. The lead is there from the first choices on and does not grow. Three questions before H6 is written:

  payoffs   Is the lead real, or does the network know the payoffs? In several games everyone saw the same payoffs. A person's next choice cannot depend on payoffs that he has not seen, but a flexible model
            can learn what people do in exactly these situations. Bahrami & Navajas had three sets of payoffs, so it can be tested there: learn from people who saw two of the sets, judge on people who saw
            the third ("new"); against the same number of people from all three sets ("seen"). Fixed before the run: the lead is real if the network beats the rule on new payoffs with z > 1.645; if less
            than half of the lead is left there, the 100% of job 12 is partly knowledge of the payoffs, and the paper says so for every game with shared payoffs
  gap       What closes the gap? Each candidate is added to the game's smallest rule, and to all parts: ten past outcomes kept as they were, in place of three (Eckstein et al., 2026, found that people
            keep single past outcomes in a game like this); three kinds of player side by side (the earlier choices tell which kind this is); both. Fixed before the run: a candidate explains the gap if it
            closes at least half of it with z > 1.645. (Routes are tested by script 104. The network has no place for routes, so they cannot be what the network has; they could add to both)
  swap      Do the games need different parts? The smallest rule of every game is fitted to every other game, with new numbers. Fixed before the run: if the lists of the other games do as well as the
            game's own list, within one point on average, then the parts can stand in for each other: one common rule is possible, but the paper cannot say which part a game needs. If they do worse, the
            games need different parts, and "one rule for all games" is wrong
Training people to fit, validation people to judge; test people are not read.

  ~/.venvs/p4/bin/python scripts/112_p4_long_games.py          # one to two hours on 16 cores; if it stops, run it again: finished models are kept
Writes output/p4/long_games/. Needs scripts 80, 86, 91, 93, 94, 95, 104 and 109 and the weights of job 12.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "long_games" if QUICK == 1 else "long_games_quick"); OLD = os.path.join(ROOT, "output", "p4", "explore", "weights"); CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2)))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
O = load("p4onerule", "109_p4_one_rule.py"); E, M, H, N = O.E, O.M, O.H, O.E.N; LONG = ("bahrami", "restless", "four-losses"); F = {}; MANY = 10; st = lambda n: max(20, int(n * QUICK))
def pick(d, rows):
    n = len(d["choice"]); q = {k: (v[rows] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in d.items()}; q["person"] = np.unique(q["person"], return_inverse=True)[1].ravel(); return q
def payoff_sets(T, group, d):
    """Which of the three sets of payoffs each row of the loaded data saw. Checked against the choices, so that no row can slip."""
    R = T.read(T.find("bahrami_navajas_2020/**/DataAllSubjectsRewards.csv")[0], "id", T.people("bahrami", group, False), ["choice", "payoff_group"]); X = np.array([R[i] for i in sorted(R)], float); ok = ~np.isnan(X[..., 0]); X = X[ok.mean(1) >= .8]; assert len(X) == len(d["choice"]) and (np.where(np.isnan(X[..., 0]), 1, X[..., 0]) - 1 == d["choice"])[d["seen"] > 0].all() and (X[..., 1] == X[:, :1, 1]).all(); return X[:, 0, 1].astype(int)
def ready(data): F.update(data); O.F.update(data)
def path(j): return os.path.join(OUT, "models", "_".join(str(x) for x in j).replace(" ", "-").replace(",", "") + ".pkl")
def rule(tr, stop, names, steps, seeds, lags=3, kinds=1, copies=4):
    """Four copies, then the parts, fitted twice more; then side by side for kinds of player."""
    E.LAGS = E.A.LAGS = lags; fit = lambda run, start: M.fit(run, start, tr, stop, steps, .02, seeds)[1]; K = tr["n_options"]; p = E.fresh(copies, (), tr, stop, steps, seeds); again = lambda p: fit(E.run, lambda k: H.shaken(p, k))
    if names: p = again(E.with_parts(p, names, K)); p = again(p)
    if kinds == 1: return E.run, p
    run, start = H.kinds(E.run, lambda k: p, n=kinds, size=.3); return run, fit(run, start)
def job(j):
    if os.path.exists(path(j)): return j, 0.
    t0 = time.time(); what, a, b, c = j[:4]
    if what == "payoffs":          # a: which people it learns from; b: the set that it is judged on; c: the model; then the start
        tr, stop, te = F[f"bahrami, {a}, {b}"]; s = j[4]
        if c == "network": p, _ = N.train([E.slim(tr)], [E.slim(stop)], 3e-4, seed=s, steps=st(3000), warmup=st(3000) // 4, every=st(3000)); L = E.net_losses(p, te)[0]
        elif c == "six kinds": g, q = H.MODELS["Kalman filter +, six kinds"]; L = M.losses(g, M.fit(g, lambda k: H.shaken(q(k), k), tr, stop, st(3000), .02, 3)[1], te)
        else: run, p = rule(tr, stop, F["lists"]["bahrami"] if c == "rule" else (), st(2000), 2); L = M.losses(run, p, te)
    else:                          # gap: a game, b the list, c what is added. swap: a game, b whose list
        tr, va = F[a]; add = dict(nothing=(3, 1), many=(MANY, 1), kinds=(3, 3), both=(MANY, 3))[c]; names = F["lists"].get(b, ()) if b != "all parts" else tuple(q for q in E.PARTS if q != "told"); names = names + ("replaying",) if add[0] > 3 and "replaying" not in names else names; run, p = rule(tr, va, names, st(2000), 2, *add); L = M.losses(run, p, va); E.LAGS = E.A.LAGS = 3
    E.jax.clear_caches(); pickle.dump(np.asarray(L, float), open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j)); return j, (time.time() - t0) / 60
def main():
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True); T = load("p4tasks", "93_p4_tasks.py"); t0 = time.time(); data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in E.TASKS}; old = lambda n: pickle.load(open(os.path.join(OLD, n + ".pkl"), "rb")); lists = {t: tuple(p for p in old(f"{t}_rule")["parts"] if p != "told") for t in E.TASKS}; price = 3e-4 if os.path.exists(os.path.join(OLD, "bahrami_network_0.0003_0.pkl")) else 1e-3; net = {t: np.mean([old(f"{t}_network_{price}_{s}")["of"][t]["L"].astype(float) for s in E.STARTS if os.path.exists(os.path.join(OLD, f"{t}_network_{price}_{s}.pkl"))], 0) for t in E.TASKS}
    tr, va = data["bahrami"]; gt, gv = payoff_sets(T, "train", tr), payoff_sets(T, "validation", va); sets = sorted(set(gt)); rng = np.random.default_rng(112)
    for g in sets: new = np.where(gt != g)[0]; same = np.sort(rng.choice(len(gt), len(new), replace=False)); stop = pick(va, np.where(gv != g)[0]); te = pick(va, np.where(gv == g)[0]); data[f"bahrami, new, {g}"] = (pick(tr, new), stop, te); data[f"bahrami, seen, {g}"] = (pick(tr, same), stop, te)
    data["lists"] = lists; jobs = [("payoffs", w, g, "network", s) for s in (0, 1) for g in sets for w in ("new", "seen")] + [("gap", t, l, c, 0) for c in ("both", "kinds", "many", "nothing") for t in LONG for l in ("all parts", t)] + [("payoffs", w, g, c, 0) for c in ("rule", "copies", "six kinds") for g in sets for w in ("new", "seen")] + [("swap", t, l, "nothing", 0) for t in E.TASKS for l in (*E.TASKS, "none", "all parts")]; print(f"{len(jobs)} models on {CORES} cores", flush=True)
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(data,)) as P:
        for i, (j, m) in enumerate(P.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    got = lambda *j: pickle.load(open(path(j), "rb")); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4: the network's lead in the long games, {'QUICK TEST, not a result, ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Judged on validation people; test people were not read.")
    # payoffs
    say(f"\n1. NEW PAYOFFS, Bahrami's game. Learned from {len(data[f'bahrami, new, {sets[0]}'][0]['choice'])} to {max(len(data[f'bahrami, new, {g}'][0]['choice']) for g in sets)} people; judged on {', '.join(str(int((gv == g).sum())) for g in sets)} people of the sets {', '.join(map(str, sets))}. Loss per choice"); R = {}; per = lambda l, d: M.per_person(l, d); n = np.concatenate([per(data[f"bahrami, new, {g}"][2]["score"], data[f"bahrami, new, {g}"][2]) for g in sets]); say(f"  {'':34s}{'payoffs seen':>14s}{'new payoffs':>14s}")
    for c, name in (("network", "our network"), ("rule", "its smallest rule (job 12's parts)"), ("copies", "four copies"), ("six kinds", "standard model, six kinds")):
        for w in ("seen", "new"): R[c, w] = np.concatenate([per(np.mean([got("payoffs", w, g, c, s) for s in ((0, 1) if c == "network" else (0,))], 0), data[f"bahrami, {w}, {g}"][2]) for g in sets])
        say(f"  {name:34s}{R[c, 'seen'].sum() / n.sum():14.4f}{R[c, 'new'].sum() / n.sum():14.4f}")
    z = lambda x: x.sum() / (x.std(ddof=1) * np.sqrt(len(x))); lead = {w: R["rule", w] - R["network", w] for w in ("seen", "new")}; left = lead["new"].sum() / lead["seen"].sum(); [say(f"  the network's lead over the rule, payoffs {w}: {lead[w].sum() / n.sum():+.4f} per choice, z = {z(lead[w]):.1f}") for w in lead]; say(f"  part of the lead that is left on new payoffs: {left:.0%} -> {'THE LEAD IS REAL' if z(lead['new']) > 1.645 else 'THE LEAD IS NOT SHOWN ON NEW PAYOFFS'}{'' if left >= .5 else ', but more than half of it was knowledge of these payoffs'}")
    # gap
    say("\n2. WHAT CLOSES THE GAP in the long games? Loss per choice; how much of the gap to our network is closed (z against the same rule without the addition). EXPLAINS: at least half, with z > 1.645")
    for t in LONG:
        d = data[t][1]; m = d["score"].sum(); say(f"  {t}: our network {net[t].sum() / m:.4f}")
        for l in (t, "all parts"):
            b = got("gap", t, l, "nothing", 0); gap = b.sum() - net[t].sum(); say(f"    {'the smallest rule' if l == t else 'all parts':20s}{b.sum() / m:.4f}, gap {gap / m:+.4f}" + "".join(f"; {name} {(b.sum() - x.sum()) / gap:.0%} (z {M.zscore(b, x, d):.1f}){' EXPLAINS' if (b.sum() - x.sum()) / gap >= .5 and M.zscore(b, x, d) > 1.645 else ''}" for name, x in ((k, got('gap', t, l, c, 0)) for k, c in (("+ ten past outcomes", "many"), ("+ three kinds of player", "kinds"), ("+ both", "both")))))
    # swap
    say("\n3. SWAPPED LISTS. Rows: whose list of parts; columns: the game that it is fitted to, with new numbers. Share of the best model here"); D = {t: data[t][1] for t in E.TASKS}; ch = {t: np.log(D[t]["n_options"]) * D[t]["score"].sum() for t in E.TASKS}; rows = (*E.TASKS, "none", "all parts"); L = {(t, l): got("swap", t, l, "nothing", 0) for t in E.TASKS for l in rows}; top = {t: min([net[t].sum()] + [L[t, l].sum() for l in rows]) for t in E.TASKS}; g = lambda t, l: (ch[t] - L[t, l].sum()) / (ch[t] - top[t]); say(f"  {'':14s}{'parts':>6s}" + "".join(f"{t:>13s}" for t in E.TASKS))
    for l in rows: say(f"  {l:14s}{len(lists[l]) if l in lists else 0 if l == 'none' else len(E.PARTS) - 1:6d}" + "".join(f"{f'[{g(t, l):.1%}]' if t == l else f'{g(t, l):.1%}':>13s}" for t in E.TASKS))
    own = {t: g(t, t) for t in E.TASKS}; oth = {t: np.mean([g(t, l) for l in E.TASKS if l != t]) for t in E.TASKS}; say(f"  {'other lists lose, points':20s}" + "".join(f"{100 * (own[t] - oth[t]):13.1f}" for t in E.TASKS)); worst = {t: min((l for l in E.TASKS if l != t), key=lambda l: g(t, l)) for t in E.TASKS}; say(f"  {'worst list for it':20s}" + "".join(f"{worst[t]:>13s}" for t in E.TASKS)); say(f"  {'  z, own list better':20s}" + "".join(f"{M.zscore(L[t, worst[t]], L[t, t], D[t]):13.1f}" for t in E.TASKS)); avg = np.mean([own[t] - oth[t] for t in E.TASKS]); say(f"  On average the lists of other games are {100 * avg:.1f} points behind the game's own (limit 1.0): {'THE LISTS CAN BE SWAPPED: one common rule is possible, but which part a game needs cannot be said' if avg <= .01 else 'THE GAMES NEED DIFFERENT PARTS'}")
    say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(OUT, ROOT)}/summary.txt")
if __name__ == "__main__": main()
