#!/usr/bin/env python3
"""Paper 4: how far does a small rule go, and is the test of H1a fair now? Written December 28, 2026, after jobs 19 to 21 and before the registration.

  room    Script 108 gave the network of all games more room (6 numbers for each option in place of 4, 3 for the task in place of 2, hidden layers of 16 in place of 8), and it caught up with the games' own
          networks in four of six games. But those own networks were small. Here every game's own network gets the same room: 3,000 steps, price 0.0003, two starts.
          Fixed before the run: if more room makes the own networks better by more than 0.002 nats per choice on average, all registered networks get it; if not, the own networks stay small, and the network of
          all games keeps its larger room, because it has six games to hold. H1a is then judged with those networks and the margin of 0.01 nats per choice, game by game
  rules   Copies of the one rule plus the two habits (momentum; routes, where there are more than two options), with one, three and six kinds of player side by side:
            1, 2 or 4 copies + habits (10, 16 and 28 numbers for one kind of player); 4 copies without habits; and the common rule of script 109 (4 copies + 7 parts, 97 to 99 numbers)
          Three kinds of player: the same rule with three sets of numbers; the earlier choices of a row tell which set fits. Six kinds: as in the standard models, so that the comparison with them is fair.
          Fixed before the run:
            - THE SMALL RULE IS ENOUGH in a game if 4 copies + habits with three kinds keep at least 98% of what the best network predicts; it COMES CLOSE from 95%
            - H6c is checked for the rule that will be registered (the common rule, with routes; script 112 had no routes): in each long game three kinds must help with z > 1.645 and close at least a third of the
              gap to the best network. If this fails in a game, H6c is changed before the registration
  look    What are the three kinds? The numbers of the smallest rule (1 copy + habits), and how many people of each kind. Described only. In the losses game many people played twice (in safety and under threat of
          shock): how often is a person the same kind in both? If kinds were only passing moods this would be near chance
Training people to fit, validation people to judge; test people are not read.

  ~/.venvs/p4/bin/python scripts/113_p4_small_rule.py          # about two to three hours on 16 cores; if it stops, run it again: finished models are kept
Writes output/p4/small_rule/. Needs scripts 80, 86, 91, 93, 94, 95, 97, 104, 108 and 109, and the weights of jobs 12 and 20.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "small_rule" if QUICK == 1 else "small_rule_quick"); CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2)))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
O = load("p4onerule", "109_p4_one_rule.py"); E, M, H, N = O.E, O.M, O.H, O.E.N; jax, jnp = E.jax, E.jnp; LONG = ("bahrami", "restless", "four-losses"); WIDE = dict(D=6, E=3, hidden=16); F = {}; st = lambda n: max(20, int(n * QUICK))
HABITS = ("momentum", "route"); COMMON = ("replaying", "others", "speeds", "bend", "momentum", "gears", "route"); RULES = {"1 copy + habits": (1, HABITS), "2 copies + habits": (2, HABITS), "4 copies + habits": (4, HABITS), "4 copies, no habits": (4, ()), "the common rule": (4, COMMON)}; KINDS = (1, 3, 6)
def ready(data): F.update(data)
def path(j): return os.path.join(OUT, "models", "_".join(str(x) for x in j).replace(" ", "-").replace(",", "").replace("+", "and") + ".pkl")
def fit_rule(tr, va, copies, names, kinds, one=None, steps=2000, seeds=2):
    """One kind: the copies, then the parts, fitted twice more. More kinds: start near the rule with one kind; three starts, some near, some far."""
    K = tr["n_options"]; fit = lambda run, start, n: M.fit(run, start, tr, va, steps, .02, n)[1]
    if kinds == 1: p = E.fresh(copies, (), tr, va, steps, seeds); again = lambda p: fit(O.run, lambda k: H.shaken(p, k), seeds); return again(again(O.with_parts(p, names, K))) if names else again(p)
    best = None
    for size in (.3, .8):
        run, start = H.kinds(O.run, lambda k: one, n=kinds, size=size); p = fit(run, start, seeds); l = M.losses(run, p, va).sum()
        if best is None or l < best[0]: best = (l, p)
    return best[1]
def runner(kinds): return O.run if kinds == 1 else H.kinds(O.run, lambda k: None, n=kinds)[0]
def which(p, d):
    """For every row: the chance of each kind after all its choices."""
    r = []
    for a in range(0, len(d["choice"]), 256): b = M.arrays(d, slice(a, a + 256)); lp = jax.vmap(lambda q: O.run(q, b, d["n_options"]))(p["each"]); l = (jnp.take_along_axis(lp, b["choice"][None, ..., None], -1)[..., 0] * b["score"]).sum(-1); r.append(np.asarray(jax.nn.softmax(jax.nn.log_softmax(p["share"])[:, None] + l, 0)).T)
    return np.concatenate(r)
def job(j):
    if os.path.exists(path(j)): return j, 0.
    t0 = time.time(); what, t = j[:2]; tr, va = F[t]
    if what == "own": p, _ = N.train([E.slim(tr)], [E.slim(va)], 3e-4, seed=j[2], steps=st(3000), warmup=st(3000) // 4, every=st(3000), **WIDE); r = dict(p=E.host(p), L=E.net_losses(p, va)[0])
    else:          # all numbers of kinds of one rule, one after the other: more kinds start from one kind
        r = {}; copies, names = RULES[j[2]]; one = None
        for k in KINDS: p = fit_rule(tr, va, copies, names, k, one, st(2000)); one = p if k == 1 else one; r[k] = dict(p=E.host(p), L=np.asarray(M.losses(runner(k), p, va), float), n=E.nums(p)); jax.clear_caches()
    jax.clear_caches(); pickle.dump(r, open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j)); return j, (time.time() - t0) / 60
def main():
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True); T = load("p4tasks", "93_p4_tasks.py"); X = load("p4fair", "108_p4_fair_training.py"); S7, OLD = X.S7, X.OLD; G = E.TASKS; data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in G}; t0 = time.time()
    jobs = [("own", t, s) for t in ("bahrami", "restless", "four-losses", "horizon", "fan", "two-armed") for s in (0, 1)] + [("rule", t, r) for r in ("the common rule", "4 copies + habits", "4 copies, no habits", "2 copies + habits", "1 copy + habits") for t in ("bahrami", "restless", "four-losses", "horizon", "fan", "two-armed")]; print(f"{len(jobs)} jobs on {CORES} cores", flush=True)
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(data,)) as P:
        for i, (j, m) in enumerate(P.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    got = {j: pickle.load(open(path(j), "rb")) for j in jobs}; D = {t: data[t][1] for t in G}; n = {t: D[t]["score"].sum() for t in G}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in G}; S = []; say = lambda s="": (S.append(s), print(s, flush=True)); price = 3e-4 if os.path.exists(S7.weights(OLD, "bahrami", "network", 3e-4, 0)) else 1e-3
    fair = lambda k, t: np.mean([pickle.load(open(X.path(k, "together" if X.KINDS[k][0] == "together" else t, s), "rb"))["L"][t].astype(float) for s in X.KINDS[k][3]], 0); own = {t: np.mean([S7.get(S7.weights(OLD, t, "network", price, s))["of"][t]["L"].astype(float) for s in E.STARTS if os.path.exists(S7.weights(OLD, t, "network", price, s))], 0) for t in G}; big = {t: np.mean([got["own", t, s]["L"].astype(float) for s in (0, 1)], 0) for t in G}; shared = {t: fair("all, wide", t) for t in G}
    six = {t: M.losses(H.MODELS[H.OF[t][-1] + ", six kinds"][0], S7.best_start(OLD, t, "standard", H.OF[t][-1] + ", six kinds"), D[t]).astype(float) for t in G}; w = lambda x: f"{x:>14s}"; row = lambda name, f: say(f"  {name:44s}" + "".join(w(f(t)) for t in G))
    say(f"Paper 4: how far does a small rule go, and is H1a fair now? {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Judged on validation people; test people were not read.")
    say("\n1. ROOM. Loss per choice, the average over the starts"); row("", str); [row(k, lambda t: f"{l[t].sum() / n[t]:.4f}") for k, l in (("own network, small", own), ("own network, more room", big), ("one network for all games, more room", shared), ("standard model, six kinds", six))]; gain = np.mean([(own[t].sum() - big[t].sum()) / n[t] for t in G]); more = gain > .002; ref = big if more else own; say(f"  More room makes the own networks {gain:+.4f} better on average (limit 0.002) -> {'ALL REGISTERED NETWORKS GET MORE ROOM' if more else 'THE OWN NETWORKS STAY SMALL, the network of all games keeps more room'}"); h = {t: S7.h1a(ref[t], shared[t], D[t]) for t in G}
    row("H1a: shared against own, nats per choice", lambda t: f"{h[t][0]:+.4f}"); row("  lower limit (must be above -0.0100)", lambda t: f"{h[t][1]:+.4f} {'yes' if h[t][1] > -.01 else 'NO'}"); row("  part of the own network's prediction kept", lambda t: f"{S7.keeps(shared[t], ref[t], D[t])[0]:.1%}"); row("H1b: own against six kinds, z", lambda t: f"{S7.beats(six[t], ref[t], D[t]):.1f}")
    net = {t: min((own[t], big[t], shared[t]), key=lambda l: l.sum()) for t in G}; R = {(t, r, k): got["rule", t, r][k] for t in G for r in RULES for k in KINDS}; part = lambda t, l: (ch[t] - l.sum()) / (ch[t] - net[t].sum())
    say("\n2. RULES. Share of what the best network predicts (numbers in the rule). More than 100%: better than every network"); row("", str)
    for r in RULES:
        for k in KINDS: row(f"{r}, {k} kind{'s' if k > 1 else ''}", lambda t: f"{part(t, R[t, r, k]['L']):.1%} ({R[t, r, k]['n']})")
    row("standard model, six kinds", lambda t: f"{part(t, six[t]):.1%}"); small = "4 copies + habits"; say(f"\n  The small rule ({small}) with three kinds of player"); row("  z, the best network is better", lambda t: f"{M.zscore(R[t, small, 3]['L'], net[t], D[t]):.1f}"); row("  z, better than the standard model, six kinds", lambda t: f"{M.zscore(six[t], R[t, small, 3]['L'], D[t]):.1f}"); row("  z, better than without the habits", lambda t: f"{M.zscore(R[t, '4 copies, no habits', 3]['L'], R[t, small, 3]['L'], D[t]):.1f}"); row("  verdict", lambda t: "ENOUGH" if part(t, R[t, small, 3]["L"]) >= .98 else "COMES CLOSE" if part(t, R[t, small, 3]["L"]) >= .95 else "not enough")
    say("\n  H6c for the common rule: three kinds of player against one"); c = {t: (R[t, "the common rule", 1]["L"], R[t, "the common rule", 3]["L"]) for t in G}; closed = {t: (c[t][0].sum() - c[t][1].sum()) / (c[t][0].sum() - net[t].sum()) for t in G}; z = {t: M.zscore(c[t][0], c[t][1], D[t]) for t in G}; row("  z", lambda t: f"{z[t]:.1f}"); row("  part of the gap to the best network closed", lambda t: f"{closed[t]:.0%}" if c[t][0].sum() > net[t].sum() else "no gap"); say(f"  In the long games: {'H6c CAN STAND' if all(z[t] > 1.645 and (closed[t] >= 1 / 3 or c[t][0].sum() <= net[t].sum()) for t in LONG) else 'H6c MUST BE CHANGED'}")
    say("\n3. A LOOK AT THE KINDS (1 copy + habits, three kinds; described only). value: what a gain, a loss, a win as such, and being chosen add to the memory; speed: of that memory when chosen and when not; stay and route: pull and speed"); sg = lambda v: 1 / (1 + np.exp(-np.asarray(v, float)))
    for t in LONG:
        p = R[t, "1 copy + habits", 3]["p"]; q = which(p, D[t]); e = p["each"]; top = q.argmax(1); say(f"  {t}: rows sorted to a kind with a chance above 90%: {(q.max(1) > .9).mean():.0%}")
        for k in np.argsort(-q.mean(0)): a = np.asarray(e["w"][k], float).reshape(-1); say(f"    {q[:, k].mean():4.0%} of rows: gain {a[1]:+.2f}, " + (f"loss {a[2]:+.2f}, won or lost {a[3]:+.2f}, chosen {a[0]:+.2f}" if D[t]["loss"].any() else f"chosen {a[0] + a[3]:+.2f}") + f"; speed {float(sg(e['chosen'][k]).reshape(-1)[0]):.2f} and {float(sg(e['other'][k]).reshape(-1)[0]):.2f}; stay {float(e['stay_pull'][k]):+.2f} at {float(sg(e['stay_pace'][k])):.2f}; route {float(e['route'][k][0]):+.2f} at {float(sg(e['route'][k][1])):.2f}")
        P_ = D[t]["person"]; two = [np.where(P_ == i)[0] for i in range(P_.max() + 1)]; two = [x for x in two if len(x) == 2]
        if len(two) > 5: s = np.bincount(top, minlength=3) / len(top); say(f"    {len(two)} people played twice: the same kind in both {np.mean([top[a] == top[b] for a, b in two]):.0%}, by chance {(s ** 2).sum():.0%}")
    say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(OUT, ROOT)}/summary.txt")
if __name__ == "__main__": main()
