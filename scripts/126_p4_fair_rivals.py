#!/usr/bin/env python3
"""Paper 4: did the standard models get a fair chance? Written December 29, 2026, before the registration. Alejandro found the gap.

H6a says that our written rule with one kind of player beats the standard model of a game, H1b that the game's own network does. Until now the two sides were not trained alike:
  the standard models   three cold starts of 3,000 steps, 32-bit numbers, and the same order of people in all three starts; 42 to 60 numbers (Horizon: 132)
  our rule              warm starts, three different orders, 64-bit numbers, and about 72,000 steps in all (script 109: 48,000; script 97: 24,000); 97 to 99 numbers
Here the standard models get what our rule got:
  steps       72,000 for each model: a cold start (3 x 2,000), nine times again from the best one so far (3 x 2,000 each), and a warm start from the present standard model, twice again
  the rest    64-bit numbers, three different orders of people, the best moment on validation people, the same speed (.02), as for our rule
  numbers     six kinds of player, as now, and as many kinds as it takes to have at least as many numbers as our rule with one kind
  models      the full standard model of the game; in the three long games also the best version of stay or leave (script 120, full+where, after Zid et al., 2026)
Fixed before the run (validation people)
  1  THE STANDARD MODEL of a game, the one that is frozen and that H1b and H6a must beat, becomes the model with the lowest loss on validation people of all these and the present one
  2  H6a STANDS if our rule beats it with z > 1.645 in all five games (the Horizon game is described, as before). If not, H6a is changed before the registration and names only the games where it holds;
     the paper then says for the others that our rule is not better than the best hand-built model. The same for H1b, in all six games
  3  THE GAP WAS TRAINING in a game if the same model with six kinds improves by more than 0.002 per choice
Described: the three kinds of our rule, and the law (script 124: one set of numbers, level and spread) in a game that it has never met, against the new standard model.
Training people to fit, validation people to judge. Test people and the IGT are not read. No frozen file is changed here.

  ~/.venvs/p4/bin/python scripts/126_p4_fair_rivals.py check      # made-up players: is more training never worse, and does our rule fail to win where the standard model is the truth?
  ~/.venvs/p4/bin/python scripts/126_p4_fair_rivals.py games      # the six games. If it stops, run it again: finished rounds are kept
Writes output/p4/fair_rivals/. Needs scripts 80, 86, 93, 94, 95, 104, 109, 113 and 120, the frozen files, and script 124's models.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, glob, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "fair_rivals" if QUICK == 1 else "fair_rivals_quick"); FROZEN = os.path.join(ROOT, "output", "p4", "frozen", "weights")
CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); st = lambda n: max(20, int(n * QUICK)); Z95 = 1.645; get = lambda f: pickle.load(open(f, "rb"))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
X = load("p4small", "113_p4_small_rule.py"); Z = load("p4leave", "120_p4_stay_or_leave.py"); E, M, H, O = X.E, X.M, X.H, X.O; jax, jnp = E.jax, E.jnp; tree = jax.tree_util.tree_map; TASKS, LONG, FIVE = E.TASKS, Z.LONG, tuple(t for t in E.TASKS if t != "horizon"); F = {}
STEPS, AGAIN = 2000, 9; COMMON = Z.PARTS
def digits(double): jax.config.update("jax_enable_x64", double)

# ------------------------------------------------------------------ the models
LEAVE = "stay or leave, full+where"; ONE = {**H.BASE, LEAVE: Z.MODELS["full+where"]}
def names(t): return [H.OF[t][-1]] + ([LEAVE] if t in LONG else [])
@functools.lru_cache(None)
def model(name, n): return H.kinds(*ONE[name], n=n)
def size(name): return E.nums(ONE[name][1](jax.random.PRNGKey(0)))          # numbers of one kind of player
def many(name, want): s = size(name); return max(6, int(np.ceil(want / (s + 1))))          # so many kinds have at least that many numbers (each kind also has a share)
def spread_out(p, n):
    """More kinds from fewer: every kind is there several times, with its share divided. Predicts exactly the same until it is shaken."""
    m = len(p["share"]); i = np.arange(n) % m; c = np.bincount(i, minlength=m)[i]; share = np.asarray(jax.nn.log_softmax(jnp.asarray(p["share"]))); return dict(share=jnp.asarray(share[i] - np.log(c)), each=tree(lambda x: jnp.asarray(np.asarray(x)[i]), p["each"]))
wide = lambda p: tree(lambda x: jnp.asarray(np.asarray(x, float)), p)
def fair_fit(name, n, tr, va, old=None, steps=STEPS, again=AGAIN, keep=None):
    """The best of a cold start that is fitted again and again, and of a warm start from the present standard model. keep: a file for the finished rounds."""
    run, start = model(name, n); loss = lambda p: float(np.asarray(M.losses(run, p, va), float).sum()); fit = lambda s: M.fit(run, s, tr, va, steps, .02, 3)[1]; more = lambda p: fit(lambda k: H.shaken(p, k)); done = get(keep) if keep and os.path.exists(keep) else []
    def rounds():
        yield "cold", lambda _: fit(lambda k: H.shaken(start(k), k))
        for i in range(again): yield "again", lambda best: more(best)
        if old is not None: yield "warm", lambda _: more(wide(old)); yield "warm again", lambda _: more(wide(done[-1]["p"]))
    for i, (what, do) in enumerate(rounds()):
        if i < len(done): continue
        cold = [r for r in done if not r["what"].startswith("warm")]; p = do(wide(min(cold, key=lambda r: r["loss"])["p"]) if cold else None); done.append(dict(what=what, p=E.host(p), loss=loss(p)))
        if keep: pickle.dump(done, open(keep + ".tmp", "wb")); os.replace(keep + ".tmp", keep)
    return min(done, key=lambda r: r["loss"])["p"], done

# ------------------------------------------------------------------ the six games
def ready(data): F.update(data)
def path(t, name, n): return os.path.join(OUT, "models", f"{t}_{name}_{n}".replace(" ", "-").replace(",", "").replace("'", "").replace("+", "and") + ".pkl")
def job(a):
    t, name, n = a; t0 = time.time(); tr, va = F[t]; old = None
    if name == H.OF[t][-1]: digits(False); s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); old = s["p"] if s["name"] == name + ", six kinds" else None
    digits(True)
    if old is None and name == LEAVE: q = [get(f) for f in glob.glob(os.path.join(ROOT, "output", "p4", "stay_or_leave", "models", f"leave_{t}_fullandwhere-six-kinds_*.pkl"))]; old = min(q, key=lambda r: r["L"].sum())["p"] if q else None
    if old is not None and n != len(old["share"]): old = spread_out(old, n)
    p, done = fair_fit(name, n, tr, va, old, st(STEPS), AGAIN, path(t, name, n)); jax.clear_caches(); return a, (time.time() - t0) / 60
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in TASKS}; D = {t: data[t][1] for t in TASKS}; n = {t: D[t]["score"].sum() for t in TASKS}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in TASKS}; os.makedirs(os.path.join(OUT, "models"), exist_ok=True); t0 = time.time(); rule, std, net = {}, {}, {}
    for t in TASKS:
        digits(True); r = get(os.path.join(FROZEN, f"{t}_rules.pkl"))["p"]; rule[t] = dict(numbers=E.nums(r["one"]), **{k: np.asarray(M.losses(X.runner(q), r[k], D[t]), float) for k, q in (("one", 1), ("three", 3))}); digits(False); s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); std[t] = dict(name=s["name"], p=s["p"], L=M.losses(H.MODELS[s["name"]][0], s["p"], D[t]).astype(float)); net[t] = np.mean([E.net_losses(get(f)["p"], D[t])[0] for f in sorted(glob.glob(os.path.join(FROZEN, f"{t}_network_*.pkl")))], 0).astype(float); jax.clear_caches()
    jobs = [(t, k, q) for t in ("bahrami", "restless", "four-losses", "fan", "horizon", "two-armed") for k in names(t) for q in sorted({6, many(k, rule[t]["numbers"])}, reverse=True)]; print(f"{len(jobs)} models, {st(STEPS) * 3 * (AGAIN + 3):,} steps each, on {min(CORES, len(jobs))} cores", flush=True)
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(data,)) as P:
        for i, (j, m) in enumerate(P.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {j[0]}, {j[1]}, {j[2]} kinds: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    digits(True); R = {}
    for t, k, q in jobs: best = min(get(path(t, k, q)), key=lambda r: r["loss"]); R[t, k, q] = dict(p=best["p"], what=best["what"], numbers=E.nums(best["p"]), L=np.asarray(M.losses(model(k, q)[0], wide(best["p"]), D[t]), float)); jax.clear_caches()
    per = lambda l, t: l.sum() / n[t]; row = lambda name, f: say(f"  {name:52s}" + "".join(f"{f(t):>16s}" for t in TASKS)); z = lambda worse, better, t: M.zscore(worse, better, D[t]); has = lambda f, *a: lambda t: f(t, *a) if t in LONG else "-"
    say(f"Paper 4: did the standard models get a fair chance? {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read."); say(f"Every model here: {st(STEPS) * 3 * (AGAIN + 3):,} steps, 64-bit numbers, three orders of people, cold and warm starts.")
    big = lambda t, k: max(q for a, b, q in jobs if (a, b) == (t, k)); s0 = {t: H.OF[t][-1] for t in TASKS}; say("\nLoss per choice (lower is better)"); row("", str); row("people", lambda t: str(D[t]["person"].max() + 1)); row("the present standard model, six kinds", lambda t: f"{per(std[t]['L'], t):.4f}"); row("  the same model, trained as our rule was", lambda t: f"{per(R[t, s0[t], 6]['L'], t):.4f}"); row("  with as many numbers as our rule", lambda t: f"{per(R[t, s0[t], big(t, s0[t])]['L'], t):.4f}"); row("    kinds of player, numbers", lambda t: f"{big(t, s0[t])}, {R[t, s0[t], big(t, s0[t])]['numbers']}")
    row("stay or leave, six kinds", has(lambda t: f"{per(R[t, LEAVE, 6]['L'], t):.4f}")); row("  with as many numbers as our rule", has(lambda t: f"{per(R[t, LEAVE, big(t, LEAVE)]['L'], t):.4f}")); row("our rule, one kind", lambda t: f"{per(rule[t]['one'], t):.4f}"); row("  numbers", lambda t: str(rule[t]["numbers"])); row("our rule, three kinds", lambda t: f"{per(rule[t]['three'], t):.4f}"); row("the game's own network", lambda t: f"{per(net[t], t):.4f}"); row("chance", lambda t: f"{ch[t] / n[t]:.4f}")
    new = {}
    for t in TASKS:
        a, b = min(((k, q) for u, k, q in jobs if u == t), key=lambda x: R[t, x[0], x[1]]["L"].sum()); r = R[t, a, b]; new[t] = dict(name=f"{a}, {b} kinds", base=a, kinds=b, p=r["p"], L=r["L"]) if r["L"].sum() < std[t]["L"].sum() else dict(name=std[t]["name"], base=s0[t], kinds=6, p=std[t]["p"], L=std[t]["L"]); pickle.dump({k: new[t][k] for k in ("name", "base", "kinds", "p", "L")}, open(os.path.join(OUT, f"best_{t}.pkl"), "wb"))
    say("\n1. THE STANDARD MODEL from now on"); row("", str); short = lambda s: s.replace("Kalman filter +", "Kalman +").replace("Gershman's hybrid", "Gershman").replace("Wilson's model", "Wilson").replace("wins and losses apart", "win/loss").replace(LEAVE, "stay/leave").replace(", ", " x").replace(" kinds", "").replace(" xsix", " x6"); row("model x kinds of player", lambda t: short(new[t]["name"])); row("better than the present one, z", lambda t: f"{z(std[t]['L'], new[t]['L'], t):+.1f}" if new[t]["L"].sum() < std[t]["L"].sum() else "the same"); row("share of what the network predicts, before", lambda t: f"{(ch[t] - std[t]['L'].sum()) / (ch[t] - net[t].sum()):.1%}"); row("  and now", lambda t: f"{(ch[t] - new[t]['L'].sum()) / (ch[t] - net[t].sum()):.1%}")
    a, b = {t: z(new[t]["L"], rule[t]["one"], t) for t in TASKS}, {t: z(new[t]["L"], net[t], t) for t in TASKS}; say("\n2. THE HYPOTHESES against it"); row("", str); row("H6a, our rule with one kind is better, z", lambda t: f"{a[t]:+.1f}" + ("" if t in FIVE else " (descr.)")); row("  against the present one", lambda t: f"{z(std[t]['L'], rule[t]['one'], t):+.1f}"); row("H1b, the game's own network is better, z", lambda t: f"{b[t]:+.1f}"); row("  against the present one", lambda t: f"{z(std[t]['L'], net[t], t):+.1f}"); row("our rule with three kinds is better, z (described)", lambda t: f"{z(new[t]['L'], rule[t]['three'], t):+.1f}")
    for name, v, S in (("H6a", a, FIVE), ("H1b", b, TASKS)): bad = [t for t in S if not v[t] > Z95]; say(f"  {name} " + ("STANDS" if not bad else "MUST BE CHANGED before the registration: it does not hold in " + ", ".join(bad)))
    gain = {t: per(std[t]["L"], t) - per(R[t, s0[t], 6]["L"], t) for t in TASKS}; say("\n3. WAS IT TRAINING? What the present model gains from the fair training alone, per choice"); row("", str); row("gain", lambda t: f"{gain[t]:+.4f}"); say("  THE GAP WAS TRAINING in: " + (", ".join(t for t in TASKS if gain[t] > .002) or "no game"))
    law = {t: [get(f) for f in glob.glob(os.path.join(ROOT, "output", "p4", "spread" if QUICK == 1 else "spread_quick", "models", f"rule_both_{t}_*.pkl"))] for t in TASKS}
    if all(law.values()): say("\nDescribed: the law in a game that it has never met, nothing fitted there, against the standard model that is fitted to that game"); row("", str); l = {t: min(law[t], key=lambda r: r["fit"])["L"][t] for t in TASKS}; row("z (above 0: the law is better)", lambda t: f"{z(new[t]['L'], l[t], t):+.1f}"); row("  against the present one", lambda t: f"{z(std[t]['L'], l[t], t):+.1f}")
    say("\nWhich round won: " + "; ".join(f"{t}, {short(k)} x{q}: {R[t, k, q]['what']}" for t, k, q in jobs))

# ------------------------------------------------------------------ made-up players who follow the standard model
def check_job(a):
    t, who = a; digits(False); mk = lambda n, k: H.made_up(t, n, np.random.default_rng([126, k, len(t)]), True); long_ = t in LONG; tr, va, (te, P) = mk(240 if long_ else 60, 0)[0], mk(80 if long_ else 30, 1)[0], mk(200 if long_ else 60, 2); name = H.OF[t][-1]; true = -np.log(np.take_along_axis(P, te["choice"][..., None], -1)[..., 0]) * te["score"]; c = np.log(te["n_options"]) * te["score"].sum()
    if who == "old way": g, s = H.MODELS[name + ", six kinds"]; q = [M.fit(g, lambda k: H.shaken(s(jax.random.fold_in(k, i)), jax.random.fold_in(k, 7 + i)), tr, va, st(3000), .02, 1)[1] for i in range(3)]; p = min(q, key=lambda p: M.losses(g, p, va).sum()); L = M.losses(g, p, te)
    elif who == "fair way": digits(True); p, _ = fair_fit(name, 6, tr, va, None, st(STEPS), 4); L = M.losses(model(name, 6)[0], p, te)
    else: digits(True); p = X.fit_rule(tr, va, 4, COMMON, 1, None, st(STEPS), 2); L = M.losses(O.run, p, te)
    L = np.asarray(L, float); jax.clear_caches(); return a, (c - L.sum()) / (c - true.sum()), L, te["person"]
def check(say):
    good = True; digits(True)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    d = H.made_up("four-losses", 6, np.random.default_rng(1), True)[0]; b = M.arrays(d, slice(0, 6)); worst = 0.
    for name in ("wins and losses apart", LEAVE):
        p = H.shaken(model(name, 6)[1](jax.random.PRNGKey(3)), jax.random.PRNGKey(4)); p = {**p, "share": jnp.asarray(np.random.default_rng(2).normal(size=6))}; worst = max(worst, float(np.abs(np.asarray(model(name, 6)[0](p, b, 4)) - np.asarray(model(name, 14)[0](spread_out(p, 14), b, 4))).max()))
    line(worst < 1e-9, f"six kinds of player written as fourteen predict the same (difference {worst:.0e})"); line(all(many(k, 99) * (size(k) + 1) >= 99 for k in ONE if k != "last outcome only"), "as many kinds as our rule has numbers: " + ", ".join(f"{k} {many(k, 99)}" for k in ONE if k != "last outcome only"))
    todo = [(t, w) for t in ("four-losses", "bahrami", "two-armed") for w in ("our rule", "fair way", "old way")]
    with mp.get_context("spawn").Pool(min(CORES, len(todo))) as P: got = {a: (s, L, who) for a, s, L, who in P.imap_unordered(check_job, todo, 1)}
    for t in ("four-losses", "bahrami", "two-armed"):
        s = {w: got[t, w][0] for w in ("old way", "fair way", "our rule")}; v = M.zscore(got[t, "fair way"][1], got[t, "our rule"][1], dict(person=got[t, "our rule"][2])); line(s["fair way"] >= s["old way"] - .005, f"{t}, players who follow the standard model: trained the old way it finds {s['old way']:.1%} of what can be predicted, the fair way {s['fair way']:.1%}"); line(v < Z95, f"    and our rule, which is wrong for them, does not win: it finds {s['our rule']:.1%}, z = {v:+.1f}")
    say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
