#!/usr/bin/env python3
"""Paper 4, exploration: one equation with one set of numbers for every game? And is adding the parts enough? Written December 28, 2026, before the registration.

Until now a model had the same parts in every game, but its own numbers in each. Alejandro's aim is a system that is general: a part that a game does not need should go to its off value by itself, and one
set of numbers should serve all games. NOVA here is script 122's, as it came out of that rehearsal: a moving reference, momentum and routes. Six games: Bahrami, restless, two-armed, horizon, Fan, four losses.
In every game a point counts in units of that game's usual outcome (its root mean square over the training people), as in all scripts since 93. That is the only thing that a game may say about itself.
  own numbers     fitted to each game alone, as until now
  one set         fitted to all six games together; every game has the same say (its loss is divided by what our network predicts there above chance)
  + clearness     one set, and one number for each game that makes all choices there clearer or noisier
  never met       fitted to five games; judged in the sixth, which it has never seen. Nothing is fitted there
Each with six kinds of player, and NOVA also with one kind: then one set is really one set, the same few numbers for everyone in every game. The same is asked of our written rule (three kinds) and, for one
set, of the best written rule of Eckstein et al. (2026). Beside them, from the frozen files: our network and our standard models, which have their own numbers in every game.
Second question, in the three long games: NOVA adds its five parts (value, win frequency, perseverance, momentum, routes). Is something lost by adding?
  products        the sum, plus every pair of parts multiplied (ten numbers more for each kind of player)
  any mix         the sum, plus a small network that may combine the five parts of an option in any way
  Both start from the fitted NOVA; the NOVA that they are compared with is fitted again from there in the same way.
Fixed before the run (validation people)
  1  ONE SET IS ENOUGH in a game if it keeps at least 90% of what our network predicts there above chance (the bar of H1a). A model is GENERAL if that holds in all six games
  2  A model TRAVELS to a game if the numbers of the other five games keep at least 90% there. Beside it, described: does it beat the standard model that was fitted to that game?
  3  Combining MATTERS in a game if products or any mix beat the sum with z > 1.645 and keep at least one point more. ADDING IS ENOUGH if it matters in none of the three games
Training people to fit, validation people to judge. Test people, the IGT and the data of Eckstein et al. are not read. No frozen file is changed.

  ~/.venvs/p4/bin/python scripts/123_p4_one_nova.py check      # made-up players: is one set found where there is one, and refused where there is none? Is a product found?
  ~/.venvs/p4/bin/python scripts/123_p4_one_nova.py games      # the six games. If it stops, run it again: finished models are kept
Writes output/p4/one_nova/. Needs scripts 86, 93, 94, 95, 104, 109, 113, 121 and 122 and the frozen files of job 23.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, glob, importlib.util, itertools, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "one_nova" if QUICK == 1 else "one_nova_quick"); FROZEN = os.path.join(ROOT, "output", "p4", "frozen", "weights")
CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); st = lambda n: max(20, int(n * QUICK)); Z95 = 1.645; get = lambda f: pickle.load(open(f, "rb"))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
V = load("p4novagames", "122_p4_nova_games.py"); W, E, H, M, O = V.W, V.E, V.H, V.M, V.O; jax, jnp, digits, J = E.jax, E.jnp, V.digits, V.J; tree = jax.tree_util.tree_map; TASKS = E.TASKS; LONG = ("bahrami", "restless", "four-losses"); F = {}; GAP = {}

# ------------------------------------------------------------------ the models, for any number of options
def two(p, K): return p if K > 2 or "route" not in p else {k: v for k, v in p.items() if k != "route"}          # with two options there is only one way to go
def nova_any(p, d, K): return V.nova_run(two(p, K), d, K)
START = V.nova_start("moving", ["momentum", "routes"]); SIX = H.kinds(nova_any, START); RIVAL = H.kinds(V.best_run, V.best_start)
def rule_any(p, d, K): return W.X.runner(3)({**p, "each": two(p["each"], K)}, d, K)
def clear_run(p, d, K): return jax.nn.log_softmax(jnp.exp(p["clear"][d["game"]])[:, None, None] * SIX[0](p["rest"], d, K))
def clear_start(k): return dict(rest=SIX[1](k), clear=jnp.zeros(len(TASKS)))
MODELS = {"nova, six": SIX, "nova, six, clearness": (clear_run, clear_start), "nova": (nova_any, START), "rival, six": RIVAL, "rule, three": (rule_any, None)}
OFF = {"bf": 0., "bp": 0., "stay_pull": 0.}; PAIRS = list(itertools.combinations(range(5), 2))
def parts(p, d, K):
    """The five parts of every option's score, each centered over the options. What NOVA learns does not depend on the weights of the parts, so each part is the difference that its weight makes."""
    none = {**p, **{k: J(0.) for k in OFF}, "route": p["route"].at[0].set(0.)}; c = lambda q: (lambda x: x - x.mean(-1, keepdims=True))(V.nova_run(q, d, K)); v = c(none); return jnp.stack([v] + [c({**none, k: p[k]}) - v for k in ("bf", "bp", "stay_pull", "route")], -1)
def mixed(p, d, K):
    x = parts({k: v for k, v in p.items() if k not in ("pairs", "W", "b", "o")}, d, K); s = x.sum(-1); t = 2 * jnp.tanh(x / 2)
    if "pairs" in p: s = s + sum(p["pairs"][i] * t[..., a] * t[..., b] for i, (a, b) in enumerate(PAIRS))
    if "W" in p: s = s + jnp.tanh(t @ p["W"] + p["b"]) @ p["o"]
    return jax.nn.log_softmax(s)
def extra(kind, key, n):
    if kind == "sum": return {}
    if kind == "products": return dict(pairs=jnp.zeros((n, len(PAIRS))))
    return dict(W=.3 * jax.random.normal(key, (n, 5, 8)), b=jnp.zeros((n, 8)), o=jnp.zeros((n, 8)))
MIX = H.kinds(mixed, START)[0]

# ------------------------------------------------------------------ one fit to several games
@functools.partial(jax.jit, static_argnums=(0, 3))
def slope(run, p, d, K): return jax.value_and_grad(lambda q: M.nll(run, q, d, K).sum() / d["score"].sum())(p)
def score(run, p, games, part=1): return float(np.mean([M.mean_loss(run, p, F[t][part]) / GAP[t] for t in games]))
def together(run, start, games, steps, seed, lr=.02, every=200):
    """As script 86's fit (Adam, gradients cut at 1, the same fall of the step size), with a batch of every game in every step. Keeps the best moment on the validation people of these games."""
    p = start; m = v = tree(jnp.zeros_like, p); rng = np.random.default_rng([123, seed]); best = (np.inf, None)
    for i in range(1, steps + 1):
        g = None
        for t in games: tr = F[t][0]; n = len(tr["choice"]); _, q = slope(run, p, M.arrays(tr, np.sort(rng.choice(n, min(tr["batch"], n), replace=False))), tr["n_options"]); q = tree(lambda x: x / GAP[t] / len(games), q); g = q if g is None else tree(jnp.add, g, q)
        size = float(jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(g)))); g = tree(lambda x: x * min(1., 1. / (size + 1e-9)), g); m = tree(lambda a, b: .9 * a + .1 * b, m, g); v = tree(lambda a, b: .999 * a + .001 * b * b, v, g); r = lr * min(1., 3 * (1 - (i - 1) / steps)); p = tree(lambda x, a, b: x - r * (a / (1 - .9 ** i)) / (jnp.sqrt(b / (1 - .999 ** i)) + 1e-8), p, m, v)
        if i % every == 0 or i == steps:
            l = score(run, p, games)
            if l < best[0]: best = (l, p)
    return best[1]

# ------------------------------------------------------------------ the jobs: (what, model, game or None, start)
def ready(data, gap): F.update(data); GAP.update(gap)
def path(j): return os.path.join(OUT, "models", "_".join(map(str, j)).replace(", ", "-").replace(" ", "-") + ".pkl")
def job(j):
    if os.path.exists(path(j)): return j, 0.
    t0 = time.time(); what, name, game, s = j; digits(name.startswith("rule")); key = jax.random.PRNGKey(s)
    if what == "own": run, a = MODELS[name]; p = M.fit(run, lambda k: H.shaken(a(jax.random.fold_in(k, s)), jax.random.fold_in(k, 7 + s)), *F[game], st(3000), .02, 1)[1]; judge = [game]
    elif what == "mix": best = min((get(path(("own", "nova, six", game, q))) for q in range(3)), key=lambda r: r["L"][game].sum())["p"]; run = MIX; n = 6; a = {"share": J(best["share"]), "each": {**{k: J(x) for k, x in best["each"].items()}, **extra(name, key, n)}}; p = M.fit(run, lambda k: H.shaken(a, jax.random.fold_in(k, s), .05), *F[game], st(2000), .01, 1)[1]; judge = [game]
    else:          # one set for all games, or for all but one
        games = [t for t in TASKS if t != game]; run, a = MODELS[name]
        if name.startswith("rule"): src = [t for t in LONG if t != game]; p0 = H.shaken(tree(jnp.asarray, get(os.path.join(FROZEN, f"{src[s % len(src)]}_rules.pkl"))["p"]["three"]), key)          # it starts from the numbers of one of its own games
        else: p0 = H.shaken(a(jax.random.fold_in(key, 1)), jax.random.fold_in(key, 2))
        p = together(run, p0, games, st(4000 if not name.startswith("rule") else 3000), s); judge = [game] if game else TASKS
    out = dict(p=E.host(p), L={t: np.asarray(M.losses(run, p, F[t][1]), float) for t in judge}, fit=None if what in ("own", "mix") else score(run, p, [t for t in TASKS if t != game]), minutes=(time.time() - t0) / 60); jax.clear_caches(); pickle.dump(out, open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j)); return j, out["minutes"]
STARTS = {"nova, six": 3, "nova, six, clearness": 3, "nova": 3, "rival, six": 3, "rule, three": 3}
def best_of(what, name, game):
    q = [get(path((what, name, game, s))) for s in range(9) if os.path.exists(path((what, name, game, s)))]; return min(q, key=lambda r: r["L"][game].sum() if what in ("own", "mix") else r["fit"])          # one set: the start is chosen on the games that it was fitted to
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: tuple(T.load(t, g) for g in ("train", "validation")) for t in TASKS}; data = {t: tuple({**d, "game": np.full(len(d["choice"]), i, np.int32)} for d in v) for i, (t, v) in enumerate(data.items())}; D = {t: data[t][1] for t in TASKS}; n = {t: D[t]["score"].sum() for t in TASKS}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in TASKS}; os.makedirs(os.path.join(OUT, "models"), exist_ok=True); t0 = time.time(); old = {}
    for t in TASKS: digits(False); s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); a = M.losses(H.MODELS[s["name"]][0], s["p"], D[t]).astype(float); net = np.mean([E.net_losses(get(f)["p"], D[t])[0] for f in sorted(glob.glob(os.path.join(FROZEN, f"{t}_network_*.pkl")))], 0).astype(float); digits(True); r = get(os.path.join(FROZEN, f"{t}_rules.pkl"))["p"]["three"]; old[t] = dict(std=a, net=net, rule=np.asarray(M.losses(W.X.runner(3), r, D[t]), float)); jax.clear_caches()
    gap = {t: float((ch[t] - old[t]["net"].sum()) / n[t]) for t in TASKS}; first = [("set", "rule, three", None, s) for s in range(3)] + [("set", "rule, three", t, s) for t in TASKS for s in range(2)] + [("set", k, None, s) for k in ("nova, six", "nova, six, clearness", "rival, six", "nova") for s in range(3)] + [("set", k, t, s) for k in ("nova, six", "nova") for t in TASKS for s in range(2)] + [("own", k, t, s) for k in ("nova, six", "rival, six", "nova") for t in TASKS for s in range(3)]; second = [("mix", k, t, s) for t in LONG for k in ("any mix", "products", "sum") for s in range(3)]
    with mp.get_context("spawn").Pool(min(CORES, len(first)), initializer=ready, initargs=(data, gap)) as P:
        for i, (j, m) in enumerate(P.imap_unordered(job, first, 1), 1): print(f"  {i}/{len(first) + len(second)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
        for i, (j, m) in enumerate(P.imap_unordered(job, second, 1), len(first) + 1): print(f"  {i}/{len(first) + len(second)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    keeps = lambda t, l: (ch[t] - l.sum()) / (ch[t] - old[t]["net"].sum()); own = {(k, t): best_of("own", k, t)["L"][t] for k in ("nova, six", "rival, six", "nova") for t in TASKS}; one = {k: best_of("set", k, None) for k in MODELS}; away = {(k, t): best_of("set", k, t)["L"][t] for k in ("nova, six", "nova", "rule, three") for t in TASKS}; row = lambda name, f, S=TASKS: say(f"  {name:52s}" + "".join(f"{f(t) if t in S else '-':>14s}" for t in TASKS)); pc = lambda f: lambda t: f"{keeps(t, f(t)):.1%}"; size = lambda p: E.nums(p)
    say(f"Paper 4: one equation, one set of numbers? {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read."); say("\nShare of what our network predicts above chance (the network has its own numbers in every game)"); row("", str); row("our standard models, own numbers", pc(lambda t: old[t]["std"]))
    say("the best written rule of Eckstein et al., six kinds"); row("own numbers", pc(lambda t: own["rival, six", t])); row("one set for all games", pc(lambda t: one["rival, six"]["L"][t]))
    say("NOVA, six kinds of player"); row("own numbers", pc(lambda t: own["nova, six", t])); row("one set for all games", pc(lambda t: one["nova, six"]["L"][t])); row("one set + clearness", pc(lambda t: one["nova, six, clearness"]["L"][t])); row("a game that it has never met", pc(lambda t: away["nova, six", t]))
    say(f"NOVA, one kind: the same {size(one['nova']['p'])} numbers for everyone"); row("own numbers", pc(lambda t: own["nova", t])); row("one set for all games", pc(lambda t: one["nova"]["L"][t])); row("a game that it has never met", pc(lambda t: away["nova", t]))
    say("our written rule, three kinds"); row("own numbers", pc(lambda t: old[t]["rule"])); row("one set for all games", pc(lambda t: one["rule, three"]["L"][t])); row("a game that it has never met", pc(lambda t: away["rule, three", t])); z = lambda a, b, t: f"{M.zscore(a, b, D[t]):+.1f}"
    say("\nz (above 0: the second one is better)"); row("", str)
    for k, name, o in (("nova, six", "NOVA", lambda t: own["nova, six", t]), ("rule, three", "the written rule", lambda t: old[t]["rule"])): row(f"{name}: one set against own numbers", lambda t: z(one[k]["L"][t], o(t), t)); row(f"{name}: standard model against one set", lambda t: z(old[t]["std"], one[k]["L"][t], t)); row(f"{name}: standard model against never met", lambda t: z(old[t]["std"], away[k, t], t))
    row("one set: rival against NOVA", lambda t: z(one["rival, six"]["L"][t], one["nova, six"]["L"][t], t)); row("never met: NOVA against the rival with own numbers", lambda t: z(away["nova, six", t], own["rival, six", t], t)); say("\n1 AND 2. THE VERDICTS")
    for k, name in (("nova, six", "NOVA, six kinds"), ("nova", "NOVA, one kind"), ("rule, three", "THE WRITTEN RULE")): e = [t for t in TASKS if keeps(t, one[k]["L"][t]) >= .9]; a = [t for t in TASKS if keeps(t, away[k, t]) >= .9]; say(f"  {name}: one set is enough in {len(e)} of 6 games ({', '.join(e) or 'none'}) -> {'GENERAL' if len(e) == 6 else 'NOT GENERAL'}; it travels to {len(a)} of 6 games ({', '.join(a) or 'none'})")
    say("\n3. IS ADDING ENOUGH? NOVA, six kinds, own numbers, the three long games"); row("", str); mx = {(k, t): best_of("mix", k, t)["L"][t] for k in ("sum", "products", "any mix") for t in LONG}; [row(k, pc(lambda t: mx[k, t]), LONG) for k in ("sum", "products", "any mix")]; [row(f"{k} against the sum, z", lambda t: z(mx["sum", t], mx[k, t], t), LONG) for k in ("products", "any mix")]
    matter = [t for t in LONG if any(M.zscore(mx["sum", t], mx[k, t], D[t]) > Z95 and keeps(t, mx[k, t]) - keeps(t, mx["sum", t]) >= .01 for k in ("products", "any mix"))]; say("  " + (f"COMBINING MATTERS in {', '.join(matter)}" if matter else "ADDING IS ENOUGH"))
    s_ = lambda v: 1 / (1 + np.exp(-float(v))); p = one["nova"]["p"]; say(f"\nThe one set, one kind of player: the {size(p)} numbers of NOVA for all six games"); [say(f"  {name:52s}{x}") for name, x in (("learning rate above the reference", f"{s_(p['win']):.2f}"), ("learning rate below the reference", f"{s_(p['lose']):.2f}"), ("outcome curvature", f"{2 * s_(p['alpha']):.2f}"), ("worth of a usual outcome", f"{np.exp(float(p['worth'])):.2f}"), ("start value of an option", f"{float(p['q0']):+.2f}"), ("share kept of a value not chosen", f"{s_(p['rho']):.2f}"), ("weight of the win frequency", f"{float(p['bf']):+.2f}"), ("perseverance: weight, share kept", f"{float(p['bp']):+.2f}, {s_(p['trace']):.2f}"), ("reference: start (in usual outcomes), speed", f"{float(p['level']):.2f}, {s_(p['level_pace']):.2f}"), ("momentum: pull, speed", f"{float(p['stay_pull']):+.2f}, {s_(p['stay_pace']):.2f}"), ("routes: pull, speed", f"{float(p['route'][0]):+.2f}, {s_(p['route'][1]):.2f}"))]

# ------------------------------------------------------------------ made-up players
def world(name, n, rng):
    """Three made-up games: four options that drift; the same with losses; two steady options and ten choices (each person plays ten times)."""
    if name == "two options": mu = rng.uniform(.3, 1.6, (n * 5, 1, 2)); return np.clip(mu + rng.normal(0, .15, (n * 5, 10, 2)), 0, None).astype(np.float32)
    x = V.drift(n, rng, 100); return x - 1 if name == "losses" else x
WORLDS = ("drift", "losses", "two options"); BASIS = dict(level=.8, level_pace=-1., stay_pull=2., route=[2., -1.], bf=.6, bp=-.6, worth=1.2, win=.3, lose=-.8, rho=2., q0=.6)
def players(name, p, run, seed): return tuple(V.pack(W.play(run, p, x, seed + i), x) for i, x in enumerate(world(name, n, np.random.default_rng([seed, i, WORLDS.index(name)])) for i, n in enumerate((250, 80, 250))))
def check_job(a):
    what, steps = a; digits(False); base = {**START(None), **{k: J(v) for k, v in BASIS.items()}}; none = lambda t, l: np.log(F[t][2]["n_options"]) * l.size; found = lambda t, l, true: (none(t, l) - l.sum()) / (none(t, l) - true.sum()); L = lambda run, p, t: np.asarray(M.losses(run, p, F[t][2]), float)
    if what in ("same", "different"):
        ps = {t: base for t in WORLDS}
        if what == "different": ps["losses"] = {**base, "stay_pull": J(-1.), "route": J([-1., -1.]), "bp": J(1.5)}; ps["two options"] = {**base, "stay_pull": J(-1.5), "worth": J(0.)}
        F.update({t: players(t, ps[t], nova_any, 7) for t in WORLDS}); GAP.update({t: 1. for t in WORLDS}); true = {t: L(nova_any, ps[t], t) for t in WORLDS}; fit = lambda games: min((together(nova_any, H.shaken(START(None), jax.random.PRNGKey(s)), games, steps, s) for s in (0, 1)), key=lambda p: score(nova_any, p, games)); p = fit(WORLDS); one = {t: L(nova_any, p, t) for t in WORLDS}; r = {"one set": {t: found(t, one[t], true[t]) for t in WORLDS}}
        if what == "same": r["never met"] = {t: found(t, L(nova_any, fit([u for u in WORLDS if u != t]), t), true[t]) for t in WORLDS}
        else: r["z"] = {t: M.zscore(one[t], true[t], F[t][2]) for t in WORLDS}
        return what, r
    q = {**base, "pairs": J(np.eye(len(PAIRS))[PAIRS.index((0, 3))] * (-1.5 if what == "a product" else 0.))}; F["drift"] = players("drift", q, mixed, 9); tr, va, te = F["drift"]; true = L(mixed, q, "drift"); r = {}
    for k in ("sum", "products", "any mix"): e = {a: x[0] for a, x in extra(k, jax.random.PRNGKey(3), 1).items()}; p = M.fit(mixed, lambda s: H.shaken({**base, **e}, s, .05), tr, va, steps, .01, 2)[1]; r[k] = L(mixed, p, "drift")
    return what, {k: (found("drift", v, true), M.zscore(r["sum"], v, te)) for k, v in r.items()}
def check(say):
    good = True; rng = np.random.default_rng(123)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    digits(True); p = {**START(None), **{k: J(v) for k, v in BASIS.items()}}; d = dict(W.empty(6, 50), choice=jnp.asarray(rng.integers(0, 4, (6, 50)), jnp.int32), gain=jnp.asarray(rng.uniform(0, 1.8, (6, 50)))); a, b = np.asarray(nova_any(p, d, 4)), np.asarray(mixed(p, d, 4)); line(np.abs(a - b).max() < 1e-9, f"NOVA taken apart and added up again is NOVA (difference {np.abs(a - b).max():.0e})"); x = np.asarray(parts(p, d, 4)); line(all(np.abs(x[..., i]).max() > .05 for i in range(5)), "each of the five parts does something: largest pull " + ", ".join(f"{np.abs(x[..., i]).max():.1f}" for i in range(5)))
    with mp.get_context("spawn").Pool(min(CORES, 4)) as P: r = dict(P.imap_unordered(check_job, [(w, st(2000)) for w in ("same", "different", "a product", "a sum")], 1))
    f = lambda q: ", ".join(f"{t} {v:.1%}" for t, v in q.items()); line(min(r["same"]["one set"].values()) >= .97, f"players with the same numbers in three games: one set finds {f(r['same']['one set'])} (at least 97%)"); line(min(r["same"]["never met"].values()) >= .9, f"and in a game that it has never met: {f(r['same']['never met'])} (at least 90%)"); line(max(r["different"]["z"].values()) > Z95 and min(r["different"]["one set"].values()) < .97, f"players whose numbers differ between the games: one set is not enough, it finds {f(r['different']['one set'])}")
    g = r["a product"]; line(g["products"][1] > Z95 and g["any mix"][1] > Z95, f"players who multiply two parts: products win (z {g['products'][1]:.1f}), any mix wins (z {g['any mix'][1]:.1f}); the sum finds {g['sum'][0]:.1%}, products {g['products'][0]:.1%}"); g = r["a sum"]; line(all(g[k][1] < Z95 or g[k][0] - g["sum"][0] < .01 for k in ("products", "any mix")), f"players who add: nothing to gain (products z {g['products'][1]:.1f}, any mix z {g['any mix'][1]:.1f})")
    say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
