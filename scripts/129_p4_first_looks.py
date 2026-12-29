#!/usr/bin/env python3
"""Paper 4, exploration, one more round: first looks, and the same person. Written December 29, 2026, before the registration.

On December 29 at 10:57 we agreed that script 125 was the last round. NOVA then missed the bar of "one set for all six games" by a little in two games (Bahrami 89.9%, four losses 89.8%) and by more in one
(two-armed 84.4%), and at 12:48 Alejandro opened one more round. So this round was added after a result was known, and the paper says so. The exam games are still unseen.
Where are the models weak? In a game that they have never met, the law and NOVA lose to the standard models in exactly the three games that are played in many short rounds (two-armed, horizon, Fan).
Step 1  FIRST LOOKS    Learning is faster at the first looks at an option:  A = A0 + (1 - A0) c / (1 + N).  A0: the speed as before. N: how often this option was seen in this round; in NOVA old looks fade with rho, like the values.
                       c, from 0 to 1, is one new number for each kind of player. c = 0 is the model as before; c = 1 with A0 = 0 is the plain average. In NOVA only the value learns this way, not the win frequency
Step 2  SAME PERSON    The models hold several kinds of player, and find out from the choices so far which kind fits. Until now they forgot this at the end of every round. Now it is kept over all rounds of a person. No new number.
                       It is put on top of step 1 if step 1 is kept, else on the model as before
Where step 1 comes from: Claude proposed first looks, with a bump on the logit of the speed. Alejandro gave the problem to Gemini (Neon), which named the same cause and proposed A = A0 + (1 - A0) / (1 + N / c), to test it alone,
to give both versions the same starts and steps, and to judge it in left-out games only. Its formula has a jump: at the first look A = 1 for every c above 0, also in a game where one outcome says almost nothing, and c = 0 is not reached
smoothly. The form above keeps the idea without the jump. A part of this kind ("slowing") was in the smallest rule of four of the six games in script 95, but the one rule for all games did without it (script 109).
The written rule (three kinds) and NOVA with momentum and routes (six kinds), both with level and spread. Fitted to six games (one set), and to five games and judged in the sixth (never met): the same starts, 4,000 steps and batches of
whole people for every version, the model as before included.
Fixed before the run (validation people; share = part of what our network predicts above chance; the network has its own numbers in every game, but it too starts every round as a stranger)
  1  FIRST LOOKS is kept if, in games never met, it beats the model as before with z > 1.645 in at least two of the three games with rounds, and in none of the six games it is worse with z < -1.645 or loses more than 2 points
  2  SAME PERSON is kept by the same rule, against the version that step 1 left
  3  THE LAW, by script 125's rule: NOVA, if one set of its numbers keeps at least 90% in all six games and its mean over the never-met games is at most 2 points below that of the written rule; otherwise the written rule.
     Neon calls 90% of a network a poor bar for all games. That may be so, but we do not change this bar after we saw NOVA miss it. Loss in nats per choice and wins against the standard models are reported beside it
  4  If the memory of the person is kept, the standard models get it too: the standard model with six kinds, fitted to each of the three games with rounds, with and without memory of the person. Like is compared with like
This closes the parts. Described: how much of the spread of the outcomes lies between rounds (Neon's second suspect: the spread that a person carries over rounds may be too wide for the two-armed game). Nothing is changed for it here.
Training people to fit, validation people to judge. Test people, the IGT and the exam's data are not read.

  ~/.venvs/p4/bin/python scripts/129_p4_first_looks.py check      # made-up players: are the equations right, is nothing changed when a part is off, is each part found when it is there and not when it is not?
  ~/.venvs/p4/bin/python scripts/129_p4_first_looks.py games      # the six games. If it stops, run it again: finished models are kept
Writes output/p4/first_looks/. Needs scripts 86, 93, 94, 95, 104, 109, 113 and 121 to 125 and the frozen files.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, glob, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "first_looks" if QUICK == 1 else "first_looks_quick"); FROZEN = os.path.join(ROOT, "output", "p4", "frozen", "weights")
CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); st = lambda n: max(20, int(n * QUICK)); Z95 = 1.645; get = lambda f: pickle.load(open(f, "rb"))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
S5 = load("p4noise", "125_p4_noise.py"); S4, U, V, W, E, H, M = S5.S4, S5.U, S5.V, S5.W, S5.E, S5.H, S5.M; jax, jnp, digits, J, tree = S5.jax, S5.jnp, S5.digits, S5.J, S5.tree; TASKS, F, GAP, ROUNDS, NAME = S5.TASKS, S5.F, S5.GAP, S5.ROUNDS, S5.NAME

# ------------------------------------------------------------------ several kinds of player, and one person who plays many rounds
def kinds(one, remember):
    """Script 94's mixture of kinds. remember: what the earlier rounds of the same person said about the kind is kept. The rows of d are whole people, one after another, each with d["people"].shape[1] rounds."""
    def run(p, d, K):
        lp = jax.vmap(lambda q: one(q, d, K))(p["each"]); l = jnp.take_along_axis(lp, d["choice"][None, ..., None], -1)[..., 0] * d["score"]; before = jnp.concatenate([jnp.zeros_like(l[..., :1]), jnp.cumsum(l, -1)[..., :-1]], -1)
        if remember: n, R = d["people"].shape; s = l.sum(-1).reshape(-1, n, R); before = before + (jnp.cumsum(s, -1) - s).reshape(-1, n * R)[..., None]
        w = jax.nn.log_softmax(jax.nn.log_softmax(p["share"])[:, None, None] + before, 0); return jax.nn.logsumexp(w[..., None] + lp, 0)
    return run
def looks(d, K, fade):
    """Before every trial: how often has the option that is about to be chosen been seen in this round? fade: what is left of an old look at every new one."""
    one = jax.nn.one_hot(d["choice"], K, dtype=d["gain"].dtype); f = lambda x: jnp.moveaxis(x, 0, 1); zero = jnp.zeros((len(d["choice"]), K), jnp.result_type(d["gain"].dtype, jnp.asarray(fade).dtype))
    def go(n, t): me, r, on = t; n = jnp.where(r[:, None] > 0, 0., n); return jnp.where(on[:, None] > 0, fade * n + me, n), (n * me).sum(-1)
    return f(jax.lax.scan(go, zero, (f(one), f(d["reset"]), f(d["seen"])))[1])
rule_core = S5.patched(E.run, E, ("ch, gain, loss, reset, seen, left, own = t", "ch, gain, loss, reset, seen, left, own, bump = t"), ('("choice", "gain", "loss", "reset", "seen", "left", "score")', '("choice", "gain", "loss", "reset", "seen", "left", "score", "bump")'), ("one[..., None] * sg(a) * (fed[:, None] - x)", "one[..., None] * (sg(a) + (1 - sg(a)) * bump[:, None, None]) * (fed[:, None] - x)"))
nova_core = S5.patched(V.nova_run, V, ("ch, gain, loss, reset, seen = t", "ch, gain, loss, reset, seen, bump = t"), ('("choice", "gain", "loss", "reset", "seen")', '("choice", "gain", "loss", "reset", "seen", "bump")'), ("ev + a[:, None] * miss[:, None]", "ev + (a + (1 - a) * bump)[:, None] * miss[:, None]"))
def bumped(p, d, K, fade): return {k: v for k, v in p.items() if k != "first"}, {**d, "bump": jax.nn.sigmoid(p["first"]) / (1 + looks(d, K, fade)) if "first" in p else jnp.zeros_like(d["gain"])}
def nova_one(p, d, K): p, d = bumped(p, d, K, jax.nn.sigmoid(p["rho"])); return nova_core(U.two(p, K), d, K)
def rule_one(p, d, K):
    p, d = bumped(p, d, K, 1.); lp = rule_core({k: v for k, v in p.items() if k != "route"}, d, K)
    return jax.nn.log_softmax(lp + p["route"][0] * S5.R.feats(d, K, jax.nn.sigmoid(p["route"][1]), .3)[0] if "route" in p and K > 2 else lp)
PLAYER = {"rule": rule_one, "nova": nova_one}; OLD, FIRST, BOTH, PERSON = "as before", "first looks", "first looks, same person", "same person"; TAG = {OLD: "before", FIRST: "first", BOTH: "first-person", PERSON: "person"}; LOOKS, KEEPS = (FIRST, BOTH), (BOTH, PERSON)
@functools.lru_cache(None)
def runner(model, way): g = kinds(PLAYER[model], way in KEEPS); return lambda p, d, K: g(p["rest"], S4.felt(p["eye"], "both", d), K)
def start(model, way, game, s):
    p = S4.start(model, "both", game, s)
    if way not in LOOKS: return p
    n = len(p["rest"]["share"]); return {**p, "rest": {**p["rest"], "each": {**p["rest"]["each"], "first": J(-2.) + J(.1) * jax.random.normal(jax.random.PRNGKey(200 + s), (n,), J(0.).dtype)}}}

# ------------------------------------------------------------------ whole people in every batch
def by_person(t, d):
    """Adds the number of rounds. Where a game has rounds, every person must have the same number, one after another."""
    n = d["person"].max() + 1; R = 1
    if t in ROUNDS:
        c = np.bincount(d["person"]); R = int(c[0])
        if (c != R).any() or (np.diff(d["person"]) < 0).any(): sys.exit(f"{t}: the rounds of the people are not whole.")
    return {**S4.with_base(t, d), "rounds_each": R}
KEYS = ("choice", "gain", "loss", "reset", "score", "seen", "left", "base")
def num(x): return jnp.asarray(x, J(0.).dtype if np.issubdtype(np.asarray(x).dtype, np.floating) else None)          # data with as many digits as the model's numbers
def batch(d, who, more=()):
    """Whole people, all their rounds in the order of play. more: what else the screen shows (standard models only)."""
    R = d["rounds_each"]; i = (np.asarray(who)[:, None] * R + np.arange(R)).ravel(); return {**{k: num(d[k][i]) for k in KEYS + tuple(more) if k in d}, "people": jnp.zeros((len(who), R))}
def count(d): return len(d["choice"]) // d["rounds_each"]
def losses(run, p, d, rows=2048):
    m = max(1, rows // d["rounds_each"]); return np.concatenate([np.asarray(M.nll(run, p, batch(d, np.arange(a, min(a + m, count(d)))), d["n_options"])) for a in range(0, count(d), m)]).astype(float)
def mean_loss(run, p, d): return losses(run, p, d).sum() / d["score"].sum()
def score(run, p, games, part=1): return float(np.mean([mean_loss(run, p, F[t][part]) / GAP[t] for t in games]))
def together(run, start, games, steps, seed, lr=.02, every=200):
    """Script 123's fit to several games at once, with whole people in a batch (as many as give about as many rounds as before)."""
    p = start; m = v = tree(jnp.zeros_like, p); rng = np.random.default_rng([123, seed]); best = (np.inf, None)
    for i in range(1, steps + 1):
        g = None
        for t in games: tr = F[t][0]; n = count(tr); b = min(max(8, tr["batch"] // tr["rounds_each"]), n); _, q = U.slope(run, p, batch(tr, np.sort(rng.choice(n, b, replace=False))), tr["n_options"]); q = tree(lambda x: x / GAP[t] / len(games), q); g = q if g is None else tree(jnp.add, g, q)
        size = float(jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(g)))); g = tree(lambda x: x * min(1., 1. / (size + 1e-9)), g); m = tree(lambda a, b: .9 * a + .1 * b, m, g); v = tree(lambda a, b: .999 * a + .001 * b * b, v, g); r = lr * min(1., 3 * (1 - (i - 1) / steps)); p = tree(lambda x, a, b: x - r * (a / (1 - .9 ** i)) / (jnp.sqrt(b / (1 - .999 ** i)) + 1e-8), p, m, v)
        if i % every == 0 or i == steps:
            l = score(run, p, games)
            if l < best[0]: best = (l, p)
    return best[1]

# ------------------------------------------------------------------ the jobs: (model, way, game that is left out or None, start); ("standard", with memory or not, game, start)
def ready(data, gap): F.update(data); GAP.update(gap)
def path(j): return os.path.join(OUT, "models", f"{j[0]}_{TAG.get(j[1], j[1])}_{j[2]}_{j[3]}.pkl")
def standard(t, remember):
    base = H.BASE[H.OF[t][-1]]; run, begin = kinds(lambda q, d, K: base[0](q, d, K), remember), H.kinds(*base)[1]; return run, begin
def job(j):
    if os.path.exists(path(j)): return j, 0.
    t0 = time.time(); model, way, game, s = j
    if model == "standard":
        digits(True); run, begin = standard(game, way == "memory"); key = jax.random.PRNGKey(s); p = H.shaken(begin(key), jax.random.fold_in(key, 7)); p = tree(lambda x: x.astype(jnp.float64), p)
        for again in range(3): p = fit_one(run, p if again == 0 else H.shaken(p, jax.random.fold_in(key, again)), game, st(3000), 10 * s + again)
        out = dict(p=E.host(p), L={game: losses_screen(run, p, F[game][1])}, fit=0.); out["fit"] = float(out["L"][game].sum())
    else: digits(model == "rule"); run = runner(model, way); play = [t for t in TASKS if t != game]; p = together(run, start(model, way, game, s), play, st(4000), s); out = dict(p=E.host(p), L={t: losses(run, p, F[t][1]) for t in ([game] if game else TASKS)}, fit=score(run, p, play))
    jax.clear_caches(); pickle.dump(out, open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j)); return j, (time.time() - t0) / 60
def losses_screen(run, p, d, rows=2048): m = max(1, rows // d["rounds_each"]); return np.concatenate([np.asarray(M.nll(run, p, batch(d, np.arange(a, min(a + m, count(d))), ("screen",)), d["n_options"])) for a in range(0, count(d), m)]).astype(float)
def fit_one(run, p, t, steps, seed, lr=.02, every=100):
    tr, va = F[t]; m = v = tree(jnp.zeros_like, p); rng = np.random.default_rng([129, seed]); best = (losses_screen(run, p, va).sum(), p); n = count(tr); b = min(max(8, tr["batch"] // tr["rounds_each"]), n)
    for i in range(1, steps + 1):
        p, m, v, _ = M.adam(run, p, m, v, batch(tr, np.sort(rng.choice(n, b, replace=False)), ("screen",)), tr["n_options"], lr * min(1., 3 * (1 - (i - 1) / steps)), float(i))
        if i % every == 0 or i == steps:
            l = losses_screen(run, p, va).sum()
            if l < best[0]: best = (l, p)
    return best[1]
def best_of(model, way, game): return min((get(path((model, way, game, s))) for s in range(3) if os.path.exists(path((model, way, game, s)))), key=lambda r: r["fit"])
def between(t, d):
    """Share of the spread of the outcomes that lies between the rounds, and not inside them."""
    y, on = d["gain"] - d["loss"], d["seen"] > 0; n = on.sum(1); m = (y * on).sum(1) / np.maximum(n, 1); a = (n * m).sum() / n.sum(); return float((n * (m - a) ** 2).sum() / (((y - a) ** 2) * on).sum())
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: tuple(by_person(t, T.load(t, g)) for g in ("train", "validation")) for t in TASKS}; D = {t: data[t][1] for t in TASKS}; n = {t: D[t]["score"].sum() for t in TASKS}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in TASKS}; os.makedirs(os.path.join(OUT, "models"), exist_ok=True); t0 = time.time(); std, net = {}, {}; digits(False); plain = lambda t: {k: v for k, v in D[t].items() if k not in ("base", "rounds_each")}
    for t in TASKS: s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); std[t] = M.losses(H.MODELS[s["name"]][0], s["p"], plain(t)).astype(float); net[t] = np.mean([E.net_losses(get(f)["p"], plain(t))[0] for f in sorted(glob.glob(os.path.join(FROZEN, f"{t}_network_*.pkl")))], 0).astype(float); jax.clear_caches()
    gap = {t: float((ch[t] - net[t].sum()) / n[t]) for t in TASKS}; keeps = lambda t, l: float((ch[t] - l.sum()) / (ch[t] - net[t].sum())); zv = lambda a, b, t: M.zscore(a, b, D[t]); KIND = ("rule", "nova"); one, away = {}, {}
    def work(jobs):
        todo = [j for j in jobs if not os.path.exists(path(j))]; print(f"{len(todo)} models to fit on {min(CORES, max(1, len(todo)))} cores; {len(jobs) - len(todo)} are there already", flush=True)
        if todo:
            with mp.get_context("spawn").Pool(min(CORES, len(todo)), initializer=ready, initargs=(data, gap)) as P:
                for i, (j, m) in enumerate(P.imap_unordered(job, todo, 1), 1): print(f"  {i}/{len(todo)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    def take(k, w):
        one[k, w] = best_of(k, w, None)
        for t in TASKS: away[k, w, t] = best_of(k, w, t)["L"][t]
    def verdict(k, new, base): z = {t: zv(away[k, base, t], away[k, new, t], t) for t in TASKS}; up = {t: keeps(t, away[k, new, t]) - keeps(t, away[k, base, t]) for t in TASKS}; won = [t for t in ROUNDS if z[t] > Z95]; bad = [t for t in TASKS if z[t] < -Z95 or up[t] < -.02]; return len(won) >= 2 and not bad, z, won, bad
    need = lambda k, w: [(k, w, t, s) for t, S in [(None, 3)] + [(t, 2) for t in TASKS] for s in range(S)]; work([j for k in KIND for w in (OLD, FIRST) for j in need(k, w)]); [take(k, w) for k in KIND for w in (OLD, FIRST)]; V1 = {k: verdict(k, FIRST, OLD) for k in KIND}; mid = {k: FIRST if V1[k][0] else OLD for k in KIND}; new = {k: BOTH if V1[k][0] else PERSON for k in KIND}
    work([j for k in KIND for j in need(k, new[k])] + [("standard", w, t, s) for t in ROUNDS for w in ("memory", "stranger") for s in range(3)]); [take(k, new[k]) for k in KIND]; V2 = {k: verdict(k, new[k], mid[k]) for k in KIND}; final = {k: new[k] if V2[k][0] else mid[k] for k in KIND}
    ALL = {k: (OLD, FIRST, new[k]) for k in KIND}; mem = {(t, w): best_of("standard", w, t)["L"][t] for t in ROUNDS for w in ("memory", "stranger")}; row = lambda name, f: say(f"  {name:58s}" + "".join(f"{f(t):>14s}" for t in TASKS)); floor = {}; mean = lambda f: np.mean([max(0., keeps(t, f(t))) for t in TASKS])
    say(f"Paper 4: first looks, and the same person. {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read. This round was opened after script 125's result was known.")
    say("\nThe games"); row("", str); row("rounds each person played", lambda t: str(D[t]["rounds_each"])); row("loss of guessing, nats per choice", lambda t: f"{ch[t] / n[t]:.3f}"); row("loss of our network", lambda t: f"{net[t].sum() / n[t]:.3f}"); row("share of the outcomes' spread between rounds (training)", lambda t: f"{between(t, data[t][0]):.0%}" if t in ROUNDS else "-")
    say("\nShare of what our network predicts above chance (the network has its own numbers in every game, and meets a stranger in every round)"); row("", str); row("our standard models, own numbers (frozen)", lambda t: f"{keeps(t, std[t]):.1%}")
    for w, name in (("stranger", "  fitted here, 64-bit, 27,000 steps"), ("memory", "  and with memory of the person")): row(name, lambda t: f"{keeps(t, mem[t, w]):.1%}" if t in ROUNDS else "-")
    for k in KIND:
        for title, f in (("one set for all six games", lambda w, t: one[k, w]["L"][t]), ("A GAME THAT IT HAS NEVER MET", lambda w, t: away[k, w, t])):
            say(f"{NAME[k]}: {title}")
            for w in ALL[k]: floor[k, w] = mean(lambda t: f(w, t)); say(f"  {w:58s}" + "".join(f"{keeps(t, f(w, t)):>14.1%}" for t in TASKS) + f"    mean {floor[k, w]:.1%}")
    say("\nNever met: loss in nats per choice (lower is better)"); row("", str); row("our standard models, fitted there (frozen)", lambda t: f"{std[t].sum() / n[t]:.4f}"); [row(f"{NAME[k]}: {w}", lambda t: f"{away[k, w, t].sum() / n[t]:.4f}") for k in KIND for w in ALL[k]]
    say("Never met: z of each step (above 0: better)"); [row(f"{NAME[k]}: {w}", lambda t: f"{v[k][1][t]:+.1f}") for k in KIND for w, v in ((f"{FIRST} against {OLD}", V1), (f"{new[k]} against {mid[k]}", V2))]
    say("Never met, against the standard model that was fitted to that very game: z"); [row(f"{NAME[k]}: {w}", lambda t: f"{zv(std[t], away[k, w, t], t):+.1f}") for k in KIND for w in ALL[k]]; say("\nTHE VERDICTS")
    for k in KIND:
        say(f"  {NAME[k]}:")
        for i, name, (ok, z, won, bad) in ((1, "FIRST LOOKS", V1[k]), (2, "SAME PERSON", V2[k])): say(f"    {i} {name} is {'KEPT' if ok else 'NOT KEPT'}: better in {len(won)} of the 3 games with rounds ({', '.join(won) or 'none'}); worse in {', '.join(bad) or 'none of the six'}")
        far = [t for t in TASKS if keeps(t, away[k, final[k], t]) >= .9]; low = [t for t in TASKS if keeps(t, one[k, final[k]]["L"][t]) < .9]; say(f"    Final version: {final[k]}. Mean in never-met games {floor[k, final[k]]:.1%}, at least 90% in {len(far)} of 6 ({', '.join(far) or 'none'}); one set for all six games: {'at least 90% in every game' if not low else 'below 90% in ' + ', '.join(low)}")
    size = lambda k: E.nums(one[k, final[k]]["p"]); good = all(keeps(t, one["nova", final["nova"]]["L"][t]) >= .9 for t in TASKS); near = floor["nova", final["nova"]] >= floor["rule", final["rule"]] - .02; law = "nova" if good and near else "rule"
    say(f"\n3 THE LAW: {NAME[law].upper()}, {final[law]}, {size(law)} numbers. (NOVA: one set at least 90% everywhere: {'yes' if good else 'no'}; at most 2 points behind in never-met games: {'yes' if near else 'no'}; {size('nova')} numbers.) The parts are closed.")
    say("\n4 LIKE WITH LIKE: the standard model of the game, fitted there, against our final version, never met (nothing fitted) and one set; z above 0: ours is better"); row("", str)
    for k in KIND:
        for name, L in (("never met", lambda t: away[k, final[k], t]), ("one set", lambda t: one[k, final[k]]["L"][t])): row(f"{NAME[k]}, {name}", lambda t: f"{zv(mem[t, 'memory'] if t in ROUNDS and final[k] in KEEPS else std[t], L(t), t):+.1f}")
    say("  (if the memory of the person is kept, the standard model has it too. If job 33 changes the standard models, these lines are run again with them)")
    for k in KIND: e = one[k, FIRST]["p"]["rest"]; w = np.exp(np.asarray(jax.nn.log_softmax(jnp.asarray(e["share"])))); say(f"First looks, {NAME[k]}, one set: c = {', '.join(f'{1 / (1 + np.exp(-float(x))):.2f} ({s:.0%} of the players)' for x, s in zip(np.asarray(e['each']['first']), w))}")

# ------------------------------------------------------------------ made-up players: two kinds who play many short rounds
def make(first, n, rng, R=20, T=10):
    """Two kinds of player: one learns fast and chooses clearly, one learns slowly and avoids repeating. first: c of the model."""
    who = rng.random(n) < .5; k = np.repeat(who, R); N = n * R; r = np.arange(N); mu = rng.normal(0, 1, (N, 2)); a = np.where(k, 1.5, -1.2); b, c = np.where(k, 4., 1.5), np.where(k, .5, -1.); Q, last, seen = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2)); ch, G, P = np.zeros((N, T), np.int32), np.zeros((N, T)), np.zeros((N, T))
    for t in range(T):
        z = b[:, None] * Q + c[:, None] * last; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > rng.random((N, 1))).argmax(1), 1); y = mu[r, j] + rng.normal(0, .3, N); ch[:, t], G[:, t], P[:, t] = j, y, p[r, j]; s0 = 1 / (1 + np.exp(-a)); s = s0 + (1 - s0) * first / (seen[r, j] + 1); Q[r, j] += s * (y - Q[r, j]); seen[r, j] += 1; last[:] = 0; last[r, j] = 1
    f = lambda x: np.asarray(x, np.float32); reset = np.zeros((N, T)); reset[:, 0] = 1; return dict(choice=ch, gain=f(np.maximum(G, 0)), loss=f(np.maximum(-G, 0)), left=f(0 * G), reset=f(reset), score=f(1 + 0 * G), seen=f(1 + 0 * G), n_options=2, batch=960, person=np.repeat(np.arange(n), R)), P
def small(p, d, K):
    """One kind of a small learner: value, repeating, noise, first looks."""
    f = lambda k: jnp.moveaxis(d[k], 0, 1)
    def go(s, t): q, last = s; c, g, l, r, n = t; q, last = (jnp.where(r[:, None] > 0, 0., x) for x in (q, last)); me = jax.nn.one_hot(c, K, dtype=g.dtype); out = jnp.exp(p["b"]) * q + p["stay"] * last; a = jax.nn.sigmoid(p["a"]); a = a + (1 - a) * (jax.nn.sigmoid(p["first"]) if "first" in p else 0.) / (n + 1); return (q + me * a[:, None] * ((g - l)[:, None] - q), me), out
    z = jnp.zeros((len(d["choice"]), K), d["gain"].dtype); return jax.nn.log_softmax(jnp.moveaxis(jax.lax.scan(go, (z, z), tuple(f(k) for k in ("choice", "gain", "loss", "reset", "looks")))[1], 0, 1))
def check_job(a):
    first, way, steps = a; digits(True); tr, va, (te, P) = make(first, 150, np.random.default_rng([129, 0]))[0], make(first, 60, np.random.default_rng([129, 1]))[0], make(first, 200, np.random.default_rng([129, 2])); F["fan"] = tuple(by_person("fan", x) for x in (tr, va)); te = by_person("fan", te); GAP["fan"] = 1.; g = kinds(small, way in KEEPS); run = lambda p, d, K: g(p, {**d, "looks": looks(d, K, 1.)}, K); best = (np.inf, None)
    for s in (0, 1):
        k = jax.random.PRNGKey(s); p = dict(share=jnp.zeros(2), each={n: J(x) + .3 * jax.random.normal(jax.random.fold_in(k, i), (2,)) for i, (n, x) in enumerate(dict(a=[1., -1.], b=[1., 0.], stay=[0., 0.]).items())})
        if way in LOOKS: p["each"]["first"] = jnp.full(2, -2.)
        p = together(run, p, ["fan"], steps, s); l = score(run, p, ["fan"]); best = min(best, (l, p), key=lambda x: x[0])
    L = losses(run, best[1], te); c = np.log(2) * L.size; jax.clear_caches(); return first, way, (c - L.sum()) / (c + np.log(P).sum()), L, te["person"]
def by_hand(p, ch, y, c, fade, K=4):
    """NOVA with first looks in plain Python, for one player: values, win frequencies, perseverance; no reference, no momentum, no routes."""
    q = lambda v: 1 / (1 + np.exp(-v)); ev, ef, ps, N, out = np.full(K, p["q0"]), np.zeros(K), np.zeros(K), np.zeros(K), []
    for j, x in zip(ch, y):
        v = ev + p["bf"] * ef + p["bp"] * ps; out.append(v - np.log(np.exp(v).sum())); a, o = (q(p["win"]), q(p["lose"])) if x >= 0 else (q(p["lose"]), q(p["win"])); u = np.exp(p["worth"]) * np.sign(x) * (abs(x) + 1e-6) ** (2 * q(p["alpha"])); fast = a + (1 - a) * c / (1 + N[j]); me = np.arange(K) == j
        ev = np.where(me, ev + fast * (u - ev), q(p["rho"]) * ev); ef = np.where(me, ef + a * (np.sign(x) - ef), ef + o * (-np.sign(x) / (K - 1) - ef)); ps = q(p["trace"]) * np.where(me, 1., ps); N = fade * N + me
    return np.array(out)
def check(say):
    good = True; digits(True)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    rng = np.random.default_rng(1); sig = lambda v: 1 / (1 + np.exp(-v)); d = make(0., 4, rng, 5, 8)[0]; d["seen"][rng.random(d["seen"].shape) < .1] = 0; d = by_person("fan", d); q = batch(d, np.arange(4)); n = np.asarray(looks(q, 2, 1.)); want = np.array([[sum(d["seen"][i, s] > 0 and d["choice"][i, s] == d["choice"][i, t] for s in range(t)) for t in range(8)] for i in range(20)]); line(np.abs(n - want).max() < 1e-9, "the looks at an option are those of a plain count within the round")
    ch, y = rng.integers(0, 4, 40), rng.normal(.2, 1, 40); x = {k: J(v)[None] for k, v in dict(gain=np.maximum(y, 0), loss=np.maximum(-y, 0), reset=np.eye(40)[0], seen=np.ones(40), score=np.ones(40), left=np.zeros(40)).items()}; x["choice"] = jnp.asarray(ch)[None]; p = {k: J(float(v)) for k, v in V.nova_start("none", [])(None).items()}; p["first"] = J(.4); w = np.abs(np.asarray(nova_one(p, x, 4))[0] - by_hand({k: float(v) for k, v in p.items()}, ch, y, sig(.4), sig(float(p["rho"])))).max(); line(w < 1e-6, f"NOVA with first looks is the equation worked out by hand (difference {w:.0e})")
    lp = np.asarray(rule_core(dict(w=J([[0., 1., -1., 0.]]), chosen=J([-40.]), other=J([-40.])), bumped(dict(first=J(40.)), x, 4, 1.)[1], 4))[0]; v = np.array([[y[:t][ch[:t] == k].mean() if (ch[:t] == k).any() else 0. for k in range(4)] for t in range(40)]); v = v - np.log(np.exp(v).sum(1, keepdims=True)); line(np.abs(lp - v).max() < 1e-9, f"the written rule with c = 1 and no other learning keeps plain averages (difference {np.abs(lp - v).max():.0e})")
    p = dict(share=J([.3, -.2]), each=dict(a=J([1., -1.]), b=J([1., 0.]), stay=J([.5, -.5]))); q["looks"] = looks(q, 2, 1.); lp = np.asarray(jax.vmap(lambda e: small(e, q, 2))(p["each"])); L = np.take_along_axis(lp, d["choice"][None, ..., None], -1)[..., 0]; sh = np.exp(np.asarray(p["share"])) / np.exp(np.asarray(p["share"])).sum(); got = np.exp(np.take_along_axis(np.asarray(kinds(small, True)(p, q, 2)), d["choice"][..., None], -1)[..., 0]); worst = 0.
    for i in range(20):
        for t in range(8): past = L[:, (i // 5) * 5:i].sum((1, 2)) + L[:, i, :t].sum(1); w = sh * np.exp(past - past.max()); worst = max(worst, abs((w / w.sum() * np.exp(L[:, i, t])).sum() - got[i, t]))
    line(worst < 1e-9, f"the belief about the kind is Bayes' rule over all earlier choices of the person, rounds before included (largest difference {worst:.0e})")
    for k in ("rule", "nova"):
        a = S4.start(k, "both", None, 0); long = by_person("restless", V.pack(rng.integers(0, 4, (3, 30)), V.drift(3, rng, 30))); c = batch(long, np.arange(3)); u, v = np.asarray(runner(k, OLD)(a, c, 4)), np.asarray(S4.runner(k, "both")(a, c, 4)); a["rest"] = {**a["rest"], "each": {**a["rest"]["each"], "first": jnp.full(len(a["rest"]["share"]), -40.)}}; w = np.asarray(runner(k, FIRST)(a, c, 4)); line(max(np.abs(u - v).max(), np.abs(w - v).max()) < 1e-6, f"with both parts off, and with c = 0, {NAME[k]} is script 124's (differences {np.abs(u - v).max():.0e} and {np.abs(w - v).max():.0e})")
    todo = [(f, w, st(1500)) for f in (0., .8) for w in (OLD, FIRST, PERSON, BOTH)]
    with mp.get_context("spawn").Pool(min(CORES, len(todo))) as P: got = {(f, w): (s, L, who) for f, w, s, L, who in P.imap_unordered(check_job, todo, 1)}
    z = lambda f, a, b: M.zscore(got[f, a][1], got[f, b][1], dict(person=got[f, a][2])); line(z(0., OLD, PERSON) > Z95 and got[0., PERSON][0] >= .97, f"two kinds of player, 20 short rounds each: as strangers {got[0., OLD][0]:.1%} of what can be predicted, as the same person {got[0., PERSON][0]:.1%}, z = {z(0., OLD, PERSON):+.1f}")
    line(z(.8, OLD, FIRST) > Z95 and z(.8, PERSON, BOTH) > Z95, f"players who learn faster at first looks: z = {z(.8, OLD, FIRST):+.1f} as strangers and {z(.8, PERSON, BOTH):+.1f} with memory of the person"); line(z(0., OLD, FIRST) < Z95 and z(0., PERSON, BOTH) < Z95, f"players who do not: z = {z(0., OLD, FIRST):+.1f} and {z(0., PERSON, BOTH):+.1f}, so nothing is found where nothing is")
    say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
