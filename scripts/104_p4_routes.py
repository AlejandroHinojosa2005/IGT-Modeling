#!/usr/bin/env python3
"""Paper 4, exploration: do people repeat their routes? Written December 27, 2026, after a first look on the two disclosed IGT samples; this script makes that look repeatable and takes it to the other games.

A route: when you leave a deck, you go where you went the last times you left it. New parts for NOVA (script 99's fits, folds and forward test; every part is 0 when switched off):
  route     M[from, :] <- M[from, :] + tT (one(to) - M[from, :]) at every switch;  bT M[last deck, :] is added to the values. Two numbers
  moves     ONE memory of what you did the last times you were on this deck, staying included, in the place of momentum: the textbook habit (Miller, Shenhav & Ludvig, 2019) with the deck that you are
            on as the state. Two numbers
Controls, because a route could be something simpler:
  next      a pull to the deck on the right and one to the deck on the left (the layout of the table)
  sweep     the same step as lately (A to B, then B to C), whatever the deck
  ret       a pull back to the deck that you were on before this one (going back and forth)
  habit     the count of past choices of each deck (paper 3's habit)

  igt    both samples: every model, held out and forward; how often routes are repeated, in people and in the models; made-up players: can the test be fooled, can route and moves be told apart?
  games  the three training games with four options (Bahrami, restless, four-losses; training people to fit, validation people to judge; one setting for everyone): four copies of the one rule, with
         and without momentum, and all sixteen parts of script 95, each with route, moves, or map added (map: a fixed liking for each way from one option to another, the same for everyone). In a game
         with two options there is only one way to go, so routes cannot show. If job 12 is done, our network and the ceiling stand beside them: the network has a memory for every option, not for
         every pair of options, so it cannot store routes
  check  made-up players of a four-option game, with and without routes

  ~/.venvs/p4/bin/python scripts/104_p4_routes.py igt | check | games
Writes output/p4/routes/. P4_ROUTE_OUT sets another folder. The blind IGT data and all test people stay closed. Needs scripts 86, 91, 93, 95 and 99.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.environ.get("P4_ROUTE_OUT", os.path.join(ROOT, "output", "p4", "routes")); CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2)))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
N = load("p4nova", "99_p4_nova_parts.py"); import jax, jax.numpy as jnp

# ------------------------------------------------------------------ NOVA with the parts
OLD = dict(N.PARTS); N.OUT = os.path.join(OUT, "igt")
N.PARTS = {"momentum": OLD["momentum"], "habit": OLD["habit"], "route": (["bT", "tT"], [-10, 0], [10, 1], [0, .3]), "moves": (["bV", "tV"], [-10, 0], [10, 1], [0, .3]), "next": (["bR", "bL"], [-5, -5], [5, 5], [0, 0]), "sweep": (["bD", "tD"], [-10, 0], [10, 1], [0, .3]), "ret": (["bB"], [-10], [10], [0])}
def lp_of(parts, names, lo, hi):
    ix = {n: i for i, n in enumerate(names)}; lo, hi = jnp.array(lo), jnp.array(hi); one = jnp.eye(4)
    def f(x, ch, net):
        p = lo + (hi - lo) * jax.nn.sigmoid(x); g = lambda n, d=0.: p[ix[n]] if n in ix else d; Ar, Ap, K, D = g("Arew"), g("Apun"), 3 ** g("Kprime") - 1, g("D")
        def step(s, a):
            Ev, EF, PS, H, last, S, M, W, Z, before = s; j, y = a; off = jnp.stack([jnp.roll(last, k) for k in range(4)], 0)
            V = Ev + EF * g("betaF") + PS * g("betaP") + H * g("betaH") + g("bm") * S * last + g("bT") * (last @ M) + g("bV") * (last @ W) + g("bR") * off[1].at[0].set(0.) + g("bL") * off[3].at[3].set(0.) + g("bD") * (Z @ off) + g("bB") * before; l = jax.nn.log_softmax(V)[j]
            me = one[j]; xx = y / 100; sgn = jnp.sign(xx); size = jnp.where(xx == 0, 1., jnp.abs(xx)); u = sgn * size ** g("alpha"); lost = xx < 0; A, A2 = jnp.where(lost, Ap, Ar), jnp.where(lost, Ar, Ap); Ev = jnp.where(me > 0, Ev + A * (u - Ev), D * Ev); EF = jnp.where(me > 0, EF + A * (sgn - EF), EF + A2 * (-sgn / 3 - EF)); PS = jnp.where(me > 0, 1., PS) / (1 + K)
            has = last.sum() > 0; left = has & (last[j] < .5); M = jnp.where(left, M + g("tT") * last[:, None] * (me - M), M); W = jnp.where(has, W + g("tV") * last[:, None] * (me - W), W); Z = jnp.where(left, Z + g("tD") * (off @ me - Z), Z)
            return (Ev, EF, PS, H + me / 100, me, S + g("tau") * (last[j] - S), M, W, Z, jnp.where(left, last, before)), l
        z = jnp.zeros(4); m0 = jnp.zeros((4, 4)); return jax.lax.scan(step, (g("Q0") + z, z, z, z, z, jnp.array(0.), m0, m0, z, z), (ch, net))[1]
    return f
old_lp, N.lp_of = N.lp_of, lp_of
def job(a): return N.job(a)
deep = lambda m: 0 if m == "nova" else m.count("+") + 1
def fit(sets, models, limit=1e9):
    """Every fold of every model, the smaller models first."""
    t0 = time.time(); every = {"+".join(m.split("+")[:k]) for m in models for k in range(1, deep(m) + 1)} | {"nova"} - {""}
    for d in range(max(map(deep, every)) + 1):
        J = [(s, m, f) for s in sets for m in sorted(every) if deep(m) == d for f in range(1, 12) if not os.path.exists(N.path(s, m, f))]
        if J:
            with mp.get_context("spawn").Pool(min(CORES, len(J))) as P:
                it = P.imap_unordered(job, J)
                for i in range(1, len(J) + 1):
                    try: a, m = it.next(timeout=max(.1, limit - (time.time() - t0)))
                    except mp.TimeoutError: P.terminate(); sys.exit("Time is up; run it again to go on.")
                    if i % 20 == 0 or i == len(J): print(f"  {i}/{len(J)} fits with {d} parts; {(time.time() - t0) / 60:.0f} minutes", flush=True)
MODELS = ["momentum", "moves", "momentum+route", "momentum+moves", "momentum+next", "momentum+sweep", "momentum+ret", "momentum+habit", "momentum+route+next", "momentum+route+sweep", "momentum+route+ret", "momentum+route+habit", "momentum+route+moves", "moves+route", "moves+ret", "moves+habit"]
def table(data, say):
    ch, net, known = N.people(data); n = known[:, 1:].sum(1); say(f"\n{data}: {len(ch)} people. Held out: ten folds spread over the session. Forward: numbers from choices 1 to 70, judged on 71 to 100")
    def row(m, base): h, w = N.held(data, m) - N.held(data, base), N.forward(data, m) - N.forward(data, base); g = N.group(data, m); new = [k for p in m.split("+")[deep(base) if m.startswith(base + "+") else 0:] for k in N.PARTS[p][0]]; say(f"  {m:24s}{len(N.spec(m)[1]):4d}{h.sum():+10.1f}{N.z_of(h):7.2f}{np.mean(h > 0):8.0%}{w.sum():+10.1f}{N.z_of(w):7.2f}{np.exp(N.held(data, m) / n).mean():9.4f}   " + ", ".join(f"{k} {g[k][0]:+.2f}" for k in new))
    head = f"{'numbers':>4s}{'held out':>7s}{'z':>7s}{'better':>8s}{'forward':>10s}{'z':>7s}{'chance':>9s}   group setting"
    for base, ms in (("nova", ["momentum", "moves", "momentum+route", "momentum+moves"]), ("momentum", ["momentum+" + p for p in ("route", "moves", "next", "sweep", "ret", "habit")] + ["moves"]), ("momentum+route", ["momentum+route+" + p for p in ("next", "sweep", "ret", "habit", "moves")] + ["momentum+moves"]), ("moves", ["moves+route", "moves+ret", "moves+habit"])): say(f"\n  {'against NOVA' + ('' if base == 'nova' else ' + ' + base):22s}{head}"); [row(m, base) for m in ms]
def routes(ch, net, known, P=None):
    """Of the switches away from a deck that was left before: how often to the same deck as the last time (seen), and how often the model expects it, given that the person switches."""
    n, T = ch.shape; to = np.full((n, 4), -1); r = np.arange(n); seen, want, on = np.zeros((n, T)), np.zeros((n, T)), np.zeros((n, T), bool)
    for t in range(1, T):
        a = ch[:, t - 1]; sw = (ch[:, t] != a) & (known[:, t] > 0); k = to[r, a]; w = sw & (k >= 0); on[w, t] = True; seen[w, t] = ch[w, t] == k[w]
        if P is not None: q = P[:, t].copy(); q[r, a] = 0; q /= np.maximum(q.sum(1, keepdims=True), 1e-12); want[w, t] = q[r[w], k[w]]
        to[r[sw], a[sw]] = ch[sw, t]
    return seen, want, on
def chances(data, m): N.lp_of = lp_of; return N.chances(data, m)
def look(data, say):
    say(f"\nRoutes, {data}: of the switches away from a deck that was left before, how many go where the last one went? A third would be chance if all decks were alike"); Q = lambda x, on: "  ".join(f"{x[:, a:a + 25][on[:, a:a + 25]].mean():.3f}" for a in range(0, 100, 25)); first = True
    for m in ("nova", "momentum", "moves", "momentum+route"):
        ch, net, known, P = chances(data, m); s, w, on = routes(ch, net, known, P)
        if first: say(f"  {'':34s}  all    quarters of the session"); say(f"  {'people':34s}{s[on].mean():.3f}   {Q(s, on)}"); first = False
        say(f"  {'expected, ' + m:34s}{w[on].mean():.3f}   {Q(w, on)}")
    for m in ("nova", "momentum", "moves", "momentum+route"): R = [routes(*N.people(N.make_players(data, m, s))) for s in range(1, 6)]; say(f"  {'playing on its own, ' + m:34s}{np.mean([s[on].mean() for s, _, on in R]):.3f}")
WORLDS = ["momentum", "momentum+route", "moves", "momentum+ret"]; TESTS = ["momentum", "momentum+route", "moves", "momentum+ret"]
def recover(data, say):
    say(f"\nCan the test be fooled? Made-up players with the numbers of the people of {data}. Gain over NOVA + momentum, held out (z); forward (z)"); say(f"  {'the players follow':20s}" + "".join(f"{m:>32s}" for m in TESTS[1:]))
    for w in WORLDS:
        d = N.make_players(data, w); c = []
        for m in TESTS[1:]: h, f = N.held(d, m) - N.held(d, "momentum"), N.forward(d, m) - N.forward(d, "momentum"); c.append(f"{h.sum():+.0f} ({N.z_of(h):.1f}); {f.sum():+.0f} ({N.z_of(f):.1f})")
        say(f"  {w:20s}" + "".join(f"{x:>32s}" for x in c))
    m = "momentum+route"; T, R = (pickle.load(open(N.path(q, m, 1), "rb"))["X"] for q in (data, N.make_players(data, m))); _, names, _, _, _ = N.spec(m); rank = lambda a: np.argsort(np.argsort(a)); say("  numbers found back in the players who follow momentum+route (rank correlation over people): " + ", ".join(f"{k} {np.corrcoef(rank(T[:, i]), rank(R[:, i]))[0, 1]:.2f}" for i, k in enumerate(names) if k in ("bm", "tau", "bT", "tT")))
def igt(say):
    rng = np.random.default_rng(1); ch, net = rng.integers(0, 4, (3, 100)), rng.choice([100., 50., -150., -1150., 0.], (3, 100)); good = True; keep = N.PARTS
    for m in ("nova", "momentum", "habit"): parts, n, lo, hi, at = N.spec(m); x = N.to_x(at, lo, hi) + rng.normal(0, .5, (3, len(at))); d = float(np.abs(jax.vmap(lp_of(parts, n, lo, hi))(x, ch, net) - jax.vmap(old_lp(parts, n, lo, hi))(x, ch, net)).max()); good &= d < 1e-9; say(f"{'PASS' if d < 1e-9 else 'FAIL'}  {m}: as in script 99 (difference {d:.0e})")
    _, n1, lo1, hi1, at1 = N.spec("momentum"); x1 = N.to_x(at1, lo1, hi1) + rng.normal(0, .5, (3, len(at1))); b = np.array(jax.vmap(lp_of(["momentum"], n1, lo1, hi1))(x1, ch, net))
    for q in ("route", "moves", "next", "sweep", "ret"): parts, n, lo, hi, at = N.spec("momentum+" + q); x = np.concatenate([x1, np.tile(N.to_x(at, lo, hi)[len(at1):], (3, 1))], 1); f = jax.vmap(lp_of(parts, n, lo, hi)); d = np.abs(np.array(f(x, ch, net)) - b).max(); x[:, len(at1)] += 1; mv = np.abs(np.array(f(x, ch, net)) - b).max(); ok = d < 1e-6 < 1e-3 < mv; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {q}: off differs by {d:.0e}; on changes the predictions by up to {mv:.2f}")
    if not good: sys.exit("A check failed.")
    limit = float(os.environ.get("P4_LIMIT", 1e9)); sets = ("horstmann", "replication438"); fit(sets, MODELS, limit)
    for d in sets: table(d, say); look(d, say)
    fit([N.make_players("replication438", w) for w in WORLDS], TESTS, limit); recover("replication438", say)

# ------------------------------------------------------------------ the other games
def feats(d, K, pr, pw):
    """For every trial: the memory of routes and of moves of the option that was chosen last; pr, pw: their speeds."""
    f = lambda k: jnp.moveaxis(d[k], 0, 1); B = d["choice"].shape[0]; one = jnp.eye(K)
    def go(s, t):
        last, M, W = s; ch, reset, seen = t; r = reset > 0; last = jnp.where(r[:, None], 0., last); M, W = (jnp.where(r[:, None, None], 0., v) for v in (M, W)); out = (jnp.einsum("bk,bkj->bj", last, M), jnp.einsum("bk,bkj->bj", last, W), last); me = one[ch]; has = last.sum(-1) > 0; left = has & ((last * me).sum(-1) < .5); up = lambda A, a, on: jnp.where(on[:, None, None], A + a * last[..., None] * (me[:, None] - A), A); q = seen > 0
        return (jnp.where(q[:, None], me, last), jnp.where(q[:, None, None], up(M, pr, left), M), jnp.where(q[:, None, None], up(W, pw, has), W)), out
    _, o = jax.lax.scan(go, (jnp.zeros((B, K)), jnp.zeros((B, K, K)), jnp.zeros((B, K, K))), (f("choice"), f("reset"), f("seen"))); return [jnp.moveaxis(v, 0, 1) for v in o]
def run(p, d, K):
    E = sys.modules["p4explore"]; lp = E.run({k: v for k, v in p.items() if k not in ("route", "moves", "map")}, d, K); sg = jax.nn.sigmoid; R, W, last = feats(d, K, sg(p["route"][1]) if "route" in p else .3, sg(p["moves"][1]) if "moves" in p else .3); add = 0.
    if "route" in p: add = add + p["route"][0] * R
    if "moves" in p: add = add + p["moves"][0] * W
    if "map" in p: add = add + last @ (p["map"] * (1 - jnp.eye(K)))
    return jax.nn.log_softmax(lp + add)
BAR = .0025          # a part wins with z > 1.645 and at least a quarter of a percent more of what can be predicted, as in H6b
NEW = dict(route=lambda K: jnp.array([0., -1.]), moves=lambda K: jnp.array([0., -1.]), map=lambda K: jnp.zeros((K, K))); F = {}
def ready(data): load("p4explore", "95_p4_explore.py"); F.update(data)
def game_job(a):
    task, base, adds, start, steps = a; E = sys.modules["p4explore"]; tr, va = F[task]; K = tr["n_options"]; parts = {"copies": (), "copies + momentum": ("momentum",), "all parts": tuple(p for p in E.PARTS if p != "told")}[base]
    init = lambda k: {**E.with_parts(E.M.trace_init(jax.random.fold_in(k, start), 4), parts, K), **{n: NEW[n](K) for n in adds}}; p = E.M.fit(run, init, tr, va, steps, .02, 1)[1]; l = E.M.losses(run, p, va); jax.clear_caches(); return a[:4], np.asarray(l, float), E.host({k: p[k] for k in ("stay_pull", "stay_pace", *adds) if k in p})
def contest(data, steps, starts, say, bases=("copies", "copies + momentum", "all parts"), adds=((), ("route",), ("moves",), ("map",), ("map", "route"))):
    E = load("p4explore", "95_p4_explore.py"); jobs = [(t, b, x, s, steps) for t in data for b in bases for x in adds for s in starts]; got = {}; t0 = time.time()
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(data,)) as P:
        for i, (k, l, p) in enumerate(P.imap_unordered(game_job, jobs), 1):
            if k[:3] not in got or l.sum() < got[k[:3]][0].sum(): got[k[:3]] = (l, p)
            if i % 10 == 0 or i == len(jobs): print(f"  {i}/{len(jobs)} models; {(time.time() - t0) / 60:.0f} minutes", flush=True)
    M = E.M; sg = lambda v: 1 / (1 + np.exp(-np.asarray(v, float))); res = {}
    for t in data:
        va = data[t][1]; K = va["n_options"]; n = va["score"].sum(); ch = np.log(K) * n; old = {}; W = os.path.join(ROOT, "output", "p4", "explore", "weights")
        for kind, xs in (("ceiling", (16, 64)), ("network", E.BETAS)):
            q = [os.path.join(W, f"{t}_{kind}_{x}_{s}.pkl") for x in xs for s in (0, 1, 2)]; q = [pickle.load(open(f, "rb"))["of"][t]["L"].astype(float) for f in q if os.path.exists(f)]
            if q: old[kind] = min(q, key=lambda l: l.sum())
        top = min([v[0] for k, v in got.items() if k[0] == t] + list(old.values()), key=lambda l: l.sum()); say(f"\n{t}: {va['person'].max() + 1} validation people, {int(n)} choices, {K} options. Share: of what the best model here predicts above chance. z: against the same model without the new part, paired over people. WINS: z > 1.645 and a gain of at least a quarter of a percent of what can be predicted"); say(f"  {'':22s}{'loss':>8s}{'share':>8s}{'gain, z':>23s}   numbers")
        for b in bases:
            l0 = got[t, b, ()][0]
            for x in adds:
                l, p = got[t, b, x]; z = M.zscore(l0, l, va) if x else 0; win = bool(z > 1.645 and l0.sum() - l.sum() >= BAR * (ch - top.sum())); res[t, b, x] = (z, win); num = "; ".join([f"momentum pull {float(p['stay_pull']):+.2f}, speed {sg(p['stay_pace']):.2f}"] if "stay_pull" in p else []) + "".join(f"; {q} pull {p[q][0]:+.2f}, speed {sg(p[q][1]):.2f}" for q in ("route", "moves") if q in p); say(f"  {b + ''.join(' + ' + q for q in x):34s}{l.sum() / n:8.4f}{(ch - l.sum()) / (ch - top.sum()):8.1%}" + (f"{f'{l0.sum() - l.sum():+.1f}, {z:.1f}' + (' WINS' if win else ''):>23s}" if x else " " * 23) + "   " + num.strip("; "))
            z = M.zscore(got[t, b, ("map",)][0], got[t, b, ("map", "route")][0], va) if ("map", "route") in adds else 0; say(f"      routes on top of the map that everyone shares: z {z:.1f}")
        for k, l in old.items(): say(f"  {'job 12: our network, best price' if k == 'network' else 'job 12: the ceiling':34s}{l.sum() / n:8.4f}{(ch - l.sum()) / (ch - top.sum()):8.1%}")
        if not old: say("  (Job 12 has not finished this game: no network and no ceiling beside it yet)")
    return res
def made_up(n, rng, routes_, momentum, T=150):
    """Players of a four-option game with payoffs that drift: a value, and routes or momentum."""
    r = np.arange(n); mu = rng.normal(0, 1, (n, 4)); Q = np.zeros((n, 4)); M = np.zeros((n, 4, 4)); last = np.zeros((n, 4)); S = np.zeros(n); ch, y = np.zeros((n, T), np.int32), np.zeros((n, T))
    for t in range(T): z = 2 * Q + (2 * np.einsum("bk,bkj->bj", last, M) if routes_ else 0) + (2.5 * S[:, None] * last if momentum else 0); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), 3); o = mu[r, j] + .3 * rng.normal(size=n); ch[:, t], y[:, t] = j, o; Q[r, j] += .4 * (o - Q[r, j]); me = np.eye(4)[j]; w = (last.sum(1) > 0) & ((last * me).sum(1) < .5); M[w] += .3 * last[w][:, :, None] * (me[w][:, None] - M[w]); S += .25 * ((last * me).sum(1) - S) * (t > 0); last = me; mu = .98 * mu + .2 * rng.normal(size=mu.shape)
    one = np.ones((n, T), np.float32); reset = 0 * one; reset[:, 0] = 1; s = np.sqrt((y ** 2).mean()); return dict(choice=ch, gain=(np.maximum(y, 0) / s).astype(np.float32), loss=(np.maximum(-y, 0) / s).astype(np.float32), left=0 * one, reset=reset, score=one, seen=one, n_options=4, batch=64, person=r)
def check(say, sizes=(300, 100), steps=1500):
    say("Check on made-up players of a four-option game (no person's data)"); data = {}; rng = np.random.default_rng(104)
    for name, a, b in (("neither", False, False), ("momentum only", False, True), ("routes only", True, False)): data[name] = (made_up(sizes[0], rng, a, b), made_up(sizes[1], rng, a, b))
    r = contest(data, steps, (0,), say, ("copies", "copies + momentum")); z = lambda w, b: r[w, b, ("route",)]; a, b, c = z("routes only", "copies + momentum"), z("neither", "copies"), z("momentum only", "copies + momentum"); ok = a[1] and not b[1] and not c[1]; say(f"\n{'PASS' if ok else 'FAIL'}: route wins where the players have routes (z {a[0]:.1f}) and not where they do not (z {b[0]:.1f}, {c[0]:.1f})"); return ok
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); steps = int(os.environ.get("P4_STEPS", 3000)); say("Models with one setting for everyone, fitted to training people, judged on validation people. Test people were not read."); contest({t: (T.load(t, "train"), T.load(t, "validation")) for t in ("bahrami", "restless", "four-losses")}, steps, (0, 1, 2), say)
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; todo = dict(igt=igt, check=check, games=games)
    if what not in todo: sys.exit("Say igt, check or games.")
    os.makedirs(OUT, exist_ok=True); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4, exploration: routes, {what}, {time.strftime('%Y-%m-%d %H:%M')}"); ok = todo[what](say); open(os.path.join(OUT, f"{what}.txt"), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(OUT, ROOT)}/{what}.txt"); sys.exit(ok is False)
if __name__ == "__main__": main()
