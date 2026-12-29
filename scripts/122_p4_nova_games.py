#!/usr/bin/env python3
"""Paper 4, exploration: what must change in NOVA before it plays games without losses? Written December 28, 2026, before the registration.

The plan has an exam in games that nobody here has opened, one of them the game of Eckstein et al. (2026, doi 10.1038/s41562-025-02324-0): four options, payoffs that drift, points from 1 to 100, no losses.
NOVA was made for the IGT, where cards win or lose. In a game without losses every outcome is a win: the win frequency only counts, and the learning rate after a loss is never used. This script is a rehearsal
with games that we have: Bahrami's and the restless game (the same kind as theirs) and the four-armed game with losses. Training people to fit, validation people to judge. Test people, the IGT and the data
of Eckstein et al. are not read.
  NOVA here   the equations of paper 2, one setting for everyone or six kinds of player (as our standard models). Always needed: a number that says what a point is worth, because points are not dollars
  reference   none     as it is: an outcome counts from 0
              fixed    an outcome counts from one level, a new number: above it is a win, below it a loss
              moving   the level starts there and moves toward every outcome; one more number: its speed
  parts       momentum, then routes (the candidates of H7), on top of each reference
  more        on top of the best reference with both parts: surprise (the learning rate grows with the size of the surprise) and others (options not chosen learn from the outcome too, the other way)
  rival       the best written rule of Eckstein et al.: a value for each option with a learning rate and an offset, forgetting toward a start value, a pull to the last choice, noise. Six numbers
Beside them: our standard model, our written rule and our network, from the frozen files.
Fixed before the run (six kinds of player, validation people)
  1  the reference to use: the one with the lowest loss over Bahrami's and the restless game together, both parts in. NOVA NEEDS A REFERENCE if that version beats NOVA without one, z > 1.645, in both games
  2  a part (momentum, routes, surprise, others) is KEPT if it wins with z > 1.645 in both drifting games
  3  NOVA IS READY for the exam if the version with the reference and the kept parts beats the rival with z > 1.645 in both drifting games, and keeps at least 90% of what our network predicts there
     If it only beats the rival, it is half ready, and the paper may promise only that
Described: the models play alone and the same things are counted as in script 121; and who are the people that go through all four options again and again?

  ~/.venvs/p4/bin/python scripts/122_p4_nova_games.py check      # made-up players: is this NOVA, are the parts off when they should be, is each model found again?
  ~/.venvs/p4/bin/python scripts/122_p4_nova_games.py games      # the three games. If it stops, run it again: finished models are kept
Writes output/p4/nova_games/. Needs scripts 86, 93, 94, 95, 104, 109, 113 and 121 and the frozen files of job 23.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "nova_games" if QUICK == 1 else "nova_games_quick"); FROZEN = os.path.join(ROOT, "output", "p4", "frozen", "weights")
CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); st = lambda n: max(20, int(n * QUICK)); Z95 = 1.645; get = lambda f: pickle.load(open(f, "rb"))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
W = load("p4tracks", "121_p4_tracks.py"); E, H, O = W.E, W.H, W.O; M, R = E.M, O.R; jax, jnp, digits = E.jax, E.jnp, W.digits; sg, J = jax.nn.sigmoid, jnp.array; GAMES = ("bahrami", "restless", "four-losses"); DRIFT = GAMES[:2]; F = {}

# ------------------------------------------------------------------ NOVA for K options
def hard(x, soft, value): return soft + jax.lax.stop_gradient(value - soft)          # the exact step in the predictions, a smooth one for finding the level
def nova_run(p, d, K):
    """p holds NOVA's eight numbers and the worth of a point; a reference, momentum, route, surprise and others only if they are in p."""
    B = d["choice"].shape[0]; f = lambda k: jnp.moveaxis(d[k], 0, 1); win, lose, keep, rho, al, worth = sg(p["win"]), sg(p["lose"]), sg(p["trace"]), sg(p["rho"]), 2 * sg(p["alpha"]), jnp.exp(p["worth"]); z = jnp.zeros((B, K))
    def go(s, t):
        ev, ef, ps, last, level, stays = s; ch, gain, loss, reset, seen = t; r = reset[:, None] > 0; ev, ef, ps, last = (jnp.where(r, a, b) for a, b in ((p["q0"], ev), (0., ef), (0., ps), (0., last))); level = jnp.where(reset > 0, p.get("level", 0.), level); stays = jnp.where(reset > 0, 0., stays)
        score = ev + p["bf"] * ef + p["bp"] * ps + (p["stay_pull"] * stays[:, None] * last if "stay_pull" in p else 0.)
        me = jax.nn.one_hot(ch, K); x = gain - loss - level; good = hard(x, sg(x / .1), (x >= 0) * 1.); s_ = hard(x, jnp.tanh(x / .2), jnp.sign(x)); u = worth * s_ * (jnp.abs(x) + 1e-6) ** al; a = good * win + (1 - good) * lose; other = good * lose + (1 - good) * win; miss = u - (ev * me).sum(-1)
        if "surprise" in p: a = sg(jnp.log(a / (1 - a)) + p["surprise"] * (jnp.abs(miss) / worth - .5))
        ev1 = jnp.where(me > 0, ev + a[:, None] * miss[:, None], rho * ev - (p["others"] * other * u / (K - 1))[:, None] if "others" in p else rho * ev); ef1 = jnp.where(me > 0, ef + a[:, None] * (s_[:, None] - ef), ef + other[:, None] * (-s_[:, None] / (K - 1) - ef)); ps1 = keep * jnp.where(me > 0, 1., ps)
        level1 = level + sg(p["level_pace"]) * (gain - loss - level) if "level_pace" in p else level; stayed = (me * last).sum(-1); stays1 = jnp.where(last.sum(-1) > 0, stays + sg(p["stay_pace"]) * (stayed - stays), stays) if "stay_pace" in p else stays; on = seen > 0; o2 = on[:, None]
        return (jnp.where(o2, ev1, ev), jnp.where(o2, ef1, ef), jnp.where(o2, ps1, ps), jnp.where(o2, me, last), jnp.where(on, level1, level), jnp.where(on, stays1, stays)), score
    lp = jnp.moveaxis(jax.lax.scan(go, (z + p["q0"], z, z, z, jnp.zeros(B), jnp.zeros(B)), tuple(f(k) for k in ("choice", "gain", "loss", "reset", "seen")))[1], 0, 1)
    if "route" in p: lp = lp + p["route"][0] * R.feats(d, K, sg(p["route"][1]), .3)[0]
    return jax.nn.log_softmax(lp)
def best_run(p, d, K):
    """The best written rule of Eckstein et al. (their equations 2 to 5)."""
    B = d["choice"].shape[0]; f = lambda k: jnp.moveaxis(d[k], 0, 1); a, forget = sg(p["a"]), sg(p["forget"])
    def go(s, t):
        q, last = s; ch, gain, loss, reset, seen = t; r = reset[:, None] > 0; q, last = jnp.where(r, p["q0"], q), jnp.where(r, 0., last); score = jnp.exp(p["b"]) * (q + p["stay"] * last); me = jax.nn.one_hot(ch, K); q1 = q + me * (a * ((gain - loss)[:, None] - q) + p["offset"]); q1 = (1 - forget) * q1 + forget * p["q0"]; on = seen[:, None] > 0
        return (jnp.where(on, q1, q), jnp.where(on, me, last)), score
    return jax.nn.log_softmax(jnp.moveaxis(jax.lax.scan(go, (jnp.zeros((B, K)) + p["q0"], jnp.zeros((B, K))), tuple(f(k) for k in ("choice", "gain", "loss", "reset", "seen")))[1], 0, 1))
def best_start(k): return dict(a=J(0.), forget=J(-2.), q0=J(.8), b=J(1.5), stay=J(.1), offset=J(0.))
REF = {"none": {}, "fixed": dict(level=1.), "moving": dict(level=1., level_pace=-1.5)}; ADD = {"momentum": dict(stay_pull=.5, stay_pace=-1.4), "routes": dict(route=[.5, -1.]), "surprise": dict(surprise=0.), "others": dict(others=0.)}
def nova_start(ref, parts): s = dict(win=-.4, lose=-1.1, trace=.45, rho=2.5, alpha=-.5, q0=1., bf=.5, bp=0., worth=1., **REF[ref]); [s.update(ADD[x]) for x in parts]; return lambda k: {a: J(b) for a, b in s.items()}
def model(name):
    """'rival', or 'reference/part+part'; six kinds of player with ', six' at the end."""
    base = name.replace(", six", ""); v = (best_run, best_start) if base == "rival" else (nova_run, nova_start(base.split("/")[0], [x for x in base.split("/")[1].split("+") if x])); return H.kinds(*v) if name.endswith(", six") else v
def fit(name, tr, va, start, steps): g, s = model(name); return M.fit(g, lambda k: H.shaken(s(jax.random.fold_in(k, start)), jax.random.fold_in(k, 7 + start)), tr, va, steps, .02, 1)[1]          # as script 95 fits the standard models

# ------------------------------------------------------------------ the games
def ready(data): F.update(data)
def path(j): return os.path.join(OUT, "models", "_".join(map(str, j)).replace("/", "-").replace(", ", "-").replace("+", "-") + ".pkl")
def job(j):
    if not os.path.exists(path(j)): t, name, start = j; digits(False); tr, va = F[t]; t0 = time.time(); p = fit(name, tr, va, start, st(3000)); L = M.losses(model(name)[0], p, va); jax.clear_caches(); pickle.dump(dict(p=E.host(p), L=np.asarray(L, float), minutes=(time.time() - t0) / 60), open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j))
    return j
def play_job(a):
    t, name, b, pay = a; f = path((t, name, "plays", b))
    if not os.path.exists(f): digits(False); p = min((get(path((t, name, s))) for s in range(3)), key=lambda r: r["L"].sum())["p"]; m = max(1, (200 if QUICK < 1 else 1900) // len(pay) // 4); s = W.play(model(name)[0], p, np.repeat(pay, m, 0), 122 + b); pickle.dump(s.astype(np.int8), open(f, "wb")); jax.clear_caches()
    return t, name, b
def cyclers(T, t, say):
    """Who goes round? Training and validation people of a drifting game together."""
    rows, orders = [], []
    for g in ("train", "validation"):
        d = T.load(t, g)
        for c, on in zip(d["choice"], d["seen"] > 0):
            c = c[on]; w = np.lib.stride_tricks.sliding_window_view(c, 4); ring = np.array([len(set(x.tolist())) == 4 for x in w]); step = np.diff(w[ring], axis=1) % 4; third = len(ring) // 3; rows.append([ring.mean() * 100, ring[:third].mean() * 100, ring[-third:].mean() * 100, np.mean(np.diff(c) == 0)]); orders += [bool((x == x[0]).all() and x[0] in (1, 3)) for x in step]
    x = np.array(rows); r = np.sort(x[:, 0])[::-1]; say(f"  {t}: {len(x)} people. Cycles in 100 choices: mean {r.mean():.1f}, median {np.median(r):.1f}. The tenth of the people who cycle most make {r[:max(1, len(r) // 10)].sum() / r.sum():.0%} of all cycles; {np.mean(r > 9.375):.0%} of the people cycle more than random choices would (9.4), {np.mean(r > 30):.0%} more than 30")
    say(f"    first third of the game {x[:, 1].mean():.1f}, last third {x[:, 2].mean():.1f}; {np.mean(orders):.0%} of the cycles go round the screen in order, 1 2 3 4 or back (random: 33%)")
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in GAMES}; D = {t: data[t][1] for t in GAMES}; n = {t: D[t]["score"].sum() for t in GAMES}; os.makedirs(os.path.join(OUT, "models"), exist_ok=True); t0 = time.time(); six = lambda x: x + ", six"
    steps_ = ["", "momentum", "momentum+routes"]; first = [f"{r}/{q}" for r in REF for q in steps_] + ["rival"]; low = lambda t, k: min((get(path((t, k, s))) for s in range(3)), key=lambda r: r["L"].sum()); L = lambda t, k: low(t, k)["L"]
    with mp.get_context("spawn").Pool(min(CORES, 200), initializer=ready, initargs=(data,)) as P:
        def go(names):
            jobs = [(t, k, s) for k in names for t in GAMES for s in range(3)]
            for i, j in enumerate(P.imap_unordered(job, jobs, 1), 1): (i % 10 == 0 or i == len(jobs)) and print(f"  {i}/{len(jobs)} models; {(time.time() - t0) / 60:.0f} minutes", flush=True)
        go([six(k) for k in first] + first); ref = min(REF, key=lambda r: sum(L(t, six(f"{r}/momentum+routes")).sum() / n[t] for t in DRIFT)); top = f"{ref}/momentum+routes"; more = [top + "+" + x for x in ("surprise", "others", "surprise+others")]; go([six(k) for k in more] + more)
        z = lambda t, worse, better: M.zscore(L(t, worse), L(t, better), D[t]); both = lambda worse, better: all(z(t, worse, better) > Z95 for t in DRIFT); kept = [x for x, a, b in (("momentum", f"{ref}/", f"{ref}/momentum"), ("routes", f"{ref}/momentum", top), ("surprise", top, top + "+surprise"), ("others", top, top + "+others")) if both(six(a), six(b))]
        final = f"{ref}/" + "+".join(kept); final not in first + more and go([six(final), final]); pay = {t: W.payoffs(T, t, D[t]) for t in DRIFT}; tunes = list(dict.fromkeys([six("none/"), six(final), six("rival")])); [None for _ in P.imap_unordered(play_job, [(t, k, b, pay[t]) for t in DRIFT for k in tunes for b in range(4)], 1)]
    old = {}
    for t in GAMES: digits(False); s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); a = M.losses(H.MODELS[s["name"]][0], s["p"], D[t]).astype(float); net = np.mean([E.net_losses(get(f)["p"], D[t])[0] for f in sorted(W.glob.glob(os.path.join(FROZEN, f"{t}_network_*.pkl")))], 0).astype(float); digits(True); r = get(os.path.join(FROZEN, f"{t}_rules.pkl"))["p"]; old[t] = dict(std=a, net=net, three=np.asarray(M.losses(W.X.runner(3), r["three"], D[t]), float)); jax.clear_caches()
    chance = {t: np.log(D[t]["n_options"]) * n[t] for t in GAMES}; keeps = lambda t, l: (chance[t] - l.sum()) / (chance[t] - old[t]["net"].sum()); pretty = lambda k: "the rival: best rule of Eckstein et al." if k == "rival" else "NOVA as it is" if k == "none/" else "NOVA, " + ("no" if k.startswith("none") else k.split("/")[0]) + " reference" + "".join(" + " + x for x in k.split("/")[1].split("+") if x); row = lambda name, f, S=GAMES: say(f"  {name:62s}" + "".join(f"{f(t):>20s}" for t in S))
    say(f"Paper 4: NOVA in games without losses, a rehearsal. {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read."); say("\nLoss per choice (lower is better), and the share of what our network predicts above chance"); row("", str)
    for title, f in (("six kinds of player", six), ("one setting for everyone (described)", lambda k: k)): say(title); [row(pretty(k), lambda t: f"{L(t, f(k)).sum() / n[t]:.4f}  {keeps(t, L(t, f(k))):.1%}") for k in first + more + ([final] if final not in first + more else [])]
    say("from the frozen files"); [row(name, lambda t: f"{old[t][k].sum() / n[t]:.4f}  {keeps(t, old[t][k]):.1%}") for name, k in (("our standard model, six kinds", "std"), ("our written rule, three kinds", "three"), ("our network", "net"))]
    zr = lambda name, a, b: row(name, lambda t: f"{z(t, six(a), six(b)):+.1f}"); say("\n1. THE REFERENCE. z, six kinds (above 0: the change helps)"); row("", str); [zr(f"{r} against none, no parts", "none/", f"{r}/") for r in ("fixed", "moving")]; [zr(f"{r} against none, with momentum and routes", "none/momentum+routes", f"{r}/momentum+routes") for r in ("fixed", "moving")]; needs = ref != "none" and both(six("none/momentum+routes"), six(top)); say(f"  lowest loss over the two drifting games: {ref}. NOVA {'NEEDS A REFERENCE' if needs else 'does not need a reference'}")
    say("\n2. THE PARTS, on top of that reference. z, six kinds"); row("", str); zr("momentum", f"{ref}/", f"{ref}/momentum"); zr("routes", f"{ref}/momentum", top); zr("surprise", top, top + "+surprise"); zr("others", top, top + "+others"); say(f"  KEPT: {', '.join(kept) if kept else 'none'}")
    say(f"\n3. READY? {pretty(final)}, six kinds"); row("", str); row("against the rival with six kinds, z", lambda t: f"{z(t, six('rival'), six(final)):+.1f}"); row("against our standard model, z", lambda t: f"{M.zscore(old[t]['std'], L(t, six(final)), D[t]):+.1f}"); row("our written rule (three kinds) against it, z", lambda t: f"{M.zscore(L(t, six(final)), old[t]['three'], D[t]):+.1f}"); row("our written rule (three kinds) against the rival, z", lambda t: f"{M.zscore(L(t, six('rival')), old[t]['three'], D[t]):+.1f}"); row("keeps", lambda t: f"{keeps(t, L(t, six(final))):.1%}")
    beats, enough = both(six("rival"), six(final)), all(keeps(t, L(t, six(final))) >= .9 for t in DRIFT); say(f"  NOVA IS {'READY' if beats and enough else 'HALF READY: it beats the rival, but keeps less than 90%' if beats else 'NOT READY'}")
    say("\n4. PLAYING ALONE (described; people and the counts as in script 121)"); say(f"  {'':62s}{'repeats':>12s}{'cycles':>12s}{'packing':>12s}")
    for t in DRIFT: say(t); real = W.table([c[on > 0] for c, on in zip(D[t]["choice"], D[t]["seen"])]); say(f"  {'people':62s}" + "".join(f"{x:>12.2f}" for x in np.nanmean(real, 0)[:3])); [say(f"  {pretty(k.replace(', six', '')):62s}" + "".join(f"{x:>12.2f}" for x in np.nanmean(np.concatenate([W.table(get(path((t, k, 'plays', b)))) for b in range(4)]), 0)[:3])) for k in tunes]
    say("\n5. WHO GOES ROUND? (described)"); [cyclers(T, t, say) for t in DRIFT]
    say("\nNumbers of the final NOVA, one setting for everyone"); row("", str); P_ = {t: low(t, final)["p"] for t in GAMES}; s_ = lambda v: 1 / (1 + np.exp(-float(v))); size = {t: D[t]["size"] for t in GAMES}
    for name, f in (("learning rate above the reference", lambda p, t: f"{s_(p['win']):.2f}"), ("learning rate below the reference", lambda p, t: f"{s_(p['lose']):.2f}"), ("outcome curvature", lambda p, t: f"{2 * s_(p['alpha']):.2f}"), ("weight of the win frequency", lambda p, t: f"{float(p['bf']):+.2f}"), ("perseverance", lambda p, t: f"{float(p['bp']):+.2f}"), ("share kept of a value not chosen", lambda p, t: f"{s_(p['rho']):.2f}"), ("reference at the start, in points", lambda p, t: f"{float(p['level']) * size[t]:.0f}" if "level" in p else "-"), ("speed of the reference", lambda p, t: f"{s_(p['level_pace']):.2f}" if "level_pace" in p else "-"), ("momentum: pull", lambda p, t: f"{float(p['stay_pull']):+.2f}" if "stay_pull" in p else "-"), ("routes: pull", lambda p, t: f"{float(p['route'][0]):+.2f}" if "route" in p else "-")): row(name, lambda t: f(P_[t], t))

# ------------------------------------------------------------------ made-up players
def drift(people, rng, T=150, K=4):
    mu = rng.uniform(20, 80, (people, K)); pay = np.zeros((people, T, K), np.float32)
    for t in range(T): pay[:, t] = np.clip(np.round(mu + rng.normal(0, 4, mu.shape)), 1, 100) / 55; mu = np.clip(.9836 * mu + .82 + rng.normal(0, 2.8, mu.shape), 1, 100)
    return pay
def pack(ch, pay): n, T, K = pay.shape; f = lambda x: np.asarray(x, np.float32); r = np.zeros((n, T)); r[:, 0] = 1; g = np.take_along_axis(pay, ch[..., None].astype(int), -1)[..., 0]; return dict(choice=ch.astype(np.int32), gain=f(g), loss=f(0 * g), left=f(0 * g), reset=f(r), score=f(1 + 0 * g), seen=f(1 + 0 * g), n_options=K, batch=64, person=np.arange(n))
TRUE = {"none/": dict(bp=-1., bf=1., worth=1.3), "moving/": dict(level=.9, level_pace=-1., bf=1.5, bp=.5, win=.5, lose=-1.), "moving/momentum+routes": dict(level=.9, level_pace=-1., stay_pull=2.5, route=[2.5, -1.]), "rival": dict(a=.5, forget=-2.5, b=1.6, stay=.25)}
def plain_nova(p, ch, x, K=4):
    """NOVA in plain Python, from the equations of paper 2, for one player."""
    s = lambda v: 1 / (1 + np.exp(-v)); ev, ef, ps = [p["q0"]] * K, [0.] * K, [0.] * K; out = []
    for c, y in zip(ch, x):
        v = np.array([ev[j] + p["bf"] * ef[j] + p["bp"] * ps[j] for j in range(K)]); out.append(v - np.log(np.exp(v).sum())); g = np.sign(y); u = np.exp(p["worth"]) * g * abs(y) ** (2 * s(p["alpha"])); a, o = (s(p["win"]), s(p["lose"])) if y >= 0 else (s(p["lose"]), s(p["win"]))
        for j in range(K): ev[j], ef[j], ps[j] = (ev[j] + a * (u - ev[j]), ef[j] + a * (g - ef[j]), s(p["trace"])) if j == c else (s(p["rho"]) * ev[j], ef[j] + o * (-g / (K - 1) - ef[j]), s(p["trace"]) * ps[j])
    return np.array(out)
def check_job(a):
    who, name, steps = a; digits(False); g, s = model(who); p = {**s(None), **{k: J(v) for k, v in TRUE[who].items()}}; sets = []
    for i, n in enumerate((300, 100, 300)): pay = drift(n, np.random.default_rng([122, i, list(TRUE).index(who)])); sets.append(pack(W.play(g, p, pay, 5 + i), pay))
    tr, va, te = sets; q = min((fit(name, tr, va, s_, steps) for s_ in (0, 1)), key=lambda q: M.losses(model(name)[0], q, va).sum()); L, true = (np.asarray(M.losses(f, x, te), float) for f, x in ((model(name)[0], q), (g, p))); jax.clear_caches(); return who, name, L, true
def check(say):
    good = True; rng = np.random.default_rng(122); digits(True)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    ch = rng.integers(0, 4, (5, 60)); x = rng.normal(0, 1, (5, 60)); x[:, ::7] = 0; d = dict(W.empty(5, 60), choice=jnp.asarray(ch, jnp.int32), gain=jnp.asarray(np.maximum(x, 0)), loss=jnp.asarray(np.maximum(-x, 0))); p = {k: float(v) for k, v in nova_start("none", [])(None).items()}; p["bp"] = -.7; q = {k: J(v) for k, v in p.items()}; a = np.asarray(nova_run(q, d, 4)); b = np.stack([plain_nova(p, c, y) for c, y in zip(ch, x)]); line(np.abs(a - b).max() < 1e-4, f"without a reference this is NOVA: it differs from the equations in plain Python by at most {np.abs(a - b).max():.0e}")
    for k, off in (("level", 0.), ("momentum", dict(stay_pull=J(0.), stay_pace=J(-1.))), ("routes", dict(route=J([0., -1.]))), ("surprise", 0.), ("others", 0.)): v = off if isinstance(off, dict) else {k: J(off)}; e = np.abs(np.asarray(nova_run({**q, **v}, d, 4)) - a).max(); w = {**v, **({"level": J(.3)} if k == "level" else {"stay_pull": J(1.)} if k == "momentum" else {"route": J([1., -1.])} if k == "routes" else {k: J(.7)})}; m = np.abs(np.asarray(nova_run({**q, **w}, d, 4)) - a).max(); line(e < 1e-5 and m > 1e-3, f"{k}: switched off it changes nothing ({e:.0e}); switched on it does ({m:.2f})")
    jobs = [(w, m, st(2000)) for w, m in (("none/", "none/"), ("none/", "moving/"), ("moving/", "none/"), ("moving/", "moving/"), ("moving/", "rival"), ("moving/momentum+routes", "moving/"), ("moving/momentum+routes", "moving/momentum+routes"), ("rival", "rival"), ("rival", "none/"))]; got = {}
    with mp.get_context("spawn").Pool(min(CORES, len(jobs))) as P:
        for w, m, L, true in P.imap_unordered(check_job, jobs, 1): got[w, m] = L; got[w] = true; print(f"  {w}: {m}", flush=True)
    find = lambda w, m: (np.log(4) * got[w].size - got[w, m].sum()) / (np.log(4) * got[w].size - got[w].sum()); z = lambda w, worse, better: M.zscore(got[w, worse], got[w, better], dict(person=np.arange(300)))
    for w in TRUE: line(find(w, w) >= .97, f"players who follow '{w}': the same model finds {find(w, w):.1%} of what can be predicted (at least 97%)")
    line(z("moving/", "none/", "moving/") > Z95, f"players with a moving reference: the model with one beats NOVA as it is, z = {z('moving/', 'none/', 'moving/'):.1f}"); line(z("none/", "none/", "moving/") < Z95, f"players without one: the reference does not win, z = {z('none/', 'none/', 'moving/'):.1f}"); line(z("moving/momentum+routes", "moving/", "moving/momentum+routes") > Z95, f"players with momentum and routes: the parts win, z = {z('moving/momentum+routes', 'moving/', 'moving/momentum+routes'):.1f}"); line(z("moving/", "rival", "moving/") > Z95 and z("rival", "none/", "rival") > Z95, f"NOVA and the rival can be told apart: z = {z('moving/', 'rival', 'moving/'):.1f} for players who follow NOVA, {z('rival', 'none/', 'rival'):.1f} for players who follow the rival")
    say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
