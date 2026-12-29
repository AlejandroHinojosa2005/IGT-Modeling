#!/usr/bin/env python3
"""Paper 5, study 1: a DRAFT of the tests, tried on made-up people only. Written December 29, 2026. Nothing here reads a data file, and nothing is registered.

Study 1 asks how people differ. Before it is registered we must know: do the tests find what is there, do they stay quiet when nothing is there, and how small an effect can they see?
What changed against the plan
  a person's code   The plan spoke of a code in paper 4's network. That network has no numbers for single people. Here a person's code is the person's own settings in the rule: the same equations for everybody, each
                    person with their own numbers, drawn from one group (group mean and spread are learned from training people). The rule here is NOVA with a moving level and momentum, 13 numbers, as a stand-in for
                    the law that paper 4 freezes
  H1                The plan compared a full network with the rule. But a network also knows what the rule lacks for EVERYBODY, so it could win although people differ only in their settings. Now both sides get the same
                    shared fix, a small network that may repair the rule for everybody. One side also gets 3 free numbers for each person, read from the first half of that person's choices. The shared fix sees only the
                    last three choices: in the first draft it saw all of them, worked out by itself who was playing, and hid the differences that the test looks for
  H2                The plan used a person's settings from session 1 as they are. In made-up players this lost against the group even when half of the trait lasted, because people drift back toward the group (at a true
                    stability of .5 the two are about even by arithmetic). Now the settings are first drawn toward the group: settings = group + k (own - group). One number k, from 0 (only the group) to 1, chosen on other people
The tests
  H1  Settings or rules?   Second half of the choices. (rule with own settings + shared correction) against (the same + 3 free numbers per person). People differ only in settings if the gain from the free numbers is below
                           .01 nats per choice (upper limit of a one-sided 95% interval over people)
  H2  Does it last?        Session 2 choices, predicted with the person's settings from session 1, drawn toward the group by k, against the group alone. z over people > 1.645
  H3  Anxiety              Do the 13 settings, added to age and gender, predict a score in people left out (ridge, 10 folds, permutation test)?
  H5  Momentum and         One correlation, corrected for the reliability of both measures. "Not one trait" if the upper limit of a one-sided 95% interval is below .5; the limit comes from drawing people again and
      explore-exploit      working out the whole corrected value each time
What must hold before we register (fixed before the run)
  1  H1: when people differ only in settings, the claim holds in at least 80% of the made-up studies, also when the rule lacks a part that everybody uses; when 30% of the people play by another rule, it holds in at most 5%
  2  H2: with no lasting trait, z > 1.645 in at most about 5% of the studies; and we learn from which stability on the test finds it in 80%
  3  H3 and H5: the power, and for H5 how often the upper limit lies above the true value (should be 95%)
If a test fails here, it is changed before any real data are read. All worlds are assumptions: how much real people differ is not known yet, so real power can be lower.

  ~/.venvs/p4/bin/python scripts/130_p5_study1_draft.py plain       # H3 and H5, plain numbers, some minutes
  ~/.venvs/p4/bin/python scripts/130_p5_study1_draft.py people      # H1 and H2, made-up players. If it stops, run it again: finished studies are kept
Writes output/p5/study1_draft/. Needs scripts 86, 93, 94, 95, 104, 109, 113, 121 and 122 (for NOVA's equations only).
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P5_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p5", "study1_draft" if QUICK == 1 else "study1_draft_quick")
CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); Z95 = 1.645; some = lambda n, low=1: max(low, int(round(n * QUICK)))

# ================================================================== H3 and H5: plain numbers
def ridge_r2(X, y, folds, cost):
    """Share of the variance of y that is predicted in people left out."""
    left = np.zeros(len(y))
    for f in range(folds.max() + 1): a = folds != f; m, s, c = X[a].mean(0), X[a].std(0) + 1e-9, y[a].mean(); Z = (X[a] - m) / s; left[~a] = c + (X[~a] - m) / s @ np.linalg.solve(Z.T @ Z + cost * np.eye(X.shape[1]), Z.T @ (y[a] - c))
    return 1 - ((y - left) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def h3_power(gain, n, p, reps, perms, rng, where="one", cost=100.):
    """gain: the share of the score's variance that the settings truly carry. where: in one setting, or spread over all."""
    hit, seen = 0, []
    for _ in range(reps):
        S, A = rng.normal(size=(n, p)), np.c_[rng.normal(size=n), rng.random(n) < .5]; w = np.eye(p)[0] if where == "one" else np.ones(p) / np.sqrt(p); y = np.sqrt(gain) * S @ w + np.sqrt(.03) * A[:, 0] + rng.normal(size=n) * np.sqrt(1 - gain - .03); folds = rng.permutation(n) % 10
        base = ridge_r2(A, y, folds, cost); got = ridge_r2(np.c_[A, S], y, folds, cost) - base; null = [ridge_r2(np.c_[A, S[rng.permutation(n)]], y, folds, cost) - base for _ in range(perms)]; hit += (1 + sum(x >= got for x in null)) / (perms + 1) <= .05; seen.append(got)
    return hit / reps, float(np.mean(seen))
def corrected(m, r1, r2): c = lambda a, b: np.corrcoef(a, b)[0, 1]; return c(m[:, 0], m[:, 1]) / np.sqrt(np.maximum(c(r1[:, 0], r1[:, 1]), .05) * np.maximum(c(r2[:, 0], r2[:, 1]), .05))
def h5(true, rel, n, reps, draws, rng):
    """Two traits with a true correlation; each measured twice with the given reliability. How often is the claim 'below .5' made, and how often does the upper limit cover the truth?"""
    below, cover, some_r = 0, 0, 0
    for _ in range(reps):
        t = rng.multivariate_normal([0, 0], [[1, true], [true, 1]], n); e = lambda k: np.sqrt(rel[k]) * t[:, [k]] + np.sqrt(1 - rel[k]) * rng.normal(size=(n, 2)); a, b = e(0), e(1)
        i = rng.integers(0, n, (draws, n)); v = np.array([corrected(np.c_[a[j, 1], b[j, 1]], a[j], b[j]) for j in i]); up = np.quantile(v, .95); below += up < .5; cover += up >= true; r = np.corrcoef(a[:, 1], b[:, 1])[0, 1]; some_r += np.arctanh(r) * np.sqrt(n - 3) > Z95
    return below / reps, cover / reps, some_r / reps
def plain_job(a): kind, *x, seed = a; rng = np.random.default_rng([130, seed]); return a, (h3_power(*x[:3], x[3], x[4], rng, x[5]) if kind == "h3" else h5(x[0], x[1], x[2], x[3], x[4], rng))
def plain(say):
    reps, perms, draws, parts = some(400, 24), some(200, 19), some(1000, 200), 8; n1 = max(1, reps // parts); gains = (0., .01, .02, .03, .05); trues, rels = (0., .2, .3, .5), ((.6, .6), (.7, .6), (.5, .4))
    jobs = [("h3", g, 985, 13, n1, perms, w, 1000 * i + s) for i, (g, w) in enumerate([(g, w) for w in ("one", "all") for g in gains if not (w == "all" and g == 0)]) for s in range(parts)] + [("h5", t, r, 175, n1, draws, 50000 + 1000 * i + s) for i, (t, r) in enumerate([(t, r) for r in rels for t in trues]) for s in range(parts)]
    with mp.get_context("spawn").Pool(CORES) as P: got = dict(P.imap_unordered(plain_job, jobs, 1))
    mean = lambda pick: np.mean([v for k, v in got.items() if pick(k)], 0); say(f"Paper 5, study 1, draft of the tests: H3 and H5, made-up numbers. {'QUICK TEST. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}")
    say(f"\nH3: 985 people, 13 settings beside age and gender; {n1 * parts} made-up studies each, {perms} shuffles\n  {'true share of the score in the settings':42s}{'found (p <= .05)':>18s}{'gain seen in people left out':>32s}")
    for w in ("one", "all"):
        for g in gains:
            if w == "all" and g == 0: continue
            m = mean(lambda k: k[0] == "h3" and k[1] == g and k[6] == w); say(f"  {g:.0%} (r = {np.sqrt(g):.2f}), {'in one setting' if w == 'one' else 'spread over all 13':20s}{m[0]:>22.0%}{m[1]:>32.2%}")
    say(f"\nH5: 175 people, {n1 * parts} made-up studies each, {draws} draws of people\n  {'reliabilities':16s}{'true correlation':>18s}{'claim: below .5':>18s}{'limit covers truth':>20s}{'claim: r above 0':>19s}")
    for r in rels:
        for t in trues: m = mean(lambda k: k[0] == "h5" and k[1] == t and k[2] == r); say(f"  {r[0]:.1f} and {r[1]:.1f}{'':7s}{t:>17.1f}{m[0]:>18.0%}{m[1]:>20.0%}{m[2]:>19.0%}")
    return True

# ================================================================== H1 and H2: made-up players
def tools():
    global jax, jnp, V, W, KEYS, MU
    import importlib.util
    def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
    V = load("p4novagames", "122_p4_nova_games.py"); W, jax, jnp = V.W, V.jax, V.jnp; s = {k: float(v) for k, v in V.nova_start("moving", ["momentum"])(None).items()}; s.update(dict(level=.9, level_pace=-1., bf=.8, bp=-.3, win=.3, lose=-.8, worth=1.2, stay_pull=1.5)); KEYS = tuple(sorted(s)); MU = np.array([s[k] for k in KEYS], np.float32)
def one_person(q, d, K): return V.nova_run({k: q[i] for i, k in enumerate(KEYS)}, {k: v[None] for k, v in d.items()}, K)[0]
def each(Q, d, K): return jax.vmap(lambda q, x: one_person(q, x, K))(Q, {k: d[k] for k in ("choice", "gain", "loss", "reset", "seen")})
def cycler(Q, d, K):
    """Another rule, which no setting of NOVA can imitate: go around the options in a circle, and stay when the last outcome was high."""
    me = jax.nn.one_hot(d["choice"], K); y = d["gain"] - d["loss"]; nxt = jnp.roll(me, 1, -1); s = 2.2 * nxt + (3.5 * (y - .9))[..., None] * me; return jax.nn.log_softmax(jnp.concatenate([jnp.zeros_like(s[:, :1]), s[:, :-1]], 1))
def lacking(Q, d, K):
    """Everybody has their own settings and, on top, a pull to the next option in the circle. NOVA lacks this part for everybody alike."""
    nxt = jnp.roll(jax.nn.one_hot(d["choice"], K), 1, -1); return jax.nn.log_softmax(each(Q, d, K) + 1.2 * jnp.concatenate([jnp.zeros_like(nxt[:, :1]), nxt[:, :-1]], 1))
def world(n, T, rng, seed, Q=None, sd=.6, other=0., lacks=False):
    Q = MU + sd * rng.normal(size=(n, len(MU))).astype(np.float32) if Q is None else Q; pay = V.drift(n, rng, T); ch = W.play(lacking if lacks else each, jnp.asarray(Q), pay, seed); k = int(round(other * n))
    if k: ch = np.asarray(ch).copy(); ch[:k] = W.play(cycler, jnp.zeros(1), pay[:k], seed + 1)
    return {a: b for a, b in V.pack(ch, pay).items() if isinstance(b, np.ndarray) and a != "person"}, Q
J = lambda d: {k: jnp.asarray(v) for k, v in d.items()}
def picked(lp, d): return jnp.take_along_axis(lp, d["choice"][..., None], -1)[..., 0]
def settings(d, upto, steps, group=None, seed=0, lr=.03):
    """Every person's settings (mean and spread of the belief about them) from the first `upto` choices. The group's mean and spread are learned too, unless they are given (new people)."""
    n, p, d = len(d["choice"]), len(MU), J(d); use = jnp.arange(d["choice"].shape[1]) < upto; q = dict(m=jnp.tile(jnp.asarray(MU * 0 + (MU if group is None else group[0])), (n, 1)), s=jnp.full((n, p), -1.)); g = dict(mu=jnp.asarray(MU) + .3, sd=jnp.full(p, -.7)) if group is None else dict(mu=jnp.asarray(group[0]), sd=jnp.log(jnp.asarray(group[1])))
    def loss(q, g, key):
        x = q["m"] + jnp.exp(q["s"]) * jax.random.normal(key, (n, p)); fit = -(picked(each(x, d, 4), d) * use).sum(); far = (g["sd"] - q["s"] + (jnp.exp(2 * q["s"]) + (q["m"] - g["mu"]) ** 2) / (2 * jnp.exp(2 * g["sd"])) - .5).sum(); return (fit + far) / n
    both = lambda z, key: loss(z["q"], z["g"] if group is None else g, key); z = dict(q=q, g=g); tm = jax.tree_util.tree_map; m = v = tm(jnp.zeros_like, z)
    @jax.jit
    def go(z, m, v, i):
        G = jax.grad(both)(z, jax.random.fold_in(jax.random.PRNGKey(seed), i)); m = tm(lambda a, b: .9 * a + .1 * b, m, G); v = tm(lambda a, b: .99 * a + .01 * b * b, v, G); r = lr * jnp.minimum(1., 3 * (1 - i / steps)); return tm(lambda x, a, b: x - r * (a / (1 - .9 ** (i + 1.))) / (jnp.sqrt(b / (1 - .99 ** (i + 1.))) + 1e-8), z, m, v), m, v
    for i in range(steps): z, m, v = go(z, m, v, i)
    return np.asarray(z["q"]["m"]), np.exp(np.asarray(z["q"]["s"])), (np.asarray(z["g"]["mu"]), np.exp(np.asarray(z["g"]["sd"])))
@functools.lru_cache(None)
def guesser(): return jax.jit(lambda m, s, d, keys: jax.nn.logsumexp(jax.lax.map(lambda k: each(m + s * jax.random.normal(k, m.shape), d, 4), keys), 0) - jnp.log(len(keys)))
def predict(m, s, d, draws=32, seed=5): return np.asarray(guesser()(jnp.asarray(m), jnp.asarray(s), J(d), jax.random.split(jax.random.PRNGKey(seed), draws)))          # log-chances, averaged over what we believe about the person

H1 = ("settings", "lacks", "others"); WORLD = dict(settings="people differ only in settings", lacks="the same; the rule lacks a shared part", others="30% play by another rule")
# ------------------------------------------------------------------ H1: is there anything personal left once everybody has their own settings?
def gru(p, x, h):
    def go(h, t): a = jnp.concatenate([t, h], -1); z, r = jax.nn.sigmoid(a @ p["z"] + p["zb"]), jax.nn.sigmoid(a @ p["r"]); c = jnp.tanh(jnp.concatenate([t, r * h], -1) @ p["c"]); h = z * h + (1 - z) * c; return h, h
    return jnp.moveaxis(jax.lax.scan(go, h, jnp.moveaxis(x, 0, 1))[1], 0, 1)
def gru_start(key, i, h=16): k = jax.random.split(key, 3); f = lambda k: jax.random.normal(k, (i + h, h)) / np.sqrt(i + h); return dict(z=f(k[0]), r=f(k[1]), c=f(k[2]), zb=jnp.ones(h))
def corrected_lp(p, d, base, half, free):
    """The rule's log-chances in the second half plus the fix, which sees the last three choices and outcomes and the rule's chances. free: 3 numbers per person, read from the first half."""
    n, T = d["choice"].shape; x = jnp.concatenate([jax.nn.one_hot(d["choice"], 4), (d["gain"] - d["loss"] - .9)[..., None], base], -1); code = jnp.tanh(gru(p["read"], x[:, :half], jnp.zeros((n, 16)))[:, -1] @ p["code"]) if free else jnp.zeros((n, 3)); wide = jnp.broadcast_to(code[:, None], (n, T - half, 3))
    see = jnp.concatenate([x[:, half - k:T - k, :5] for k in (1, 2, 3)] + [base[:, half:], wide], -1); h = jnp.tanh(jnp.tanh(see @ p["in"] + p["b"]) @ p["mid"] + p["c"]); return jax.nn.log_softmax(base[:, half:] + h @ p["out"])
def correction(tr, va, te, half, free, steps, seed, lr=.003):
    k = jax.random.split(jax.random.PRNGKey(seed), 4); p = dict(read=gru_start(k[0], 9), code=.3 * jax.random.normal(k[2], (16, 3)), b=jnp.zeros(32), c=jnp.zeros(32), out=jnp.zeros((32, 4)), **{"in": jax.random.normal(k[1], (22, 32)) / np.sqrt(22), "mid": jax.random.normal(k[3], (32, 32)) / np.sqrt(32)}); L = jax.jit(lambda p, d, b: -picked(corrected_lp(p, d, b, half, free), {"choice": d["choice"][:, half:]})); tm = jax.tree_util.tree_map; m = v = tm(jnp.zeros_like, p); D = [(J(d), jnp.asarray(b)) for d, b in (tr, va, te)]; n = len(tr[0]["choice"]); rng = np.random.default_rng([130, seed])
    @jax.jit
    def go(p, m, v, d, b, i): g = jax.grad(lambda p: -picked(corrected_lp(p, d, b, half, free), {"choice": d["choice"][:, half:]}).mean() + 1e-5 * sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(p)))(p); m = tm(lambda a, b: .9 * a + .1 * b, m, g); v = tm(lambda a, b: .999 * a + .001 * b * b, v, g); return tm(lambda x, a, b: x - lr * (a / (1 - .9 ** (i + 1.))) / (jnp.sqrt(b / (1 - .999 ** (i + 1.))) + 1e-8), p, m, v), m, v
    best = (float(L(p, *D[1]).mean()), p)
    for i in range(steps):
        j = jnp.asarray(rng.choice(n, min(64, n), replace=False)); p, m, v = go(p, m, v, {a: b[j] for a, b in D[0][0].items()}, D[0][1][j], i)
        if (i + 1) % 50 == 0: l = float(L(p, *D[1]).mean()); best = (l, p) if l < best[0] else best
    return best[0], np.asarray(L(best[1], *D[2]))
def h1_study(kind, seed):
    """One made-up study: 300 people to train, 100 to check, 200 to judge; 200 choices each."""
    other, lacks = (.3 if kind == "others" else 0.), kind == "lacks"; rng = np.random.default_rng([130, 1, seed, H1.index(kind)]); T, half, steps = 200, 100, some(600, 60); D, B = [], []; group = None
    for i, n in enumerate((some(300, 60), some(100, 30), some(200, 40))): d, _ = world(n, T, rng, 10 * seed + i, other=other, lacks=lacks); m, s, g = settings(d, half, steps, group, seed); group = group or g; D.append(d); B.append(predict(m, s, d))
    d, b = D[2], B[2]; alone = -np.asarray(picked(jnp.asarray(b), J(d)))[:, half:].mean(1); mid = -np.asarray(picked(jnp.asarray(predict(np.tile(group[0], (len(b), 1)), np.tile(group[1], (len(b), 1)), d)), J(d)))[:, half:].mean(1)
    fit = {f: min((correction(*zip(D, B), half, f, some(2000, 150), 7 * seed + r) for r in range(2)), key=lambda x: x[0])[1].mean(1) for f in (False, True)}; gain = fit[False] - fit[True]; se = gain.std(ddof=1) / np.sqrt(len(gain)); return dict(group=mid.mean(), own=alone.mean(), shared=fit[False].mean(), free=fit[True].mean(), gain=gain.mean(), up=gain.mean() + Z95 * se, z=gain.mean() / max(se, 1e-9))
# ------------------------------------------------------------------ H2: do the settings last?
def h2_study(r, seed):
    """100 people teach the group and k; 400 others are judged. All play twice. r: how much of a person's settings is the same in session 2 (correlation of the true settings)."""
    rng = np.random.default_rng([130, 2, seed, int(100 * r)]); T, steps, group, D, F = 200, some(600, 60), None, [], []; c = lambda a, b: np.array([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(len(MU))])
    for part, n in enumerate((some(100, 40), some(400, 60))):
        e = lambda: rng.normal(size=(n, len(MU))); same = e(); Q = [(MU + .6 * (np.sqrt(r) * same + np.sqrt(1 - r) * e())).astype(np.float32) for _ in range(2)]; d = [world(n, T, rng, 200 + 100 * seed + 10 * part + i, Q=Q[i])[0] for i in range(2)]; m, s, g = settings(d[0], T, steps, group, seed); group = group or g; D.append(d); F.append((m, s))
    m2 = settings(D[1][1], T, steps, group, seed + 1)[0]; mu, sd = group
    def lose(part, k): m, s = F[part]; return -np.asarray(picked(jnp.asarray(predict(mu + k * (m - mu), np.sqrt(k ** 2 * s ** 2 + (1 - k ** 2) * sd ** 2), D[part][1])), J(D[part][1]))).mean(1)
    grid = np.arange(0, 1.01, .1); k = float(grid[np.argmin([lose(0, k).mean() for k in grid])]); base = lose(1, 0.); return dict(gain=base - lose(1, k), as_is=base - lose(1, 1.), k=k, icc=c(F[1][0], m2), read=c(F[1][0], Q[0]))
def path(j): return os.path.join(OUT, "studies", "_".join(map(str, j)) + ".pkl")
def people_job(j):
    if os.path.exists(path(j)): return j, 0.
    t0 = time.time(); r = (h1_study if j[0] == "h1" else h2_study)(j[1], j[2]); jax.clear_caches(); pickle.dump(r, open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j)); return j, (time.time() - t0) / 60
def people(say):
    os.makedirs(os.path.join(OUT, "studies"), exist_ok=True); stable = (0., .15, .3, .5, .7); n1, n2 = some(20, 2), some(6, 1); jobs = [("h1", o, s) for s in range(n1) for o in H1] + [("h2", r, s) for s in range(n2) for r in stable]; todo = [j for j in jobs if not os.path.exists(path(j))]; t0 = time.time(); print(f"{len(todo)} made-up studies on {min(CORES, max(1, len(todo)))} cores", flush=True)
    if todo:
        with mp.get_context("spawn").Pool(min(CORES, len(todo)), initializer=tools) as P:
            for i, (j, m) in enumerate(P.imap_unordered(people_job, todo, 1), 1): print(f"  {i}/{len(todo)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    G = lambda *j: pickle.load(open(path(j), "rb")); tools(); say(f"Paper 5, study 1, draft of the tests: H1 and H2, made-up players. {'QUICK TEST. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. No real data were read.")
    say(f"\nH1: second half of the choices, loss in nats per choice (lower is better); {n1} studies each\n  {'':40s}{'group':>8s}{'own settings':>14s}{'+ shared fix':>14s}{'+ 3 free':>10s}{'gain of the free numbers':>26s}{'claim holds':>13s}{'gain found (z)':>16s}"); held = {}
    for o in H1: R = [G("h1", o, s) for s in range(n1)]; a = lambda k: np.mean([r[k] for r in R]); held[o] = np.mean([r["up"] < .01 for r in R]); say(f"  {WORLD[o]:40s}{a('group'):>8.3f}{a('own'):>14.3f}{a('shared'):>14.3f}{a('free'):>10.3f}{a('gain'):>26.4f}{held[o]:>13.0%}{np.mean([r['z'] > Z95 for r in R]):>16.0%}")
    say(f"  1 {'THE TEST WORKS' if min(held['settings'], held['lacks']) >= .8 and held['others'] <= .05 else 'THE TEST IS NOT GOOD ENOUGH YET'} (the claim must hold in at least 80% of the first two worlds and at most 5% of the third)")
    rng = np.random.default_rng(130); Ns = (175, 169, 50); power = lambda g, n: np.mean(np.concatenate([(lambda x: x.mean(1) / np.maximum(x.std(1, ddof=1), 1e-12) * np.sqrt(n) > Z95)(rng.choice(a, (1000, n))) for a in g])); say(f"\nH2: how often is z > 1.645 with so many people? {n2} made-up studies, {some(400, 60)} people each\n  {'true stability':16s}" + "".join(f"{f'N = {n}':>10s}" for n in Ns) + f"{'k':>7s}{'gain (nats)':>14s}{'settings as they are':>23s}{'stability seen in the 13 numbers (middle, range)':>52s}")
    for r in stable: R = [G("h2", r, s) for s in range(n2)]; icc = np.mean([x["icc"] for x in R], 0); say(f"  {r:<16.2f}" + "".join(f"{power([x['gain'] for x in R], n):>10.0%}" for n in Ns) + f"{np.mean([x['k'] for x in R]):>7.2f}{np.mean([x['gain'].mean() for x in R]):>14.4f}{np.mean([x['as_is'].mean() for x in R]):>23.4f}{f'{np.median(icc):.2f} ({icc.min():.2f} to {icc.max():.2f})':>52s}")
    read = np.mean([G("h2", r, s)["read"] for r in stable for s in range(n2)], 0); say("\nHow well 200 choices show each number of a person (correlation with the truth)\n  " + ", ".join(f"{k} {x:.2f}" for x, k in sorted(zip(read, KEYS), reverse=True))); return True
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("plain", "people"): sys.exit("Say plain or people.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); dict(plain=plain, people=people)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(os.path.join(OUT, what + ".txt"), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, what + '.txt'), ROOT)}")
if __name__ == "__main__": main()
