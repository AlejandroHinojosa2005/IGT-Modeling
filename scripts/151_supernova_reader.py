#!/usr/bin/env python3
"""Supernova, step 1: a better way to know a person. Exploration, written December 31, 2026, before the run

WHY. NOVA with everything (momentum, route, two-step route, habit; script 149) predicts choice t from ONE best guess of the person's 14 numbers, and the group is 14 independent bell curves. The network of six other games still adds something to it, most
of all in the first ten choices (script 150). Before we add new parts to the mind we ask how much of that is only a poor way of knowing the person. No part of NOVA changes here.
200 PEOPLE ARE LOCKED AWAY (54 Horstmann, 146 replication, drawn by the seed below). This script and the search for new parts (script 152) never use their choices. They are opened once, at the end. They are not new people: momentum and the routes
were found with them, and script 150 looked at all 600. They are a guard for what comes from now on, not for what we had. The other 400 people are in five groups; a person is always predicted with a group prior from the other four

THE READERS, each one adds one idea to the one before
  GUESS      as script 149: the best guess from the earlier choices, 14 independent bell curves. "softened" = mixed with its group version and with chance, shares from the other groups of people
  AVERAGE    the chance of the next choice, averaged over everything that the person's numbers can still be (exact Bayes by thousands of draws that are kept up to date: Chopin, 2002). The same 14 independent bell curves
  TOGETHER   the group also knows which numbers go together (full covariance, drawn toward independence; how much is chosen inside the four groups)
  KINDS      two, three or four kinds of people, each with an own bell curve (how many, and how much they are drawn together, is chosen inside the four groups)
  DRIFT      a person's numbers wander during the game: every number moves back and forth around the person's kind with a half-life of 10, 20, 40, 80 or 160 choices; over many people the spread stays the same. All numbers alike, or mostly the six pulls (weights) while
             the learning numbers wander eight times more slowly. The group was learned as if numbers were fixed, and that makes its spread too small for people who wander: so the variance is taken as it is, or 1.4 times as large. All of this is chosen by the other groups of people
RULES, set before the run (differences per person, 400 people; z over people; per choice in nats)
  1  Each idea is judged against the one before: AVERAGE against the softened GUESS, TOGETHER against AVERAGE, KINDS against the better one of these, DRIFT against the best of the three with their own spread or with 1.4 times the variance ("WIDER"; so that
     drift does not win only because it may choose a larger spread). It HELPS with z > 3 and .001 or more. What is chosen (settings, half-life, spread, the best of several) is always chosen by the other four groups
  2  NOT FOOLED: 200 made-up people with fixed numbers must not gain from drift (z < 1.96); 200 whose numbers wander with a half-life of 20 must (z > 3)
  3  THE METHOD IS EXACT ENOUGH if at least 100 draws of the middle person still count under every learned group, and if two runs with other random numbers differ by less than .0005 per choice in the mean over 100 people, for the three averages, WIDER and the drift that is chosen
  4  THE READER for step 2: start with the softened GUESS; in the order above, a new reader takes over only if it beats the present one with z > 3 and .001 or more (DRIFT also has to help by rule 1). Not strict: shares and half-lives are chosen on people whose group prior had seen the judged people among 320 others.
     Described: what the network and the eight older models still add to it (as in script 150, shares from the other groups), and where in the session it gains

  ~/.venvs/p4/bin/python scripts/151_supernova_reader.py check        # some minutes: the equations against script 149, the method against plain counting
  ~/.venvs/p4/bin/python scripts/151_supernova_reader.py              # if it stops, run it again: finished parts are kept
Writes output/supernova/reader.txt and locked.txt. Needs the work files of script 149 and the forward files of script 57 (no file of data-raw). P4_CORES sets the cores; NOVA_TEST=folder: a small test on made-up people.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NPROC"): os.environ.setdefault(v, "1")
import functools, glob, hashlib, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); TEST = os.environ.get("NOVA_TEST"); CORES = max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 2)), 16))
def load(name, file):
    if name in sys.modules: return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
R = load("rematch", "149_nova_rematch.py"); jax, jnp = R.jax, R.jnp; ALL = R.ALL; get, save = R.get, R.save
OUT = TEST or os.path.join(ROOT, "output", "supernova"); SEED, FOLDS, LOCK = 20261231, 5, 200; F32 = jnp.float32
DRAWS, WANDER, STARTS, FAKE = (600, 1500, 600, 24) if TEST else (3000, 12000, 3000, 200); LIVES, SPREADS = (20, 80) if TEST else (10, 20, 40, 80, 160), (1, 1.4); PULLS = ("betaF", "betaP", "betaH", "bm", "bT", "bW"); SHRINK, KINDS = (10, 40) if TEST else (10, 40, 160), (2,) if TEST else (2, 3, 4); KMAX = max(KINDS)
WORK = os.path.join(OUT, "parts_" + hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("149_nova_rematch.py", os.path.basename(__file__))) + repr((DRAWS, WANDER, STARTS, LIVES, SPREADS)).encode()).hexdigest()[:10]); at = lambda *a: os.path.join(WORK, "_".join(str(x) for x in a) + ".pkl")

# ------------------------------------------------------------------ NOVA, one choice at a time, for thousands of draws of the numbers at once
# the learning numbers stand first, the pulls last (in drift "pulls" these move around what the others make likely)
ORDER = [n for n in R.numbers(ALL) if n not in PULLS] + list(PULLS); IX = [R.numbers(ALL).index(n) for n in ORDER]; LO, HI, _ = (v[IX] for v in R.limits(ALL)); Q = len(ORDER)
def natural(x): return LO.astype(np.float32) + (HI - LO).astype(np.float32) * jax.nn.sigmoid(x)
def facts(ch, net):
    """What a choice depends on and what is the same for every draw: the deck before, the share of past choices, the memory of the last two decks in order. One line per choice."""
    T = len(ch); H, M2, last, two, has = np.zeros((T, 4)), np.zeros((4, 4, 4)), np.zeros((T, 4)), np.zeros((T, 4)), np.zeros(T)
    for t in range(T):
        if t: last[t, ch[t - 1]] = 1; has[t] = 1; H[t] = H[t - 1]; H[t, ch[t - 1]] += .01
        if t > 1: two[t] = M2[ch[t - 2], ch[t - 1]]; M2[ch[t - 2], ch[t - 1]] += R.TRACE * (np.eye(4)[ch[t]] - M2[ch[t - 2], ch[t - 1]])
    x = net / 100; return dict(me=np.eye(4)[ch].astype(np.float32), last=last.astype(np.float32), has=has.astype(np.float32), H=H.astype(np.float32), two=two.astype(np.float32), sg=np.sign(x).astype(np.float32), size=np.where(x == 0, 1, np.abs(x)).astype(np.float32))
def begin(x): p = dict(zip(ORDER, natural(x))); z = jnp.zeros(4, F32); return p["Q0"] + z, z, z, jnp.zeros((), F32), jnp.zeros((4, 4), F32)
def values(x, s, d):
    p = dict(zip(ORDER, natural(x))); Ev, EF, PS, S, M = s
    return Ev + p["betaF"] * EF + p["betaP"] * PS + p["betaH"] * d["H"] + p["bm"] * S * d["last"] + p["bT"] * (d["last"] @ M) + p["bW"] * d["two"]
def learn(x, s, d):
    p = dict(zip(ORDER, natural(x))); Ev, EF, PS, S, M = s; me, last, sg = d["me"], d["last"], d["sg"]; u = sg * d["size"] ** p["alpha"]; lost = sg < 0; A, B = jnp.where(lost, p["Apun"], p["Arew"]), jnp.where(lost, p["Arew"], p["Apun"]); stay = (me * last).sum(); left = d["has"] * (1 - stay)
    return Ev * jnp.where(me > 0, 1 - A, p["D"]) + me * A * u, EF + jnp.where(me > 0, A * (sg - EF), B * (-sg / 3 - EF)), jnp.where(me > 0, 1., PS) / 3 ** p["Kprime"], S + d["has"] * p["tau"] * (stay - S), M + left * p["tT"] * last[:, None] * (me - M)
def step(x, s, d): return learn(x, s, d), (jax.nn.log_softmax(values(x, s, d)) * d["me"]).sum()

# ------------------------------------------------------------------ the group: up to KMAX bell curves (log weight, mean, lower triangle)
def lp_prior(x, g):
    lw, mu, L = g; z = jax.vmap(lambda m, l: jax.scipy.linalg.solve_triangular(l, (x - m).T, lower=True))(mu, L); return jax.scipy.special.logsumexp(lw[:, None] - .5 * (z ** 2).sum(1) - jnp.log(jnp.abs(jax.vmap(jnp.diag)(L))).sum(1)[:, None], axis=0) - float(.5 * Q * np.log(2 * np.pi))
def pack(lw, mu, S):
    """Group -> the form above, filled up to KMAX."""
    k = len(lw); out = np.full(KMAX, -1e9), np.tile(mu[0], (KMAX, 1)), np.tile(np.linalg.cholesky(S[0]), (KMAX, 1, 1)); out[0][:k] = lw; out[1][:k] = mu; out[2][:k] = np.linalg.cholesky(S); return tuple(np.asarray(v, np.float32) for v in out)
pick = lambda key, w, n: jnp.clip(jnp.searchsorted(jnp.cumsum(w), (jnp.arange(n) + jax.random.uniform(key)) / n), 0, len(w) - 1)          # systematic drawing
@functools.partial(jax.jit, static_argnums=(3,))
def average(d, g, key, n):
    """Exact Bayes, choice after choice, for a person with fixed numbers. n draws from the group; each choice weighs them; when half of the weight is gone they are drawn again and moved by four Metropolis steps that leave the right distribution alone.
    Nothing about choice t is used before choice t is predicted. Returns the log chance of every choice, the draws at the end and the log of their chance in the group."""
    lw, mu, L = g; k0, k1, k2 = jax.random.split(key, 3); kind = jax.random.categorical(k0, lw, shape=(n,)); x = mu[kind] + jnp.einsum("nij,nj->ni", L[kind], jax.random.normal(k1, (n, Q), F32)); T = d["me"].shape[0]; many = jax.vmap(step, (0, 0, None)); now = lambda i: {k: v[i] for k, v in d.items()}; flat = jnp.full(n, -float(np.log(n)), F32)
    def replay(x, t):          # the choices 0 to t with other numbers
        def body(i, q): s, l = many(x, q[0], now(i)); return s, q[1] + l
        return jax.lax.fori_loop(0, t + 1, body, (jax.vmap(begin)(x), jnp.zeros(n, F32)))
    def renew(q):
        x, s, w, ll, lp, key, t = q; key, k = jax.random.split(key); i = pick(k, jnp.exp(w), n); x, ll, lp, s = x[i], ll[i], lp[i], jax.tree_util.tree_map(lambda v: v[i], s); m = x.mean(0); C = jnp.linalg.cholesky((x - m).T @ (x - m) / n + 1e-4 * jnp.eye(Q, dtype=F32)); off = lambda v: -.5 * (jax.scipy.linalg.solve_triangular(C, (v - m).T, lower=True) ** 2).sum(0) / 1.2 ** 2
        for j in range(4):
            key, a, b = jax.random.split(key, 3); z = jax.random.normal(a, (n, Q), F32) @ C.T; far = j % 2 == 0; y = m + 1.2 * z if far else x + float(2.38 / np.sqrt(Q)) * z; s2, l2 = replay(y, t); p2 = lp_prior(y, g); r = l2 + p2 - ll - lp + (off(x) - off(y) if far else 0.)
            ok = jnp.log(jax.random.uniform(b, (n,))) < r; keep = lambda new, old: jnp.where(ok.reshape((n,) + (1,) * (new.ndim - 1)), new, old); x, ll, lp, s = keep(y, x), keep(l2, ll), keep(p2, lp), jax.tree_util.tree_map(keep, s2, s)
        return x, s, flat, ll, lp, key, t
    def one(q, t):          # w: log weights that sum to 1
        x, s, w, ll, lp, key = q; s, l = many(x, s, now(t)); out = jax.scipy.special.logsumexp(w + l); w = w + l - out; x, s, w, ll, lp, key, _ = jax.lax.cond(jnp.exp(-jax.scipy.special.logsumexp(2 * w)) < n / 2, renew, lambda q: q, (x, s, w, ll + l, lp, key, t)); return (x, s, w, ll, lp, key), out
    (x, s, w, ll, lp, key), out = jax.lax.scan(one, (x, jax.vmap(begin)(x), flat, jnp.zeros(n, F32), lp_prior(x, g), k2), jnp.arange(T)); return out, x, jnp.exp(w), lp
@functools.partial(jax.jit, static_argnums=(5,))
def drift(d, g, way, slower, key, n):
    """The same for a person whose numbers wander: z(t) = r z(t-1) + sqrt(1 - r r) noise for the numbers that move, around the person's kind, r = .5 ** (1 / (life x slower)), one value of "slower" for each number. z are the numbers in the group's own units, so the group stays as it is. way: half-life, and how much larger the group's variance is taken."""
    life, wider = way; lw, mu, L = g; L = L * jnp.sqrt(wider).astype(F32); k0, k1, k2 = jax.random.split(key, 3); kind = jax.random.categorical(k0, lw, shape=(n,)); z = jax.random.normal(k1, (n, Q), F32); r = (.5 ** (1 / (life * slower))).astype(F32); flat = jnp.full(n, -float(np.log(n)), F32); many = jax.vmap(step, (0, 0, None)); put = lambda z, kind: mu[kind] + jnp.einsum("nij,nj->ni", L[kind], z)
    def one(q, i):
        z, kind, s, w, key = q; d_ = {k: v[i] for k, v in d.items()}; s, l = many(put(z, kind), s, d_); out = jax.scipy.special.logsumexp(w + l); w = w + l - out; key, a, b = jax.random.split(key, 3)
        def again(q): j = pick(a, jnp.exp(q[3]), n); return q[0][j], q[1][j], jax.tree_util.tree_map(lambda v: v[j], q[2]), flat
        z, kind, s, w = jax.lax.cond(jnp.exp(-jax.scipy.special.logsumexp(2 * w)) < n / 2, again, lambda q: q, (z, kind, s, w)); return (r * z + jnp.sqrt(1 - r ** 2) * jax.random.normal(b, z.shape, F32), kind, s, w, key), out
    return jax.lax.scan(one, (z, kind, jax.vmap(begin)(put(z, kind)), flat, k2), jnp.arange(d["me"].shape[0]))[1]

# ------------------------------------------------------------------ learning the group from draws of many people (importance weights; no choice is read again)
def dens(X, lw, mu, S):
    out = []
    for a, m, c in zip(lw, mu, S): L = np.linalg.cholesky(c); z = np.linalg.solve(L, (X - m).reshape(-1, Q).T); out.append((a - .5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - .5 * Q * np.log(2 * np.pi)).reshape(X.shape[:2]))
    return np.stack(out, -1)
lse = lambda a, ax: (lambda m: np.squeeze(m, ax) + np.log(np.exp(a - m).sum(ax)))(a.max(ax, keepdims=True))
def learn_group(X, base, how, k, shrink, seed=0, rounds=80):
    """EM. X: people x draws x numbers; base: log weight of a draw minus the log of its chance in the wide group it came from. how: "alone" (independent numbers) or "full" (drawn toward independence with the weight of `shrink` people; with kinds, toward the usual
    spread inside a kind)."""
    n = len(X); W = np.full(base.shape, 1 / base.shape[1]); cross = lambda w, v: (w[..., None] * v).reshape(-1, Q).T @ v.reshape(-1, Q); c = (W[..., None] * X).sum(1); mu0 = c.mean(0); two = cross(W, X - mu0) / n; rng = np.random.default_rng(seed); old = -np.inf
    lw, mu, S = np.log(np.full(k, 1 / k)), (mu0[None] if k == 1 else c[rng.choice(n, k, False)]), np.tile(two if how == "full" else np.diag(np.diag(two)), (k, 1, 1)); S = S + 1e-6 * np.eye(Q)
    for r in range(rounds):
        e = dens(X, lw, mu, S) + base[..., None]; tot = lse(e.reshape(n, -1), 1); w = np.exp(e - tot[:, None, None]); N_ = w.sum((0, 1)); lw = np.log((N_ + 1) / (n + k)); all_ = np.einsum("ndk,nda->a", w, X) / n; mu = (np.einsum("ndk,nda->ka", w, X) + (5 * all_ if k > 1 else 0)) / (N_ + (5 if k > 1 else 0))[:, None]
        inside = sum(cross(w[..., j], X - mu[j]) for j in range(k)) / n; new = []
        for j in range(k): v = X - mu[j]; s = cross(w[..., j], v); new.append(np.diag(np.diag(s) / n) if how == "alone" else (s + shrink * np.diag(np.diag(inside))) / (N_[j] + shrink))
        S = np.stack(new) + 1e-6 * np.eye(Q); now = tot.mean()
        if abs(now - old) < 1e-4: break
        old = now
    return lw, mu, S
def fits(X, base, g): return lse(lse(dens(X, *g), 2) + base, 1)          # log chance of all of a person's choices under this group, up to a constant of the person
def left(X, base, g): e = lse(dens(X, *g), 2) + base; w = np.exp(e - lse(e, 1)[:, None]); return 1 / (w ** 2).sum(1)          # how many of a person's draws still count under this group
def families(): return dict(AVERAGE=[("alone", 1, 0)], TOGETHER=[("full", 1, s) for s in SHRINK], KINDS=[("full", k, s) for k in KINDS for s in SHRINK[1:]])
def choose_group(a):
    """For the people of one group: every family of group priors, learned from the other four groups. Its settings, and which family is best so far, are chosen inside these four."""
    fold = a; f = at("group", fold)
    if os.path.exists(f): return
    d = people(); X, base = all_draws(1); tr = np.flatnonzero(d["fold"] != fold); inner = d["fold"][tr]; out, score, worth = {}, {}, {}
    few = slice(None, None, 1 if TEST else 2); best_of = lambda X, b, o, seeds: max((learn_group(X, b, *o, seed=s) for s in range(seeds)), key=lambda g: fits(X, b, g).mean())
    for name, options in families().items():
        t = []
        for o in options: t.append(sum(fits(X[tr[inner == v]], base[tr[inner == v]], best_of(X[tr[inner != v]][:, few], base[tr[inner != v]][:, few], o, 1 if o[1] == 1 else 2)).sum() for v in set(inner)) / len(tr))
        o = options[int(np.argmax(t))]; g = best_of(X[tr], base[tr], o, 1 if o[1] == 1 else 3); out[name] = pack(*g); score[name] = (max(t), o); worth[name] = left(X[tr], base[tr], g)
    names = list(out); save(f, dict(groups=out, score=score, worth=worth, best={n: max(names[:i + 1], key=lambda m: score[m][0]) for i, n in enumerate(names)}))

# ------------------------------------------------------------------ the work, in pieces that are kept
CHUNKS = 4 if TEST else 40
def everybody():
    W = [TEST] if TEST else glob.glob(os.path.join(ROOT, "output", "nova_rematch", "fits_*")); assert len(W) == 1, "one folder of script 149 is needed"; W = W[0]; return get(os.path.join(W, "people_real.pkl")), W
@functools.lru_cache(None)
def people():
    """The 400 open people only: choices, net outcomes, group. The locked ones leave here and nowhere else."""
    d, W = everybody(); who = np.array(d["sample"]); rng = np.random.default_rng(SEED); n = len(who); shut = np.zeros(n, bool); lock = LOCK if not TEST else n // 3
    for s in sorted(set(who)): i = np.flatnonzero(who == s); shut[rng.permutation(i)[:round(lock * len(i) / n)]] = True
    open_ = np.flatnonzero(~shut); fold = np.zeros(len(open_), int); k = 0
    for s in sorted(set(who)): i = np.flatnonzero(who[open_] == s); fold[rng.permutation(i)] = (np.arange(len(i)) + k) % FOLDS; k += len(i)
    return dict(ch=d["ch"][open_], net=(d["win"] - d["loss"])[open_], cards=(d["win"] - d["loss"])[open_], who=who[open_], fold=fold, index=open_, shut=np.flatnonzero(shut), ids=[d["ids"][i] for i in open_], W=W)
def guess_job(fold):
    """Script 149's way, with the prior from the other four groups."""
    f = at("guess", fold)
    if os.path.exists(f): return
    d = people(); tr, te = d["fold"] != fold, d["fold"] == fold; q = R.prior(ALL, d["ch"][tr], d["net"][tr], None); lp, X, same, bad = R.roll(ALL, d["ch"][te], d["net"][te], q["mu"], q["s2"]); assert np.isfinite(lp).all(); save(f, dict(lp=lp, same=same, bad=bad, mu=q["mu"][IX], s2=q["s2"][IX]))
def all_draws(k): q = [get(at("draws", k, c)) for c in range(CHUNKS)]; return np.concatenate([v["X"] for v in q]).astype(float), np.concatenate([v["base"] for v in q]).astype(float)
def wide(k):
    """The wide group from which everybody's draws come (only a place to draw from; the weights take it out again). First from the five GUESS priors with 1.5 times the variance; then once more from what these draws taught, with 1.3 times the variance, so that
    more draws count."""
    if k:
        if not os.path.exists(at("wide")): lw, mu, S = learn_group(*all_draws(0), "full", 1, 40, rounds=30); save(at("wide"), pack(lw, mu, 1.3 * S))
        return get(at("wide"))
    q = [get(at("guess", k)) for k in range(FOLDS)]; s2 = np.mean([v["s2"] for v in q], 0) + np.var([v["mu"] for v in q], 0); return pack(np.zeros(1), np.mean([v["mu"] for v in q], 0)[None], np.diag(np.maximum(1.5 * s2, .02))[None])
key_ = lambda *a: jax.random.PRNGKey(int(hashlib.sha256(repr((SEED,) + a).encode()).hexdigest()[:8], 16)); mine = lambda c, n: np.array_split(np.arange(n), CHUNKS)[c]
def draws_job(a):
    k, c = a; f = at("draws", k, c)
    if os.path.exists(f): return
    d, g, X, B = people(), wide(k), [], []
    for i in mine(c, len(d["ch"])):
        _, x, w, lp = average(facts(d["ch"][i], d["net"][i]), g, key_("draws", k, int(i)), STARTS); j = np.asarray(pick(key_("thin", k, int(i)), w, STARTS // 3)); X.append(np.asarray(x)[j]); B.append(-np.asarray(lp)[j])
    save(f, dict(X=np.array(X, np.float32), base=np.array(B, np.float32)))
WAYS = [(m, l, w) for m in ("all", "pulls") for l in LIVES for w in SPREADS]; moves = lambda m: np.array([1 if m == "all" or n in PULLS else 8 for n in ORDER], np.float32)          # "pulls": the learning numbers wander eight times more slowly
more_spread = lambda g: (g[0], g[1], (g[2] * np.sqrt(SPREADS[1])).astype(np.float32))
def read_job(a):
    """The forward chances of some people under every reader. again: the same with other random numbers, for a part of the people."""
    c, again = a; f = at("again" if again else "read", c)
    if os.path.exists(f): return
    d = people(); out = {}
    for i in mine(c, len(d["ch"])):
        q, x = get(at("group", d["fold"][i])), facts(d["ch"][i], d["net"][i]); o = {}
        for n, g in q["groups"].items(): o[n] = np.asarray(average(x, g, key_(n, again, int(i)), DRAWS)[0])
        g = q["groups"][q["best"]["KINDS"]]; o["WIDER"] = np.asarray(average(x, more_spread(g), key_("WIDER", again, int(i)), DRAWS)[0])
        for m, l, w in WAYS: o[f"DRIFT, {m}, {l}, x{w}"] = np.asarray(drift(x, g, (float(l), float(w)), moves(m), key_("drift", m, l, w, again, int(i)), WANDER))
        out[int(i)] = o
    save(f, out)
def play(x, d, rng):
    """Made-up people of NOVA with everything. x: people x choices x numbers. Cards: what the open people saw on each deck."""
    cards = [d["net"][d["ch"] == k] for k in range(4)]; n, T = x.shape[0], 100; ch, net = np.zeros((n, T), int), np.zeros((n, T)); f = jax.jit(lambda x, s, d: jax.vmap(values, (0, 0, 0))(x, s, d)); g = jax.jit(lambda x, s, d: jax.vmap(learn, (0, 0, 0))(x, s, d)); s = jax.vmap(begin)(jnp.asarray(x[:, 0], F32))
    for t in range(T):
        q = [facts(np.r_[ch[i, :t], 0].astype(int), np.r_[net[i, :t], 1.]) for i in range(n)]; now = {k: np.stack([v[k][t] for v in q]) for k in q[0]}; xt = jnp.asarray(x[:, t], F32); V = np.asarray(f(xt, s, now), float); p = np.exp(V - V.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); ch[:, t] = np.minimum((p.cumsum(1) < rng.random((n, 1))).sum(1), 3); net[:, t] = [rng.choice(cards[j]) for j in ch[:, t]]
        y = net[:, t] / 100; now.update(me=np.eye(4, dtype=np.float32)[ch[:, t]], sg=np.sign(y).astype(np.float32), size=np.where(y == 0, 1, np.abs(y)).astype(np.float32)); s = g(xt, s, now)
    return ch, net
def fake_people(kind):
    f = at("fake", kind)
    if os.path.exists(f): return get(f)
    d = people(); q = get(at("group", 0)); lw, mu, L = q["groups"][q["best"]["KINDS"]]; rng = np.random.default_rng([SEED, len(kind)]); w = np.exp(lw - lw.max()); k = rng.choice(len(w), FAKE, p=w / w.sum()); r = 1. if kind == "fixed" else .5 ** (1 / 20); z = rng.normal(size=(FAKE, Q)); path = []
    for t in range(100): path.append(mu[k] + np.einsum("nij,nj->ni", L[k], z)); z = r * z + np.sqrt(1 - r ** 2) * rng.normal(size=z.shape)
    out = play(np.stack(path, 1), d, rng); save(f, out); return out
def fake_job(a):
    kind, c = a; f = at("fakeread", kind, c)
    if os.path.exists(f): return
    ch, net = get(at("fake", kind)); q = get(at("group", 0)); g = q["groups"][q["best"]["KINDS"]]; out = {}
    for i in mine(c, FAKE): x = facts(ch[i], net[i]); out[int(i)] = {"fixed": np.asarray(average(x, g, key_("f", kind, int(i)), DRAWS)[0]), "fixed, x1.4": np.asarray(average(x, more_spread(g), key_("f2", kind, int(i)), DRAWS)[0]), **{f"{m}, {l}, x{w}": np.asarray(drift(x, g, (float(l), float(w)), moves(m), key_("fd", kind, m, l, w, int(i)), WANDER)) for m, l, w in WAYS}}
    save(f, out)
def work(a): t0 = time.time(); a[0](a[1]); jax.clear_caches() if a[0] in (guess_job,) else None; return a[0].__name__, a[1], (time.time() - t0) / 60

# ------------------------------------------------------------------ results
def lead(a, b): q = (a - b)[:, 1:].mean(1); m, e = q.mean(), q.std(ddof=1) / np.sqrt(len(q)); return m, m / e, (q > 0).mean(), e
tell = lambda a, b: (lambda v: f"{v[0]:+.4f} per choice (95%: {v[0] - 1.96 * v[3]:+.4f} to {v[0] + 1.96 * v[3]:+.4f}), z = {v[1]:.2f}, better for {v[2]:.0%}")(lead(a, b)); wins = lambda a, b: lead(a, b)[1] > 3 and lead(a, b)[0] >= .001
def seldon(): return load("seldon", "150_seldon_one_model.py")
def mix(ms, fold):
    """Fixed shares from the other groups of people."""
    p = np.exp(np.stack(ms, -1)); out = np.zeros(p.shape[:2]); w = {}
    for k in range(FOLDS): w[k] = seldon().fixed_shares(p[fold != k][:, 1:]); out[fold == k] = np.log(p[fold == k] @ w[k])
    return out, np.mean(list(w.values()), 0)
def by_others(options, fold):
    """For each group of people the option that is best for the others."""
    out, took = np.zeros_like(next(iter(options.values()))), []
    for k in range(FOLDS): n = max(options, key=lambda n: options[n][fold != k][:, 1:].mean()); out[fold == k] = options[n][fold == k]; took.append(n)
    return out, took
def report(say):
    d = people(); fold = d["fold"]; n = len(fold); L = {}; r = {}; [r.update(get(at("read", c))) for c in range(CHUNKS)]; L.update({m: np.array([r[i][m] for i in range(n)], float) for m in r[0]}); G = np.zeros((n, 100)); same = G.copy()
    for k in range(FOLDS): q = get(at("guess", k)); G[fold == k] = q["lp"]; same[fold == k] = q["same"]
    L["GUESS"] = G; chance = np.full((n, 100), np.log(.25)); L["GUESS, softened"], sh = mix([G, same, chance], fold); names = list(families()); q = [get(at("group", k)) for k in range(FOLDS)]; pickb = lambda upto: np.stack([L[q[fold[i]]["best"][upto]][i] for i in range(n)]); best2, best3 = pickb("TOGETHER"), pickb("KINDS"); still, _ = by_others({"best": best3, "WIDER": L["WIDER"]}, fold)
    D, took = by_others({m: v for m, v in L.items() if m.startswith("DRIFT")}, fold); a, seeds = {}, []; [a.update(get(at("again", c))) for c in range(0, CHUNKS, 4)]
    for m in [*names, "WIDER", *sorted(set(took))]: v = np.array([a[i][m][1:].mean() - L[m][i, 1:].mean() for i in a]); seeds.append((m, v.mean(), v.std() / np.sqrt(2)))
    say(f"Supernova, step 1: a better way to know a person. {time.strftime('%Y-%m-%d %H:%M')}. Exploration; the rules are at the top of scripts/151_supernova_reader.py" + (". A TEST ON MADE-UP PEOPLE" if TEST else "")); say(f"{n} open people ({', '.join(str(sum(d['who'] == s)) + ' ' + s for s in sorted(set(d['who'])))}), {len(d['shut'])} locked away. Choices 2 to 100; the group always from the other people")
    say(f"\n{'':44s}{'per choice':>11s}"); L["AVERAGE, softened"], _ = mix([L["AVERAGE"], same, chance], fold); order = ["GUESS", "GUESS, softened", *names, "WIDER", "AVERAGE, softened", *[m for m in L if m.startswith("DRIFT")]]; [say(f"  {m:42s}{L[m][:, 1:].mean():>11.4f}") for m in order]; say(f"  {'DRIFT, chosen by the other people':42s}{D[:, 1:].mean():>11.4f}   took: " + "; ".join(sorted(set(took), key=took.count, reverse=True))); say("  chosen inside the four groups: " + " | ".join("; ".join(f"{m}: {v['score'][m][1][1]} kind(s), drawn by {v['score'][m][1][2]}" for m in names if m != "AVERAGE") + f"; best {v['best']['KINDS']}" for v in q)); say("  draws of a person that still count under the learned group (middle / fewest, of " + str(STARTS // 3) + "): " + "; ".join(f"{m} {np.median(np.concatenate([v['worth'][m] for v in q])):.0f} / {min(v['worth'][m].min() for v in q):.0f}" for m in names)); enough = TEST or min(np.median(np.concatenate([v['worth'][m] for v in q])) for m in names) >= 100
    big = max(abs(v[1]) for v in seeds); exact = big < .0005; say(f"\nIS THE METHOD EXACT ENOUGH? Two runs with other random numbers, {len(a)} people: largest mean difference {big:.5f} ({max(seeds, key=lambda v: abs(v[1]))[0]}); one person's score wobbles by {max(v[2] for v in seeds):.4f} at most")
    F = {}
    for kind in ("fixed", "wanders"):
        v = {}; [v.update(get(at("fakeread", kind, c))) for c in range(CHUNKS)]; o = {m: np.array([v[i][m] for i in range(FAKE)], float) for m in v[0]}; ff = np.arange(FAKE) % FOLDS; W_, t_ = by_others({m: x for m, x in o.items() if "fixed" not in m}, ff); no_, _ = by_others({m: x for m, x in o.items() if "fixed" in m}, ff); F[kind] = lead(W_, no_)[1]; say(f"  made-up people, numbers {'fixed' if kind == 'fixed' else 'wander, half-life 20'}: drift against no drift {tell(W_, no_)}; took " + "; ".join(sorted(set(t_), key=t_.count, reverse=True)))
    say("\nEACH IDEA AGAINST THE ONE BEFORE"); line = lambda name, x, y, base: say(f"  {name:10s}{'HELPS' if wins(x, y) else 'NO':6s}against {base}: {tell(x, y)}"); line("AVERAGE", L["AVERAGE"], L["GUESS, softened"], "the softened GUESS"); say(f"{'':18s}against the plain GUESS: {tell(L['AVERAGE'], G)}"); line("TOGETHER", L["TOGETHER"], L["AVERAGE"], "AVERAGE"); line("KINDS", L["KINDS"], best2, "the better one of these"); line("DRIFT", D, still, "the best of the three, own spread or 1.4")
    reader, x = "GUESS, softened", L["GUESS, softened"]
    for m, new in (("AVERAGE", L["AVERAGE"]), ("TOGETHER", L["TOGETHER"]), ("KINDS", L["KINDS"]), ("DRIFT", D)):
        if wins(new, x) and (m != "DRIFT" or wins(D, still)): reader, x = m, new
    say(f"\nWHAT DOES THE NETWORK STILL ADD? (fixed shares from the other people)"); net = get(os.path.join(d["W"], "network_real.pkl"))[d["index"]]; more = {"the network": [net]}
    if not TEST: P = {s: seldon().paper2(s, [str(i[1]) for i in d["ids"] if i[0] == s]) for s in R.SAMPLES}; e = {m: np.full((n, 100), np.log(.25)) for m in seldon().EIGHT}; [e[m].__setitem__((d["who"] == s, slice(1, None)), P[s][m]) for s in R.SAMPLES for m in e]; more["the eight older models"] = list(e.values())
    for m, base in {"GUESS": [G, same, chance], "AVERAGE": [L["AVERAGE"], same, chance], "TOGETHER": [L["TOGETHER"], same, chance], **({} if "GUESS" in reader else {reader: [x, same, chance]})}.items():
        for k, extra in more.items(): u, v = mix(base + extra, fold), mix(base, fold); say(f"  {k} to {m}: {tell(u[0], v[0])}; share {u[1][3:].sum():.0%}")
    say(f"\nWHERE DOES {reader} GAIN over the softened GUESS?"); g = x - L["GUESS, softened"]; run = np.ones((n, 100), int); ch = d["ch"]
    for t in range(1, 100): run[:, t] = np.where(ch[:, t] == ch[:, t - 1], run[:, t - 1] + 1, 1)
    r_, T = np.c_[np.zeros(n), run[:, :-1]], np.broadcast_to(np.arange(1, 101), (n, 100))
    for k, m in (("choices 2 to 10", (T > 1) & (T < 11)), ("choices 11 to 33", (T > 10) & (T < 34)), ("choices 34 to 66", (T > 33) & (T < 67)), ("choices 67 to 100", T > 66), ("the choice before was a move to another deck", r_ == 1), ("the choice before was a stay", r_ > 1)): say(f"    {k:42s}{g[m].mean():+.4f} per choice")
    say("\nTHE VERDICTS"); fine = exact and enough and F["fixed"] < 1.96 and F["wanders"] > 3; say(f"  method exact enough: {'yes' if exact else 'NO'}; enough draws behind the groups (middle 100 or more): {'yes' if enough else 'NO'}; not fooled by people with fixed numbers: {'yes' if F['fixed'] < 1.96 else 'NO'} (z {F['fixed']:.2f}); finds people who wander: {'yes' if F['wanders'] > 3 else 'NO'} (z {F['wanders']:.2f})"); say(f"  THE READER FOR STEP 2: {reader}" + ("" if fine else ". BUT A CHECK FAILED: look at it before step 2"))
def check():
    """The equations against script 149; the method against plain counting over very many draws."""
    rng = np.random.default_rng(1); ch, net = rng.integers(0, 4, (6, 100)), rng.choice([100., 50, -200, -1150, 0, 25], (6, 100)); ch[:, 1:] = np.where(rng.random((6, 99)) < .5, ch[:, :-1], ch[:, 1:]); X = rng.normal(0, 1.2, (6, Q)); old = np.zeros_like(X); old[:, IX] = X; a = np.array(R.tools(ALL)[2](old, ch, net)); b = []
    for i in range(6):
        d = facts(ch[i], net[i]); s = begin(jnp.asarray(X[i], F32)); o = []
        for t in range(100): s, l = step(jnp.asarray(X[i], F32), s, {k: v[t] for k, v in d.items()}); o.append(float(l))
        b.append(o)
    gap = np.abs(a - np.array(b)).max(); print(f"  {'PASS' if gap < 2e-3 else 'FAIL'}  the same chances as script 149, largest gap {gap:.1e}"); ok = gap < 2e-3
    x0 = R.N.to_x(R.limits(ALL)[2], *R.limits(ALL)[:2]); mu, S = x0[IX][None], np.diag(np.full(Q, .6)) + .1; one_, two_ = pack(np.zeros(1), mu, S[None]), pack(np.log([.5, .5]), np.r_[mu - .6, mu + .6], np.stack([S, S])); cards = [np.array([[100, 0]] * 5 + [[100, v] for v in (150, 200, 250, 300, 350)]), np.array([[100, 0]] * 9 + [[100, 1250]]), np.array([[50, 0]] * 5 + [[50, 50]] * 5), np.array([[50, 0]] * 9 + [[50, 250]])]
    y = np.zeros((4, Q)); y[:, IX] = mu + rng.normal(size=(4, Q)) @ np.linalg.cholesky(S).T; ch, win, loss, _ = R.play(ALL, R.natural(ALL, y), cards, rng); net = win - loss; T, m, runs = 25, 20000 if TEST else 200000, 4 if TEST else 10; replay = jax.jit(lambda x, d: jax.vmap(lambda x: jax.lax.scan(lambda s, e: step(x, s, e), begin(x), d)[1])(x))
    for i in range(4):
        g, side = (one_, 0.) if i < 2 else (two_, .6); d = {k: v[:T] for k, v in facts(ch[i], net[i]).items()}; tot = np.zeros((runs, T))
        for r in range(runs): x = mu + side * rng.choice([-1, 1], (m, 1)) + rng.normal(size=(m, Q)) @ np.linalg.cholesky(S).T; tot[r] = np.exp(np.asarray(replay(jnp.asarray(x, F32), d), float).cumsum(1)).mean(0)
        plain, e0 = np.log(tot.mean(0)[-1]), tot[:, -1].std() / tot[:, -1].mean() / np.sqrt(runs); u = np.array([np.asarray(average(d, g, key_("c", i, k), DRAWS)[0], float).sum() for k in range(8)]); e = u.mean() - plain; se = np.hypot(e0, u.std() / np.sqrt(8)); good = abs(e) < max(4 * se, .02); ok &= good; print(f"  {'PASS' if good else 'FAIL'}  person {i + 1}, {1 if i < 2 else 2} kind(s), {T} choices, AVERAGE: {u.mean():.3f}, plain counting {plain:.3f}, difference {e:+.3f} (its error {se:.3f}); one run wobbles by {u.std():.3f}")
    for m, l, g, k_ in (("all", 20., one_, 1), ("all", 160., one_, 1), ("pulls", 40., two_, 2), ("pulls", 160., one_, 1)):
        gaps = []
        for i in range(4): d = facts(ch[i], net[i]); u = [np.asarray(drift(d, g, (l, 1.), moves(m), key_("w", m, i, k, l), WANDER), float).sum() for k in range(3)]; gaps.append(np.mean(u) - np.mean([np.asarray(drift(d, g, (l, 1.), moves(m), key_("big", m, i, k, l), 8 * WANDER), float).sum() for k in range(2)]))
        wob = np.std(gaps, ddof=1) / 2; good = abs(np.mean(gaps)) < (.8 if TEST else .1) + 2 * wob; ok &= good; print(f"  {'PASS' if good else 'FAIL'}  DRIFT, {m}, half-life {l:.0f}, {k_} kind(s), 100 choices: {WANDER} draws against {8 * WANDER}: {np.mean(gaps):+.3f} on average over 4 people, its error {wob:.3f} ({', '.join(f'{v:+.2f}' for v in gaps)})")
    g = one_
    for i in range(2): d = facts(ch[i], net[i]); t0 = time.time(); average(d, g, key_(i), DRAWS)[0].block_until_ready(); t1 = time.time(); average(d, g, key_(i, 1), DRAWS)[0].block_until_ready(); t2 = time.time(); drift(d, g, (20., 1.), moves("all"), key_(i), WANDER).block_until_ready(); t3 = time.time(); drift(d, g, (20., 1.), moves("all"), key_(i, 2), WANDER).block_until_ready(); print(f"  seconds for one person: average {t2 - t1:.1f} (first time {t1 - t0:.0f}), drift {time.time() - t3:.1f}")
    print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    if "check" in sys.argv: sys.exit(0 if check() else 1)
    o = os.path.join(OUT, "reader.txt"); 
    if os.path.exists(o): sys.exit(f"{o} exists.")
    os.makedirs(WORK, exist_ok=True); t0 = time.time(); d = people()
    with open(os.path.join(OUT, "locked.txt"), "w") as h: h.write(f"The {len(d['shut'])} people who are locked away until the end of the search (scripts 151 and 152). Places in the order of script 149, seed {SEED}\nSHA-256 {hashlib.sha256(' '.join(map(str, d['shut'])).encode()).hexdigest()}\n" + " ".join(map(str, d["shut"])) + "\n")
    with mp.get_context("spawn").Pool(CORES) as pool:
        def go(jobs):
            for i, (n, a, m) in enumerate(pool.imap_unordered(work, jobs, 1), 1): print(f"  {n} {a}: {m:.1f} minutes ({i}/{len(jobs)}); {(time.time() - t0) / 60:.0f} in all", flush=True) if m > .05 else None
        go([(guess_job, k) for k in range(FOLDS)]); go([(draws_job, (0, c)) for c in range(CHUNKS)]); wide(1); go([(draws_job, (1, c)) for c in range(CHUNKS)]); go([(choose_group, k) for k in range(FOLDS)]); go([(fake_people, k) for k in ("fixed", "wanders")])
        go([(read_job, (c, 0)) for c in range(CHUNKS)] + [(read_job, (c, 1)) for c in range(0, CHUNKS, 4)] + [(fake_job, (k, c)) for k in ("fixed", "wanders") for c in range(CHUNKS)])
    text = []; report(lambda x="": (text.append(x), print(x, flush=True))); text.append(f"\n{(time.time() - t0) / 60:.0f} minutes.")
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
