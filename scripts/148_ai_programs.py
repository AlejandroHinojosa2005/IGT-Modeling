#!/usr/bin/env python3
"""The law against the programs that DeepMind's AI wrote for the same game (Eckstein et al., 2026; Test 1 of paper 4). Exploration, written December 30, 2026, after Test 1 was scored and before this run. The law stays as it is.

The programs, written again from the listings in the papers (both CC BY 4.0)
  Castro et al. (2025), bioRxiv 2025.02.05.636732: the best human program (H.1) and the hand-written rule that it was compared with (F.1)
  Kasenberg et al. (2026), bioRxiv 2026.05.18.725921, Appendix A.1: fit only, run 1; simplified, high floor, run 1; medium floor, run 2; low floor, run 1; the program that the authors put together by hand from the AI's ideas
  Their best one (fit only, run 2, 62.1%) is not printed. The best printed one is fit only, run 1 (61.9%)
  Slips in the listings are kept, because the printed scores belong to them. One matters: the hand-written rule in F.1 gives its pull to the choice BEFORE the last one (the state is read before the new choice is written into it). It is
  played as printed, and repaired (a pull to the last choice, as in the paper of Eckstein et al.)

Two ways to play
  THEIR WAY   every person gets own numbers, fitted to half of the person's blocks (1st, 3rd, 5th or 2nd, 4th) and judged on the other half, and the other way round. As in the papers: the largest likelihood, no limit on the numbers, starts drawn from -2 to 2, two halves. Ours: Adam, 16 starts.
              The law beside them: nothing fitted, once without any knowledge of the person, and once told by the same half of the person's blocks how often the person plays like which of the law's three kinds (nothing is fitted for that either)
  OUR WAY     nobody is judged by numbers that were fitted to them: the five groups of Test 1. Every program gets as many kinds of player as it takes to have at least 99 numbers, trained like the law's rivals in Test 1 (72,000 steps)
Before the first choice of a block every model says 1/4. The programs never say anything there; it is the same for all. Half of the 862 people were used to write the programs, and nobody can tell which half from the file. That helps the programs

THE MEASURE is DeepMind's: exp(mean log chance) of a person, in points of 100, mean over people. A lead is the mean of the people's differences in it, z = that mean over its standard error, and |z| > 1.96 decides (two-sided, 5%). The lead in nats per
choice stands beside it, described: there, single people for whom a program's own numbers fail on the other half can weigh very much.

RULES, set before the run
  1  THE COPIES ARE RIGHT if, played their way, the hand-written rule scores within 1 point of the printed 56.1 (other people: half of ours), and every program's gain over it is within 0.5 points of the printed gain: best 2025 program +5.2,
     fit only +5.8, high +5.7, medium +4.9, low +3.8, by hand +4.6 (printed errors of such gains: about 0.15). A program that misses is named, and no claim is made about it. Every choice counts, the first of a block with 1/4
  2  AS EACH OF THEM STANDS: the law, nothing fitted and without knowledge of the person, against the best printed program (fit only, run 1) with own numbers for every person
  3  TOLD ABOUT THE PERSON: the law that was told the person's kinds by the same blocks, against the same program. Both use the same blocks, but not in the same way: ten free numbers there, the shares of three kinds here
  4  OUR WAY, described: the law fitted there, and the law with nothing fitted, against the program with kinds that predicts the validation people best in each group. The programs were not made for this
  5  THE SLIP, described: how much of the AI's lead over the hand-written rule is left when the rule's pull is repaired
All other pairs stand in the tables and are described.

  ~/.venvs/p4/bin/python scripts/148_ai_programs.py          # if it stops, run it again: finished parts are kept, those of another version of this script are not used
Writes output/ai_programs/summary.txt. Reads data-raw/p4_exam1.csv, so Alejandro runs it. Needs script 132 and output/p4/exam/exam1. AI_TEST=folder: a test of the script on made-up people.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, hashlib, importlib.util, multiprocessing as mp, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
s_ = importlib.util.spec_from_file_location("p4exam", os.path.join(HERE, "132_p4_exam.py")); X = importlib.util.module_from_spec(s_); sys.modules["p4exam"] = X; s_.loader.exec_module(X); jax, jnp = X.jax, X.jnp; sg, sp, A = jax.nn.sigmoid, jax.nn.softplus, jnp.array
TEST = os.environ.get("AI_TEST"); RAW = os.path.join(TEST, "people.csv") if TEST else os.path.join(ROOT, "data-raw", "p4_exam1.csv"); MODELS = os.path.join(TEST, "models") if TEST else os.path.join(ROOT, "output", "p4", "exam", "exam1", "models"); OUT = os.path.join(TEST, "ai_programs") if TEST else os.path.join(ROOT, "output", "ai_programs")
STARTS, STEPS, LR, CHUNKS = (3, 60, .05, 2) if TEST else (16, 2000, .05, 16); HOW = dict(steps=20, again=1, numbers=1) if TEST else dict(steps=2000, again=11, numbers=99); K, Z95, FOLDS = 4, 1.96, X.FOLDS; CORES = max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 2)), 16))
WORK = os.path.join(OUT, "parts_" + hashlib.sha256((repr((STARTS, STEPS, LR, CHUNKS, HOW))).encode() + open(os.path.abspath(__file__), "rb").read()).hexdigest()[:10])

# ------------------------------------------------------------------ the programs: begin(p) gives the state before the first choice; go(p, c, r, s) takes choice and reward (0 to 1), gives the scores for the next choice and the new state
me = lambda c: jax.nn.one_hot(c, K); every = lambda x: jnp.full(K, x)
def hand_go(repaired):
    def go(p, c, r, s):
        q, last = s; m = me(c); q = jnp.where(m > 0, sg(p[1]) * (r - q) + q, q * sg(p[2])); return p[0] * (q + p[3] * (m if repaired else last)), (q, m)
    return go
hand_begin = lambda p: (jnp.zeros(K), jnp.zeros(K))
def best25_begin(p): p = jnp.clip(p, -5, 5); return every(jnp.clip(sp(p[2]), .01, .99)), jnp.zeros(K), 0., jnp.clip(sg(p[3]), .01, .99), jnp.zeros(K)          # values, last choice (all 0 = none yet), choices since the last switch, "exploration rate", number of choices
def best25_go(p, c, r, s):
    p = jnp.clip(p, -5, 5); beta, lapse, fade = jnp.clip(sp(p[0]), .01, 20), jnp.clip(sg(p[1]), .01, .99), jnp.clip(sg(p[4]), .01, .99); gamma, temp, beta_p = sp(p[9]), jnp.clip(sp(p[9]) + 1e-6, 1e-6, 100), sp(p[9])          # the listing asks for numbers 10 to 12; there are ten numbers, so jax takes the last one
    q, old, since, e, n = s; m = me(c); same = (m * old).sum(); q = jnp.where(m > 0, r - gamma * (1 - r), q); since = jnp.where(same > 0, since + 1, 0.); e = e * (1 - 1e-3); n = n + m; q = ((1 - e) * q + e * q.mean()) * fade
    out = jnp.log((1 - lapse) * jax.nn.softmax(beta * q / temp + beta_p * jnp.log(1 + n)) + lapse / 4); out = out + m * (same * sp(p[7]) + (1 - same) * p[8]) + p[5] * old + p[6] * me((c + 2) % 4) + m * jnp.log(since + 1); return out, (q, m, since, e, n)
def low_begin(p): return every(sg(p[0])), every(sg(p[5]))
def low_go(p, c, r, s):
    q, h = s; m = me(c); q = q + jnp.where(m > 0, sg(p[1]), sg(p[3])) * (r - q); h = jnp.where(m > 0, (1 - sg(p[4])) * h + sg(p[4]), 0.); return 10 * sg(p[2]) * q + 10 * sg(p[6]) * h, (q, h)
def medium_begin(p): return every(sg(p[1])), every(sg(p[8])), jnp.zeros(K), .5
def medium_go(p, c, r, s):
    learn, _, fade, stick, fade_me, w, back, learn_u, _, beta = sg(p[:10]); q, u, h, level = s; m = me(c); miss = r - (q * m).sum(); q = jnp.where(m > 0, q + learn * miss, q + back * ((level - miss) - q)); u = u + jnp.where(m > 0, learn_u * (jnp.abs(miss) - u), .01)
    h = h * (1 - jnp.where(m > 0, fade_me, fade)) + m; level = level + back * (r - level); return 10 * beta / (1 + w * u) * q + stick * h, (q, u, h, level)
def high_begin(p): return every(sg(p[0])), every(sg(p[6])), sg(p[0]), jnp.zeros(K)
def high_go(p, c, r, s):
    q0, learn, beta, other, learn_h, fade_h, h0, pull, feel = sg(p[0]), sg(p[1]), 10 * sg(p[2]), .95 * sg(p[3]) + .025, sg(p[4]), sg(p[5]), sg(p[6]), 10 * sg(p[7]), sg(p[8]); q, h, level, late = s; m = me(c); on = m > 0
    q = q * (1 - other) + q0 * other; e = r - level; level = level + other * (1 + sp(jnp.abs(e))) * e; miss = r - (q * m).sum(); q = q + m * learn * miss; f = other * (1 + sp(jnp.abs(miss))) * (1 + sp(jnp.abs(r - q))); q = jnp.where(on, q, q * (1 - f) + level * f)
    g = jnp.clip(fade_h * (1 + sg(q - r) + 1 + jax.nn.relu(level - .5) + 1 + sp(jnp.abs(miss))), 0, 1); h = jnp.where(on, h + learn_h * sg(5 * miss) * (1 - h), h * (1 - g) + h0 * g)
    like = sg(5 * (1 - jnp.abs(q - (q * m).sum()))); late = jnp.where(on, late + learn_h * (1 + miss) * (1 - late), late * (1 - fade_h * (1 - .9 * like)))
    unsure = 1 - sg(5 * jnp.abs(q - level)); push = sp(h * pull * (1 + feel * miss) * (.5 + .5 * late) * (1 + unsure)); rel = q - level; return rel * beta * (.5 + 1.5 * sg(q.var())) * (jax.nn.relu(1 + rel) + .01) + h * push, (q, h, level, late)
def fit_begin(p): return every(sg(p[0])), every(sg(p[7])), sg(p[0]), jnp.zeros(K), 0., every(.5), 0.          # the 20th state variable is read from outside the array on the first trial, comes back as 0 and stays 0
def fit_go(p, c, r, s):
    q0, learn, beta, w0, other, learn_h, fade_h, h0, pull, feel = sg(p[0]), sg(p[1]), 10 * sg(p[2]), sg(p[3]), .95 * sg(p[4]) + .025, sg(p[5]), .95 * sg(p[6]) + .025, sg(p[7]), sp(p[8]), 5 * sp(p[9]); q, h, level, late, var, unc, upe = s; m = me(c); on = m > 0; mine = lambda x: (x * m).sum(); clip1 = lambda x: jnp.clip(x, 0., 1.)
    prior = w0 * q0 + (1 - w0) * level; q = q * (1 - .1 * other) + q0 * .1 * other; q = q * (1 - other) + prior * other
    e = r - level; level = level + clip1(other * (1 + sp(jnp.abs(e))) * (.5 + 1.5 * sg(level - .5))) * e; var = var * (1 - .5 * other) + (r - level) ** 2 * .5 * other
    a = clip1(other * .1 * (1 + sp(2 * jnp.abs(e))) * (1 + sp(10 * var))); level = level * (1 - a) + q0 * a; near = 2 - sg(5 * jnp.abs(q - level)); miss = r - mine(q); wow = 1 + sp(jnp.abs(miss))
    gone = jnp.where((r < .1) & (miss < -.2), 1 + 3 * sg(-5 * miss), 1.); rate = clip1(learn * wow * mine(near) * (1 - .5 * sg(10 * var)) * (.5 + 1.5 * mine(unc)) * gone); q = q + m * rate * miss
    f = clip1(other * (1 + .5 * (1 - late)) * (1 + .5 * near) * (1 + .5 * wow)); q = jnp.where(on, q, q * (1 - f) + level * f)
    up = learn_h * sg(5 * miss) * (1 + jnp.tanh(.5 - level)); g = clip1(fade_h * (1 + sg(5 * (r - q)) + 1 + jax.nn.relu(level - .5) + wow + 1 + sp(jnp.abs(h - h0))) * (1 + 2 * (1 - late))); h = jnp.where(on, h + up * (1 - h), h * (1 - g) + h0 * g)
    like = sg(5 * (1 - jnp.abs(q - mine(q)))); late = jnp.clip(jnp.where(on, late + clip1(learn_h * (1 + jnp.tanh(2 * miss))) * (1 - late), late * (1 - clip1(fade_h * (1 - .9 * like) * (1 + 2 * unc)))), 0., 1.)
    slow = .5 * other; less = (1 - sg(3 * jnp.abs(miss))) * (1 - .9 * sg(10 * var)); guess = mine(unc) * (1 - less); now = jnp.maximum(0., guess - jnp.where((jnp.abs(miss) < .1) & (r > .8), .2, 0.)); upe = upe + 2 * slow * (now - guess)
    v = slow * (1 - sg(5 * var)); aim = .8 * (1 - sg(5 * jnp.abs(q - level))) + .2; unc = clip1(jnp.where(on, now, unc * (1 - v) + aim * v))
    push = sp(h * pull * (1 + feel * mine(late) * sg(miss)) * (.5 + .5 * late) * (2 - sg(5 * jnp.abs(q - level)))); rel = q - level; wild = sg(5 * unc.mean() + 5 * var - 5)
    b = beta * jnp.clip(1 - .5 * wild * (1 + sp(2 * jnp.abs(upe))), .1, 2.); each = b * (.5 + 1.5 * sg(q.var())) * (jax.nn.relu(1 + rel - rel.max()) + .01) * jnp.clip(1 - .5 * wild, .1, 2.); pr = jax.nn.softmax(q * b); ent = -(pr * jnp.log(pr + 1e-9)).sum() / jnp.log(4.)
    return rel * each + h * push * (.5 + ent) * (1 - .5 * sg(2 * jnp.abs(miss))) + (unc + var) * unc.mean() ** 2, (q, h, level, late, var, unc, upe)
def byhand_begin(p): return every(sg(p[0])), jnp.zeros(K), sg(p[0])
def byhand_go(p, c, r, s):
    q, h, level = s; m = me(c); a = .9 * sg(p[2]) + .1; level = level + a * (r - level); q = jnp.where(m > 0, r, q + a * (level - q)); h = jnp.where(m > 0, jnp.minimum(h + 1, 5.) * sg(p[3]), h * (.95 * sg(p[4]) + .025) * (1 - h / 5)); rel = q - level; return 10 * sg(p[1]) * (sp(rel + 1) + .01) * rel + p[5] * h, (q, h, level)
HAND, HAND2, BEST25, FIT, HIGH, MEDIUM, LOW, BYHAND = "hand-written rule, as printed", "hand-written rule, repaired", "AI 2025, best program", "AI 2026, fit only, run 1", "AI 2026, high floor, run 1", "AI 2026, medium floor, run 2", "AI 2026, low floor, run 1", "AI 2026, put together by hand"
PROG = {HAND: (hand_begin, hand_go(False), 4), HAND2: (hand_begin, hand_go(True), 4), BEST25: (best25_begin, best25_go, 10), FIT: (fit_begin, fit_go, 10), HIGH: (high_begin, high_go, 9), MEDIUM: (medium_begin, medium_go, 10), LOW: (low_begin, low_go, 7), BYHAND: (byhand_begin, byhand_go, 6)}
PRINTED = {HAND: 56.1, BEST25: 60.93, FIT: 61.88, HIGH: 61.78, MEDIUM: 61.03, LOW: 59.88, BYHAND: 60.68}; OURS = (FIT, HIGH, MEDIUM, BEST25, BYHAND, LOW)
def block(name, p, c, y, seen):
    """One block: log chances of the four options before every choice. A missed trial changes nothing. What the high-floor program remembers is held between -50 and 50: with extreme numbers it runs away to infinity."""
    begin, go, _ = PROG[name]; f = p.dtype; y = y.astype(f); keep = lambda on, a, b: jax.tree_util.tree_map(lambda u, v: jnp.where(on, u, v).astype(f), a, b)
    def one(s, t): ch, r, on = t; state, out = s; o, new = go(p, ch, r, state); new = jax.tree_util.tree_map(lambda v: jnp.clip(v, -50., 50.), new) if name == HIGH else new; return keep(on > 0, (new, jax.nn.log_softmax(o)), (state, out)), out
    first = jax.tree_util.tree_map(lambda x: jnp.asarray(x, f), (begin(p), every(-jnp.log(4.)))); return jax.lax.scan(one, first, (c, y, seen))[1]
def as_model(name): return (lambda p, d, K_: jax.vmap(lambda c, y, on: block(name, p["x"], c, y, on))(d["choice"], d["gain"] - d["loss"], d["seen"])), (lambda k: dict(x=jax.random.uniform(k, (PROG[name][2],), minval=-2., maxval=2.)))
X.R6.ONE.update({n: as_model(n) for n in PROG})          # so that the functions of script 126 can fit them with several kinds of player

# ------------------------------------------------------------------ the people
@functools.lru_cache(1)
def raw(): return X.read(RAW)[K]
@functools.lru_cache(1)
def whole():
    """Everybody: people x blocks x trials, points from 0 to 1; half: 0 or 1 for the blocks that a person played, in their order; -1 for none."""
    d = X.pack(raw(), np.arange(len(raw()["who"])), 100.); R = d["rounds_each"]; q = {k: d[k].reshape(-1, R, d[k].shape[1]) for k in ("choice", "seen", "score")}; q["y"] = (d["gain"] - d["loss"]).reshape(q["seen"].shape); live = q["score"].sum(-1) > 0; q["half"] = np.where(live, (np.cumsum(live, 1) - 1) % 2, -1); return q
def halves(people):
    """The blocks of half 0 and of half 1, each in as many rows as the fullest half has, and where they came from."""
    w = whole(); out = []
    for h in (0, 1):
        at = [np.flatnonzero(w["half"][i] == h) for i in people]; n = max(1, max(len(a) for a in at)); row = np.array([np.r_[a, np.full(n - len(a), -1)] for a in at], int); ok = row >= 0; i = np.asarray(people)[:, None]; out.append(({k: np.where(ok[..., None], w[k][i, row], 0) for k in ("choice", "y", "seen", "score")}, row))
    return out

# ------------------------------------------------------------------ their way: own numbers for every person
@functools.partial(jax.jit, static_argnums=0)
def own_losses(name, x, d):
    """x: people x numbers; d: people x blocks x trials."""
    lp = jax.vmap(lambda p, c, y, on: jax.vmap(lambda a, b, e: block(name, p, a, b, e))(c, y, on))(x, d["choice"], d["y"], d["seen"]); return -jnp.take_along_axis(lp, d["choice"][..., None], -1)[..., 0] * d["score"]
@functools.partial(jax.jit, static_argnums=0)
def fit_people(name, x, d):
    """All starts at once. x: starts x people x numbers. Each person and start walks alone: own step, own best moment."""
    n = jnp.maximum(d["score"].sum((1, 2)), 1); f = lambda x: jax.vmap(lambda q: own_losses(name, q, d).sum((1, 2)) / n)(x); ok = lambda v: jnp.where(jnp.isfinite(v), v, jnp.inf)
    def one(s, i):
        x, m, v, bx, bl = s; (_, l), g = jax.value_and_grad(lambda x: (lambda l: (jnp.where(jnp.isfinite(l), l, 0.).sum(), l))(f(x)), has_aux=True)(x); g = jnp.where(jnp.isfinite(g), g, 0.); size = jnp.sqrt((g ** 2).sum(-1, keepdims=True)); g = g * jnp.minimum(1., 1 / (size + 1e-9)); better = ok(l) < bl; bx, bl = jnp.where(better[..., None], x, bx), jnp.where(better, l, bl)
        m, v = .9 * m + .1 * g, .999 * v + .001 * g * g; t = i + 1.; return (x - LR * jnp.minimum(1., 2 * (1 - i / STEPS)) * (m / (1 - .9 ** t)) / (jnp.sqrt(v / (1 - .999 ** t)) + 1e-8), m, v, bx, bl), None
    z = jnp.zeros_like(x); (x, _, _, bx, bl), _ = jax.lax.scan(one, (x, z, z, x, jnp.full(x.shape[:2], jnp.inf)), jnp.arange(STEPS, dtype=x.dtype)); l = ok(f(x)); better = l < bl; return jnp.where(better[..., None], x, bx), jnp.where(better, l, bl)
def their_way(a):
    _, name, part = a; f = os.path.join(WORK, f"their_{list(PROG).index(name)}_{part}.pkl"); t0 = time.time()
    if os.path.exists(f): return a, 0.
    X.digits(False); people = np.array_split(np.arange(len(raw()["who"])), CHUNKS)[part]; H = halves(people); w = whole(); L = np.zeros((len(people),) + w["seen"].shape[1:], np.float32); sure = []
    for h in (0, 1):
        tr, (te, row) = {k: jnp.asarray(v) for k, v in H[h][0].items()}, H[1 - h]; x = jax.random.uniform(jax.random.PRNGKey(148 * 1000 + 10 * part + h), (STARTS, len(people), PROG[name][2]), minval=-2., maxval=2.); x, l = map(np.asarray, fit_people(name, x, tr)); i = l.argmin(0); best = x[i, np.arange(len(people))]; sure.append((l < l.min(0) + 1e-3).sum(0))
        out = np.asarray(own_losses(name, jnp.asarray(best), {k: jnp.asarray(v) for k, v in te.items()}))
        for j in range(len(people)): on = row[j] >= 0; L[j, row[j][on]] = out[j][on]
    jax.clear_caches(); X.put(dict(L=L, people=people, sure=np.stack(sure)), f); return a, (time.time() - t0) / 60

# ------------------------------------------------------------------ our way: kinds of player, numbers from other people
def one_kind(p, h): share = jnp.where(jnp.arange(len(p["share"])) == h, 0., -1e9); return {**p, "share": share}
def groups(fold): g = X.deal(raw()); return np.flatnonzero((g != fold) & (g != (fold + 1) % FOLDS)), np.flatnonzero(g == (fold + 1) % FOLDS), np.flatnonzero(g == fold)
def our_way(a):
    _, name, fold = a; f = os.path.join(WORK, f"our_{list(PROG).index(name)}_{fold}.pkl"); t0 = time.time()
    if os.path.exists(f): return a, 0.
    X.digits(True); R6 = X.R6; n = R6.many(name, HOW["numbers"]); tr, va, te = (X.plain(X.pack(raw(), g, 100.)) for g in groups(fold)); p, _ = R6.fair_fit(name, n, tr, va, None, HOW["steps"], HOW["again"], os.path.join(WORK, f"way_{list(PROG).index(name)}_{fold}.pkl")); p = R6.wide(p); run = R6.model(name, n)[0]; L = [X.M.losses(run, p, d) for d in (va, te)]
    each = np.stack([np.asarray(X.M.losses(run, one_kind(p, h), te), np.float32) for h in range(n)]); jax.clear_caches(); X.put(dict(va=float(np.asarray(L[0], float).sum()), L=np.asarray(L[1], np.float32), each=each, share=np.asarray(p["share"]), kinds=n), f); return a, (time.time() - t0) / 60
def the_law(a):
    """The law of Test 1, played again, each kind alone, and checked against the saved sums."""
    fold = a[2]; f = os.path.join(WORK, f"law_{fold}.pkl"); t0 = time.time()
    if os.path.exists(f): return a, 0.
    r = lambda *b: X.get(os.path.join(MODELS, re.sub(r"[^\w.-]+", "-", "_".join(map(str, b))) + ".pkl")); te, who = X.group(raw(), fold)[2:]; assert list(who) == list(raw()["who"][groups(fold)[2]]); law = X.get(os.path.join(X.FROZEN, "law.pkl")); tree, out, bad = X.tree, {}, []; assert law["kind"] == "rule"
    small = os.path.join(X.BASE, "small_law", "small_law.pkl"); S = {LAW: (X.law_run(law), law["p"], r("nothing fitted", K, fold, "law", 0)["judged"])}; q = min((r("fitted", K, fold, "law", s) for s in range(X.HOW["refits"]) if os.path.exists(os.path.join(MODELS, f"fitted_{K}_{fold}_law_{s}.pkl"))), key=lambda v: v["va"]); S[LAWFIT] = (X.law_run(law), q["p"], q["judged"])
    if os.path.exists(small): s = X.get(small); S[SMALL] = (X.S9.runner(s["kind"], s["way"]), s["p"], None)
    for name, (run, p, saved) in S.items():
        X.digits(True); p = tree(jnp.asarray, p); L = X.S9.losses(run, p, te); n = len(p["rest"]["share"]); each = np.stack([np.asarray(X.S9.losses(run, {**p, "rest": one_kind(p["rest"], h)}, te), np.float32) for h in range(n)]); d = 0. if saved is None else float(np.abs(X.per(L, te) - saved).max()); out[name] = dict(L=np.asarray(L, np.float32), each=each, share=np.asarray(p["rest"]["share"], float))
        if d > .05: bad.append(f"{name}, group {fold + 1}: {d:.3f}")
        w = whole(); g = groups(fold)[2]; sh = (len(g),) + w["seen"].shape[1:]; back = told(each.reshape((n,) + sh), out[name]["share"], np.full(sh[:2], -9)) * w["score"][g]; d = np.abs(back - out[name]["L"].reshape(sh)).max()
        if d > 2e-3: bad.append(f"{name}, group {fold + 1}: the kinds put together again differ by {d:.4f}")
    jax.clear_caches(); X.put(dict(out=out, bad=bad), f); return a, (time.time() - t0) / 60
LAW, LAWFIT, SMALL = "the law, nothing fitted", "the law, fitted there to other people", "the small law, nothing fitted"
def job(a): return {"their": their_way, "our": our_way, "law": the_law}[a[0]](a)
def told(each, share, half):
    """The loss of every choice when the other half of the person's blocks has told how often the person was which kind. Every block of the other half gives the chances of the three kinds in that block; the prior of a new block is the mean of these and of
    the usual share of the kinds, which counts like one block. So a person may be another kind in another block. each: kinds x people x blocks x trials; half: -9 = nothing is known."""
    lse = lambda v: (lambda m: m[0] + np.log(np.exp(v - m).sum(0)))(v.max(0, keepdims=True)); each = np.asarray(each, float); lp = share - lse(share[:, None])[0]; one = lp[:, None, None] - each.sum(-1); one = np.exp(one - lse(one)[None])
    other = np.stack([half == 1, half == 0], 0).astype(float); prior = np.stack([(np.exp(lp)[:, None] + (one * o[None]).sum(-1)) / (1 + o.sum(-1)) for o in other], -1); mine = np.where(half >= 0, half, 0); w = np.log(np.take_along_axis(prior, mine[None].repeat(len(each), 0), -1)); w = np.where(half[None] >= 0, w, lp[:, None, None])
    run = w[..., None] - np.concatenate([np.zeros_like(each[..., :1]), np.cumsum(each, -1)[..., :-1]], -1); return -(lse(run - each) - lse(run))
def main():
    o = os.path.join(OUT, "summary.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    os.makedirs(WORK, exist_ok=True); S = []; say = lambda x="": (S.append(x), print(x, flush=True)); t0 = time.time(); jobs = [("law", "", f) for f in range(FOLDS)] + [("our", n, f) for n in OURS for f in range(FOLDS)] + [("their", n, c) for n in sorted(PROG, key=lambda n: n not in (FIT, HIGH)) for c in range(CHUNKS)]; print(f"{len(jobs)} parts on {CORES} cores", flush=True)
    with mp.get_context("spawn").Pool(CORES) as pool:
        list(pool.imap_unordered(job, jobs[:FOLDS], 1)); bad = [b for f in range(FOLDS) for b in X.get(os.path.join(WORK, f"law_{f}.pkl"))["bad"]]
        if bad: pool.terminate(); sys.exit("The law does not play as it did in Test 1: " + "; ".join(bad))
        for i, (a, m) in enumerate(pool.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {a[0]} {a[1]} {a[2] + 1}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    w = whole(); score, half = w["score"].astype(float), w["half"]; P = len(score); shape = score.shape; L, sure = {}, {}
    def spread(parts, axis=0): v = np.zeros(((parts[0].shape[0],) if axis else ()) + shape, np.float64); [v.__setitem__((slice(None), g) if axis else g, np.asarray(q).reshape(((q.shape[0],) if axis else ()) + (len(g),) + shape[1:])) for q, g in zip(parts, (groups(f)[2] for f in range(FOLDS)))]; return v
    law = [X.get(os.path.join(WORK, f"law_{f}.pkl")) for f in range(FOLDS)]
    KNOWS = ", kinds of the person known"
    for name in law[0]["out"]:
        L[name] = spread([q["out"][name]["L"] for q in law]); T = np.zeros(shape)
        for f, q in enumerate(law): g = groups(f)[2]; T[g] = told(q["out"][name]["each"].reshape((-1, len(g)) + shape[1:]), q["out"][name]["share"], half[g])
        L[name + KNOWS] = T * score
    for n in PROG: q = [X.get(os.path.join(WORK, f"their_{list(PROG).index(n)}_{c}.pkl")) for c in range(CHUNKS)]; L[n] = np.concatenate([v["L"] for v in q]).astype(float); sure[n] = np.concatenate([v["sure"] for v in q], 1)
    our = {n: [X.get(os.path.join(WORK, f"our_{list(PROG).index(n)}_{f}.pkl")) for f in range(FOLDS)] for n in OURS}; best = [min(OURS, key=lambda n: our[n][f]["va"]) for f in range(FOLDS)]; WITH, BEST = ", kinds of player", "THE BEST AI PROGRAM WITH KINDS"
    for n in OURS: L[n + WITH] = spread([q["L"] for q in our[n]])
    L[BEST] = spread([our[n][f]["L"] for f, n in enumerate(best)]); fair = (half >= 0).sum(1) >= 2; use = fair[:, None, None] * score; N = use.sum((1, 2)); keep = N > 0; per = {k: (v * use).sum((1, 2))[keep] for k, v in L.items()}; late = use.copy(); late[..., 0] = 0; M = late.sum((1, 2))[keep]; per2 = {k: (v * late).sum((1, 2))[keep] for k, v in L.items()}; N = N[keep]
    pts = {k: 100 * np.exp(-v / N) for k, v in per.items()}; e = lambda k: pts[k].mean()
    def lead(a, b): """Points, z, share of the people, nats per choice, z of the nats.""" ; d = pts[a] - pts[b]; q = per[b] - per[a]; return d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), (d > 0).mean(), q.sum() / N.sum(), q.sum() / (q.std(ddof=1) * np.sqrt(len(q)))
    way = lambda a, b: (lambda q: f"{q[0]:+.2f} points, z = {q[1]:.1f}, better for {q[2]:.0%} of the people ({q[3]:+.4f} nats per choice, z = {q[4]:.1f})")(lead(a, b)); who = lambda a, b: (lambda z: "THE LAW PREDICTS BETTER" if z > Z95 else "THE PROGRAM PREDICTS BETTER" if z < -Z95 else "NO DIFFERENCE THAT CAN BE SEEN")(lead(a, b)[1])
    say(f"The law against the programs that DeepMind's AI wrote. {time.strftime('%Y-%m-%d %H:%M')}. Exploration after Test 1 was scored" + (". A TEST OF THE SCRIPT ON MADE-UP PEOPLE" if TEST else "")); say(f"{len(N)} people with two blocks or more ({int((~fair).sum())} left out), {int(N.sum())} choices")
    head = lambda t: say(f"\n{t}\n  {'':62s}{'nats per':>10s}{'score over':>12s}{'without first':>15s}{'printed':>10s}\n  {'':62s}{'choice':>10s}{'people':>12s}{'choices':>15s}{'':>10s}"); row = lambda k, extra="": say(f"  {k:62s}{per[k].sum() / N.sum():>10.4f}{100 * np.exp(-per[k] / N).mean():>12.2f}{100 * np.exp(-per2[k] / M).mean():>15.2f}{PRINTED.get(k, ''):>10}{extra}")
    head("THEIR WAY: own numbers for every person, from half of the person's blocks"); [row(n, f"   {np.median(sure[n][:, fair]):.0f} of {STARTS} starts agree") for n in PROG]; [(row(n), row(n + KNOWS)) for n in (LAW, SMALL) if n in L]; say("  The printed scores are for about 431 people, half of these; the networks of Kasenberg et al. reach 62.74 there")
    head("OUR WAY: numbers from other people only"); [row(n + WITH, f"   x{our[n][0]['kinds']}") for n in OURS]; row(BEST); [row(n) for n in (LAW, SMALL, LAWFIT) if n in L]; say("  best on the validation people, group by group: " + "; ".join(best)); say("  Beside it, told the kinds of the person by the other blocks: "); row(LAWFIT + KNOWS)
    base = {BEST25: 55.77}; off = [f"{n}: gain {e(n) - e(HAND):.1f}, printed {PRINTED[n] - base.get(n, PRINTED[HAND]):.1f}" for n in PRINTED if n != HAND and abs(e(n) - e(HAND) - (PRINTED[n] - base.get(n, PRINTED[HAND]))) > .5] + ([f"{HAND}: {e(HAND):.1f}, printed {PRINTED[HAND]}"] if abs(e(HAND) - PRINTED[HAND]) > 1 else [])
    say("\nTHE VERDICTS"); say("  1 " + ("THE COPIES ARE RIGHT: the hand-written rule and every gain over it are as printed" if not off else "NOT ALL COPIES GIVE THE PRINTED SCORES. No claim about: " + "; ".join(off))); say(f"  2 AS EACH OF THEM STANDS: {who(LAW, FIT)}. The law, nothing fitted, person unknown, against {FIT}, own numbers for every person: {way(LAW, FIT)}")
    say(f"  3 TOLD ABOUT THE PERSON: {who(LAW + KNOWS, FIT)}. The law, kinds of the person known: {way(LAW + KNOWS, FIT)}"); say(f"  4 OUR WAY, described, against the best program with kinds: the law, fitted there: {way(LAWFIT, BEST)}; the law, nothing fitted: {way(LAW, BEST)}")
    if any(o_.startswith((FIT, HAND)) for o_ in off): say(f"    VERDICTS 2, 3 AND 5 ARE NO CLAIMS: our copy of {FIT} or of the hand-written rule misses what is printed")
    say(f"  5 THE SLIP: {FIT} leads the hand-written rule by {e(FIT) - e(HAND):.1f} points as printed, and by {e(FIT) - e(HAND2):.1f} points when the pull goes to the last choice. The law, nothing fitted, against the repaired rule: {way(LAW, HAND2)}")
    say("\nEvery program, their way, against the law"); [say(f"  {n:40s} nothing fitted: {way(LAW, n)}\n  {'':40s} kinds known:    {way(LAW + KNOWS, n)}") for n in PROG]; say(f"\n{(time.time() - t0) / 60:.0f} minutes.")
    with open(o + ".part", "w") as h: h.write("\n".join(S) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
