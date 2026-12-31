#!/usr/bin/env python3
"""Supernova, step 2: which new parts does NOVA need? Exploration, written December 31, 2026, after step 1 (script 151) and before the run

STEP 1 SAID (400 open people): the person is known best when NOVA averages over all that a person's 14 numbers can still be, knows which numbers go together, and lets them wander (half-life 80 choices, 1.4 times the variance; every group of people chose
this): -0.9643 per choice against -0.9869 for one best guess. The network of six other games then adds .0028 (before: .0087). One check of step 1 failed: too few draws stood behind the learned groups (52 to 109 of 1,000 for the middle person, 100 were
asked). That can make a group prior worse, not the score too good, because nobody's score uses a group that was learned from him. Here the draws are renewed four to seven times, until 150 count
THE CANDIDATES. Each has its own numbers for every person, like all others; "last" = the deck of the choice before, all are known before the choice
  steps      memory of the step to the right (1, 2 or 3 decks further, around the corner): someone who went A, B, C is pulled to D. A mean that moves .3 of the way at every move. One number. (It is not known if the decks stood in this order on every screen)
  settle     a pull on the last deck if the person has only just moved to it. One number
  run        a pull on the last deck that grows with the log of the choices in a row there. One number
  curious    a pull on every deck by 1 / (times it was picked + 1). One number
  neglect    a pull on every deck by the log of the choices since it was last picked. One number
  outcome    a pull on the last deck after a net gain, and another one after a net loss. Two numbers
  back       a pull on the deck before the last one, if it is another deck (A, B, A). One number
  two steps  first stay or leave, then where to; the second decision has its own sharpness (nested logit; set so that the sharpness alone does not make a person leave more). One number
  time       all pulls get sharper or weaker over the 100 choices. One number
  weight     a weight on expected value (script 146 found no gain with one best guess). One number
  slips      now and then a choice at random. One number
  gears      two gears as in the law of paper 4: in the second one the last deck pulls; the gear is never seen, only believed. Three numbers
HOW A MODEL IS JUDGED. Its group (means, spreads, and how the numbers go together) is learned from four of the five groups of people, the fifth is predicted choice by choice with the DRIFT reader of step 1. All 400 people get a score this way
RULES, set before the run (differences per person, 400 people)
  1  UP: every candidate is added alone. The one with the largest gain joins if z > 3 and the gain is .001 per choice or more. Then all others are tried again on top of it, until none passes. At most six join
  2  DOWN: from what we have then, each old part is taken away alone (habit; two-step route; start value; fading of decks not chosen; curve of money; win frequency; recency; own speed of routes; own speed of momentum), and each new part too. The one that is
     missed least leaves if everything that is lost by then, against the model that UP ended with, has an upper limit (one-sided 95%) below .001 per choice. Then again, until none may leave
  3  WHAT IS LEFT IS SUPERNOVA. It is frozen with a group learned from all 400 people. Described: is drift still needed (against fixed numbers with their own spread or 1.4 times the variance, the better one); is drift only a stand-in for parts that NOVA lacks
     (made-up people of the UP model with fixed numbers, read by NOVA: does drift gain there?); what does the network still add; where does it gain; what are its numbers
  4  THE LOCKED 200 are opened once, by a command of its own, after the frozen file is committed. Two tests in this order, one-sided 5%, the second one counts only if the first one holds: (a) NOVA with the DRIFT reader against the softened best guess of script
     149: does the better way to know a person help? (b) NOVA with the new parts and all old ones (where UP ended) against NOVA, both with the DRIFT reader: do the new parts help? If no part was added, there is no test (b). Everything else is described, also
     what Supernova loses by the parts that left. These 200 are not new people for momentum and the routes. New people come after that, with a registration
Many models are tried on the same 400 people, so the gains found here are too good by a little; the 200 are for that.

  ~/.venvs/p4/bin/python scripts/152_supernova_parts.py check        # a minute or two
  ~/.venvs/p4/bin/python scripts/152_supernova_parts.py              # the search. If it stops, run it again: finished models are kept
  ~/.venvs/p4/bin/python scripts/152_supernova_parts.py open         # once: the locked people
Writes output/supernova/parts.txt, supernova.pkl and locked_result.txt. Needs script 151, its work files and those of script 149 (no file of data-raw). P4_CORES sets the cores; NOVA_TEST=folder: a small test on made-up people.
"""
import os, sys
import hashlib, importlib.util, multiprocessing as mp, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
def fresh(name): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, "151_supernova_reader.py")); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
S = fresh("reader"); np, jax, jnp, F32, TEST, get, save, OUT = S.np, S.jax, S.jnp, S.F32, S.TEST, S.get, S.save, S.OUT; OLD_NUMBERS = list(S.ORDER); logsumexp = jax.scipy.special.logsumexp
WAY, SHRINK, RENEW, DRAWS, WANDER, MOST = (80., 1.4), 10, (2, 3) if TEST else (4, 7), S.STARTS, S.WANDER, 2 if TEST else 6; FOLDS = S.FOLDS
WORK = os.path.join(OUT, "models_" + hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("149_nova_rematch.py", "151_supernova_reader.py", os.path.basename(__file__))) + repr((RENEW, DRAWS, WANDER)).encode()).hexdigest()[:10])

# ------------------------------------------------------------------ the parts. number: lower limit, upper limit, start (on the scale of the draws)
PARTS = dict(steps=dict(b_step=(-10, 10, 0)), settle=dict(b_settle=(-10, 10, 0)), run=dict(b_run=(-10, 10, 0)), curious=dict(b_new=(-10, 10, 0)), neglect=dict(b_long=(-10, 10, 0)), outcome=dict(b_win=(-10, 10, 0), b_lose=(-10, 10, 0)), back=dict(b_back=(-10, 10, 0)),
             two=dict(kappa=(-2, 2, 0)), time=dict(late=(-3, 3, 0)), weight=dict(w_ev=(-3, 3, 0)), slips=dict(slip=(0, .3, -3)), gears=dict(gear=(-10, 10, 0), g_in=(0, 1, -2.5), g_out=(0, 1, -2.5)))
NAMES = dict(two="two steps"); LESS = {"habit": dict(betaH=0.), "two-step route": dict(bW=0.), "start value": dict(Q0=0.), "fading": dict(D=1.), "curve of money": dict(alpha=1.), "win frequency": dict(betaF=0.), "recency": dict(betaP=0., Kprime=0.), "own speed of routes": dict(tT=.3), "own speed of momentum": dict(tau=.18)}
LINEAR = ("b_step", "b_settle", "b_run", "b_new", "b_long", "b_win", "b_lose", "b_back"); name_of = lambda m: "NOVA" + "".join(f" + {NAMES.get(p, p)}" for p in m[0]) + "".join(f" - {p}" for p in m[1])          # a model: (new parts, old parts that are gone)
def more_facts(ch, net):
    """The linear new facts before every choice: choices x 4 decks."""
    T = len(ch); f = {n: np.zeros((T, 4), np.float32) for n in LINEAR}; N, seen, D, run = np.zeros(4), np.full(4, -1), np.zeros(4), 0
    for t in range(T):
        f["b_new"][t] = 1 / (N + 1); f["b_long"][t] = np.log(np.where(seen >= 0, t - seen, t + 1)) / np.log(100)
        if t:
            a = ch[t - 1]; f["b_settle"][t, a] = t > 1 and run == 1; f["b_run"][t, a] = np.log(run) / np.log(100); f["b_win"][t, a], f["b_lose"][t, a] = net[t - 1] > 0, net[t - 1] < 0
            for r in (1, 2, 3): f["b_step"][t, (a + r) % 4] = D[r]
            if t > 1 and ch[t - 2] != a: f["b_back"][t, ch[t - 2]] = 1
            if ch[t] != a: r = (ch[t] - a) % 4; D += .3 * (np.eye(4)[r] - D)
        run = run + 1 if t and ch[t] == ch[t - 1] else 1; N[ch[t]] += 1; seen[ch[t]] = t
    return f
READY = {}
def reader(model):
    """Script 151 once more, with the equations of this model in place of NOVA's. The draws, the drift and the learning of the group stay the same code."""
    if model in READY: return READY[model]
    READY.clear(); jax.clear_caches(); add, gone = model; m = fresh("reader_" + hashlib.sha256(repr(model).encode()).hexdigest()[:8]); fixed = {k: v for g in gone for k, v in LESS[g].items()}; new = {k: v for p in add for k, v in PARTS[p].items()}; free = [n for n in OLD_NUMBERS if n not in fixed]
    keep = [OLD_NUMBERS.index(n) for n in free]; lo, hi = np.r_[S.LO[keep], [v[0] for v in new.values()]].astype(np.float32), np.r_[S.HI[keep], [v[1] for v in new.values()]].astype(np.float32); const = np.array(list(fixed.values()), np.float32); base_facts = m.facts; old_values = m.values
    assert "clock" not in new; m.free, m.keep, m.Q, m.LO, m.HI, m.start_new = free + list(new), keep, len(lo), lo, hi, np.array([v[2] for v in new.values()], float); m.ORDER = m.free + list(fixed); m.natural = lambda x: jnp.concatenate([lo + (hi - lo) * jax.nn.sigmoid(x), jnp.asarray(const, F32)]); m.moves = lambda _: np.ones(m.Q, np.float32); lin = [n for n in LINEAR if n in new]
    def facts(ch, net): f = more_facts(ch, net); return {**base_facts(ch, net), **{n: f[n] for n in lin}, "clock": (np.arange(len(ch)) / 99 - .5).astype(np.float32)}
    core, old_learn = m.begin, m.learn; m.facts = facts; m.begin = lambda x: (core(x), start_gear(x) if "gear" in new else jnp.full((), .5, F32))
    def start_gear(x): p = dict(zip(m.ORDER, m.natural(x))); return jnp.clip(p["g_in"] / (p["g_in"] + p["g_out"] + 1e-6), 1e-4, 1 - 1e-4)
    def chances(V, d, p):          # log chances of the four decks from their pulls
        plain = jax.nn.log_softmax(V)
        if "kappa" not in new: return plain
        k = jnp.exp(p["kappa"]); a = (V * d["last"]).sum(); w = jnp.where(d["last"] > 0, -jnp.inf, k * V); I = (logsumexp(w) - float(np.log(3))) / k + float(np.log(3)); both = jnp.logaddexp(a, I); return jnp.where(d["has"] > 0, jnp.where(d["last"] > 0, a - both, I - both + k * V - logsumexp(w)), plain)
    def step(x, s, d):
        s, g = s; p = dict(zip(m.ORDER, m.natural(x))); V = old_values(x, s, d) + sum(p[n] * d[n] for n in lin)
        if "w_ev" in new: V = V + (jnp.exp(p["w_ev"]) - 1) * s[0]
        sharp = jnp.exp(p["late"] * d["clock"]) if "late" in new else 1.
        L = chances(V * sharp, d, p); me = d["me"]; slips = (lambda L: jnp.logaddexp(jnp.log1p(-p["slip"]) + L, jnp.log(p["slip"]) - float(np.log(4)))) if "slip" in new else (lambda L: L); L = slips(L)
        if "gear" in new:
            L2 = slips(chances((V + p["gear"] * d["last"]) * sharp, d, p)); a, b = jnp.log1p(-g) + (L * me).sum(), jnp.log(g) + (L2 * me).sum(); L = jnp.logaddexp(jnp.log1p(-g) + L, jnp.log(g) + L2); g = jnp.exp(b - jnp.logaddexp(a, b)); g = jnp.clip(g * (1 - p["g_out"]) + (1 - g) * p["g_in"], 1e-4, 1 - 1e-4)
        return (old_learn(x, s, d), g), (L * me).sum()
    m.step = step; READY[model] = m; return m

# ------------------------------------------------------------------ one model from start to end, in one process
def place(m, first):
    """Where the first draws come from: the group of an earlier model (free numbers, mean, covariance), and wide curves around the start for new numbers."""
    names, mu0, S0 = first; mu, C = np.r_[np.zeros(m.Q - len(m.start_new)), m.start_new], np.diag(np.full(m.Q, .5)); at = [(i, names.index(n)) for i, n in enumerate(m.free) if n in names]; i, j = map(list, zip(*at)); mu[i] = mu0[j]; C[np.ix_(i, i)] = S0[np.ix_(j, j)]; return mu[None], C[None]
def draw(m, d, mu, C, round_, thin=3):
    g = m.pack(np.zeros(1), mu, C); X, B = [], []
    for i in range(len(d["ch"])): _, x, w, lp = m.average(m.facts(d["ch"][i], d["net"][i]), g, m.key_("d", round_, m.Q, int(i)), DRAWS); k = np.asarray(m.pick(m.key_("t", round_, int(i)), w, DRAWS // thin)); X.append(np.asarray(x)[k]); B.append(-np.asarray(lp)[k])
    return np.array(X, float), np.array(B, float)
def learn(m, d, first):
    """The draws of all these people, renewed again and again, each time from a group that the draws before have taught (1.3 times its variance). Only a place to draw from: the weights take it out again. It ends when 150 draws of the middle person count."""
    mu, C = place(m, first)
    for r in range(RENEW[1]):
        X, B = draw(m, d, mu, C * (1.5 if r == 0 else 1.3), r); enough = r >= RENEW[0] - 1; g = m.learn_group(X, B, "full", 1, 40 if r < RENEW[0] - 2 else SHRINK, rounds=80 if enough else 30); _, mu, C = g
        if enough and np.median(m.left(X, B, g)) >= 150: break
    return X, B, (m.free, mu[0], C[0]), r + 1
def path(model): return os.path.join(WORK, hashlib.sha256(repr(model).encode()).hexdigest()[:12] + ".pkl")
def judge(a):
    """Learns the group and scores everybody. first: the group of the model that this one comes from."""
    model, first = a; f = path(model); t0 = time.time()
    if os.path.exists(f): return model, 0.
    m, d = reader(model), S.people(); X, B, last, rounds = learn(m, d, first); L = np.zeros((len(d["ch"]), 100)); left = []
    for k in range(FOLDS):
        tr = d["fold"] != k; g = m.learn_group(X[tr], B[tr], "full", 1, SHRINK); left.append(m.left(X[tr], B[tr], g)); g = m.pack(*g)
        for i in np.flatnonzero(d["fold"] == k): L[i] = np.asarray(m.drift(m.facts(d["ch"][i], d["net"][i]), g, WAY, m.moves("all"), m.key_("j", m.Q, int(i)), WANDER))
    assert np.isfinite(L).all(), name_of(model); left = np.concatenate(left); save(f, dict(model=model, L=L, last=last, rounds=rounds, left=(float(np.median(left)), float(np.quantile(left, .05))), minutes=(time.time() - t0) / 60)); return model, (time.time() - t0) / 60
def fold_group(m, d, model, k, seen={}):
    if model not in seen: q = get(path(model)); seen.clear(); seen[model] = draw(m, d, q["last"][1][None], q["last"][2][None] * 1.3, 9)
    X, B = seen[model]; return m.pack(*m.learn_group(X[d["fold"] != k], B[d["fold"] != k], "full", 1, SHRINK))
def steady(a):
    """The same model with numbers that stay, with the group's own spread and with 1.4 times the variance: is drift still needed?"""
    model, _ = a; f = path((model, "steady"))
    if os.path.exists(f): return model, 0.
    t0 = time.time(); m, d = reader(model), S.people(); L = {w: np.zeros((len(d["ch"]), 100)) for w in ("own", "wider")}
    for k in range(FOLDS):
        g = fold_group(m, d, model, k)
        for i in np.flatnonzero(d["fold"] == k): x = m.facts(d["ch"][i], d["net"][i]); L["own"][i] = np.asarray(m.average(x, g, m.key_("s", m.Q, int(i)), DRAWS)[0]); L["wider"][i] = np.asarray(m.average(x, m.more_spread(g), m.key_("s2", m.Q, int(i)), DRAWS)[0])
    save(f, L); return model, (time.time() - t0) / 60
def made_up(model, group, n):
    """People of a model with numbers that stay, drawn from its group. Cards: what the open people saw on each deck."""
    m, d = reader(model), S.people(); rng = np.random.default_rng([S.SEED, 152]); names, mu, C = group; assert names == m.free; x = jnp.asarray(mu + rng.normal(size=(n, m.Q)) @ np.linalg.cholesky(C).T, F32); cards = [d["net"][d["ch"] == k] for k in range(4)]; ch, net = np.zeros((n, 100), int), np.zeros((n, 100)); s = jax.vmap(m.begin)(x); f = jax.jit(lambda s, d: jax.vmap(m.step)(x, s, d))
    for t in range(100):
        q = [m.facts(np.r_[ch[i, :t], 0].astype(int), np.r_[net[i, :t], 1.]) for i in range(n)]; now = {k: np.stack([v[k][t] for v in q]) for k in q[0]}; p = np.exp(np.stack([np.asarray(f(s, {**now, "me": np.tile(np.eye(4, dtype=np.float32)[j], (n, 1))})[1], float) for j in range(4)], 1)); p /= p.sum(1, keepdims=True); c = np.minimum((p.cumsum(1) < rng.random((n, 1))).sum(1), 3); y = np.array([rng.choice(cards[j]) for j in c]); ch[:, t], net[:, t] = c, y
        now.update(me=np.eye(4, dtype=np.float32)[c], sg=np.sign(y).astype(np.float32), size=np.where(y == 0, 1, np.abs(y) / 100).astype(np.float32)); s, _ = f(s, now)
    return ch, net
def stand_in(a):
    """People of the UP model with fixed numbers, read by NOVA, whose group is learned from them: does drift gain only because parts are missing?"""
    up, base = a; f = path((up, "stand in"))
    if os.path.exists(f): return up, 0.
    t0 = time.time(); q = get(path(up)); ch, net = made_up(up, q["last"], S.FAKE); m, d = reader(base), dict(ch=ch, net=net); half = np.arange(S.FAKE) % 2; X, B, last, _ = learn(m, d, get(path(base))["last"]); L = {w: np.zeros((S.FAKE, 100)) for w in ("drift", "own", "wider")}
    for k in (0, 1):
        g = m.pack(*m.learn_group(X[half != k], B[half != k], "full", 1, SHRINK))
        for i in np.flatnonzero(half == k): x = m.facts(ch[i], net[i]); L["drift"][i] = np.asarray(m.drift(x, g, WAY, m.moves("all"), m.key_("si", int(i)), WANDER)); L["own"][i] = np.asarray(m.average(x, g, m.key_("si1", int(i)), DRAWS)[0]); L["wider"][i] = np.asarray(m.average(x, m.more_spread(g), m.key_("si2", int(i)), DRAWS)[0])
    save(f, L); return up, (time.time() - t0) / 60
better = lambda L: max(L["own"], L["wider"], key=lambda l: l[:, 1:].mean())
# ------------------------------------------------------------------ the search
def first_group(): lw, mu, L = get(S.at("wide")); return OLD_NUMBERS, mu[0].astype(float), (L[0] @ L[0].T).astype(float) / 1.3
def gap(new, old): q = (new - old)[:, 1:].mean(1); e = q.std(ddof=1) / np.sqrt(len(q)); return q.mean(), e, q.mean() / e if e > 0 else 0., (q > 0).mean()
line = lambda v: f"{v[0]:+.4f} (z {v[2]:6.2f}, better for {v[3]:.0%})"
def search(pool, say):
    t0 = time.time()
    def run(models, first, what=judge):
        for i, (mo, t) in enumerate(pool.imap_unordered(what, [(mo, first) for mo in models], 1), 1): print(f"  {name_of(mo)}: {t:.0f} minutes ({i}/{len(models)}); {(time.time() - t0) / 60:.0f} in all", flush=True) if t > .05 else None
    base = ((), ()); now, first = base, first_group(); cands = list(PARTS) if not TEST else ["settle", "outcome", "two", "gears", "slips"]; run([base] + [((p,), ()) for p in cands], first); L = lambda mo: get(path(mo))["L"]; at = lambda mo: L(mo)[:, 1:].mean()
    say(f"NOVA with everything and the DRIFT reader: {at(base):.4f} per choice (script 151 had -0.9643 with two rounds of draws; here {get(path(base))['rounds']}). Draws that count behind its group: middle person {get(path(base))['left'][0]:.0f}, the lowest 5% {get(path(base))['left'][1]:.0f}, of {DRAWS // 3}")
    say("\n1 UP: every candidate alone on top of what we have")
    while True:
        if len(now[0]) >= MOST: say(f"    no more than {MOST}"); break
        todo = [p for p in cands if p not in now[0]]; models = {p: (now[0] + (p,), ()) for p in todo}; run(list(models.values()), get(path(now))["last"] if now != base else first); g = {p: gap(L(mo), L(now)) for p, mo in models.items()}; say(f"  on top of {name_of(now)}")
        for p in sorted(g, key=lambda p: -g[p][0]): q = get(path(models[p])); say(f"    {NAMES.get(p, p):12s}{line(g[p])}   draws that count {q['left'][0]:.0f} / {q['left'][1]:.0f}{'  (few)' if q['left'][0] < 100 else ''}")
        good = [p for p in g if g[p][2] > 3 and g[p][0] >= .001]
        if not good: say("    none passes"); break
        p = max(good, key=lambda p: g[p][0]); now = models[p]; say(f"    -> {NAMES.get(p, p)} joins: {at(now):.4f}")
    up = now; say("\n2 DOWN: every part taken away alone")
    while True:
        old = [p for p in LESS if p not in now[1]] if not TEST else [p for p in ("habit", "start value") if p not in now[1]]; models = {p: (now[0], now[1] + (p,)) for p in old} | {f"new: {NAMES.get(p, p)}": (tuple(q for q in now[0] if q != p), now[1]) for p in now[0]}; run(list(models.values()), get(path(now))["last"]); g = {p: gap(L(up), L(mo)) for p, mo in models.items()}; say(f"  from {name_of(now)}: what is lost by then, against {name_of(up)}")
        for p in sorted(g, key=lambda p: g[p][0]): say(f"    {p:24s}{g[p][0]:+.4f} (upper limit {g[p][0] + 1.645 * g[p][1]:+.4f}, z {g[p][2]:.2f}); draws that count {get(path(models[p]))['left'][0]:.0f}")
        free = [p for p in g if g[p][0] + 1.645 * g[p][1] < .001]
        if not free: say("    none may leave"); break
        p = min(free, key=lambda p: g[p][0]); now = models[p]; say(f"    -> {p} leaves: {at(now):.4f}")
    run(list(dict.fromkeys((base, now))), None, steady); up != base and run([up], base, stand_in); say(f"\n3 SUPERNOVA: {name_of(now)}\n  {reader_size(now)} numbers for a person (NOVA with everything has 14), {at(now):.4f} per choice"); d = S.people(); out = [("NOVA with everything, the same reader", L(base))] + ([(name_of(up) + " (before anything left)", L(up))] if up != now else [])
    for n, l in out: say(f"  against {n}: {line(gap(L(now), l))} per choice")
    n = len(d["fold"]); G = np.zeros((n, 100)); same = G.copy(); chance = np.full((n, 100), np.log(.25))
    for k in range(FOLDS): q = get(S.at("guess", k)); G[d["fold"] == k] = q["lp"]; same[d["fold"] == k] = q["same"]
    soft, _ = S.mix([G, same, chance], d["fold"]); net = get(os.path.join(d["W"], "network_real.pkl"))[d["index"]]; say(f"  against the softened best guess of script 149: {line(gap(L(now), soft))}; against the network alone: {line(gap(L(now), net))}")
    for mo in dict.fromkeys((base, now)): st = better(get(path((mo, "steady")))); say(f"  is drift needed in {name_of(mo)}? wandering against fixed numbers {line(gap(L(mo), st))}")
    if up != base: v = get(path((up, "stand in"))); say(f"  is drift only a stand-in for the new parts? {S.FAKE} made-up people of {name_of(up)} with fixed numbers, read by NOVA: drift gains {line(gap(v['drift'], better(v)))}")
    for mo in dict.fromkeys((base, now)): u, v = S.mix([L(mo), chance, net], d["fold"]), S.mix([L(mo), chance], d["fold"]); say(f"  the network adds to {name_of(mo)}: {line(gap(u[0], v[0]))}, share {u[1][2]:.0%}")
    if now != base:
        x = L(now) - L(base); run_ = np.ones((n, 100), int); ch = d["ch"]
        for t in range(1, 100): run_[:, t] = np.where(ch[:, t] == ch[:, t - 1], run_[:, t - 1] + 1, 1)
        r_, T = np.c_[np.zeros(n), run_[:, :-1]], np.broadcast_to(np.arange(1, 101), (n, 100)); say("  where it gains over NOVA with the same reader:"); [say(f"    {k:46s}{x[w].mean():+.4f} per choice") for k, w in (("choices 2 to 10", (T > 1) & (T < 11)), ("choices 11 to 50", (T > 10) & (T < 51)), ("choices 51 to 100", T > 50), ("the choice before was a move to another deck", (r_ == 1) & (T > 2)), ("the choice before was a stay", r_ > 1))]
    names, mu, C = get(path(now))["last"]; m = reader(now); mid = np.asarray(m.natural(jnp.asarray(mu, F32)))[:len(names)]; lo, hi = (np.asarray(m.natural(jnp.asarray(mu + s * np.sqrt(np.diag(C)), F32)))[:len(names)] for s in (-1, 1)); say("  its numbers, the middle person (and from 1 spread below to 1 above): " + "; ".join(f"{a} {b:.2f} ({c:.2f} to {e:.2f})" for a, b, c, e in zip(names, mid, lo, hi)))
    f = os.path.join(OUT, "supernova.pkl"); save(f, dict(model=now, base=base, up=up, groups={mo: get(path(mo))["last"] for mo in (now, base, up)}, L=L(now), way=WAY, script=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest())); say(f"\nFrozen: output/supernova/supernova.pkl, SHA-256 {hashlib.sha256(open(f, 'rb').read()).hexdigest()}\n{(time.time() - t0) / 60:.0f} minutes.")
def reader_size(model): return len(OLD_NUMBERS) - sum(len(LESS[g]) for g in model[1]) + sum(len(PARTS[p]) for p in model[0])

# ------------------------------------------------------------------ the locked people, once
def locked():
    d, W = S.everybody(); i = S.people()["shut"]; return dict(ch=d["ch"][i], net=(d["win"] - d["loss"])[i], index=i, W=W)
def locked_job(a):
    model, group, c, n = a; m, d = reader(model), locked(); names, mu, C = group; assert names == m.free; g = m.pack(np.zeros(1), mu[None], C[None]); return model, {int(i): np.asarray(m.drift(m.facts(d["ch"][i], d["net"][i]), g, WAY, m.moves("all"), m.key_("locked", m.Q, int(i)), WANDER)) for i in np.array_split(np.arange(len(d["ch"])), n)[c]}
def guess_locked(_): o, d = S.people(), locked(); q = S.R.prior(S.ALL, o["ch"], o["net"], None); lp, _, same, _ = S.R.roll(S.ALL, d["ch"], d["net"], q["mu"], q["s2"]); return "guess", (lp, same)
def open_them(pool, say):
    z = get(os.path.join(OUT, "supernova.pkl")); models = z["groups"]; n = 4 if TEST else 14; guess = pool.apply_async(guess_locked, (0,)); L = {mo: {} for mo in models}
    for mo, r in pool.imap(locked_job, [(mo, g, c, n) for mo, g in models.items() for c in range(n)], 1): L[mo].update(r)
    L = {mo: np.array([v[i] for i in range(len(v))]) for mo, v in L.items()}; now, base, up = L[z["model"]], L[z["base"]], L[z["up"]]; lp, same = guess.get()[1]; d, o = locked(), S.people(); chance = np.full(lp.shape, np.log(.25)); G, sG = np.zeros(o["ch"].shape), np.zeros(o["ch"].shape)
    for k in range(FOLDS): q = get(S.at("guess", k)); G[o["fold"] == k] = q["lp"]; sG[o["fold"] == k] = q["same"]
    w = S.seldon().fixed_shares(np.exp(np.stack([G, sG, np.full(G.shape, np.log(.25))], -1))[:, 1:]); soft = np.log(np.exp(np.stack([lp, same, chance], -1)) @ w); net = get(os.path.join(d["W"], "network_real.pkl"))[d["index"]]; netO = get(os.path.join(o["W"], "network_real.pkl"))[o["index"]]
    say(f"THE LOCKED PEOPLE, opened once. {time.strftime('%Y-%m-%d %H:%M')}. {len(lp)} people, choices 2 to 100; groups and shares from the 400 open people\n"); [say(f"  {n:58s}{l[:, 1:].mean():.4f}") for n, l in ((name_of(z["model"]) + " (SUPERNOVA)", now), *([(name_of(z["up"]), up)] if z["up"] != z["model"] else []), ("NOVA with everything, DRIFT reader", base), ("NOVA with everything, best guess, softened", soft), ("NOVA with everything, best guess (script 149's way)", lp), ("the network of six other games", net))]; say()
    v = gap(base, soft); first = v[2] > 1.645; say(f"(a) {'THE BETTER WAY TO KNOW A PERSON HELPS' if first else 'NOT SHOWN that the better way to know a person helps'}: DRIFT reader against the softened best guess: {line(v)}")
    if z["up"] == z["base"]: say("(b) NO TEST: no part was added")
    else: v = gap(up, base); say(f"(b) {'NOT TESTED, because (a) does not hold' if not first else 'THE NEW PARTS HELP' if v[2] > 1.645 else 'NOT SHOWN that the new parts help'}: {name_of(z['up'])} against NOVA, the same reader: {line(v)}")
    if z["model"] != z["up"]: v = gap(up, now); say(f"Described: what the parts that left cost: {v[0]:+.4f} (upper limit {v[0] + 1.645 * v[1]:+.4f})")
    say(f"Described: Supernova against NOVA, the same reader {line(gap(now, base))}"); say(f"\nDescribed: Supernova against the softened best guess {line(gap(now, soft))}; against the network alone {line(gap(now, net))}")
    a = np.exp(np.stack([z["L"], np.full(netO.shape, np.log(.25)), netO], -1))[:, 1:]; w3, w2 = S.seldon().fixed_shares(a), S.seldon().fixed_shares(a[..., :2]); say(f"the network adds to Supernova: {line(gap(np.log(np.exp(np.stack([now, chance, net], -1)) @ w3), np.log(np.exp(np.stack([now, chance], -1)) @ w2)))}, share {w3[2]:.0%}")
def check():
    """The base must be script 151's NOVA; every part, switched off, must be the base; every part, switched on, must change something and stay a chance."""
    rng = np.random.default_rng(2); ch, net = rng.integers(0, 4, 100), rng.choice([100., 50, -200, -1150, 0, 25], 100); ch[1:] = np.where(rng.random(99) < .5, ch[:-1], ch[1:]); x0 = np.array(rng.normal(0, .8, len(OLD_NUMBERS)), np.float32); ok = True
    def path_of(m, x, alt=None):
        d = m.facts(ch, net); s = m.begin(jnp.asarray(x, F32)); out, tot = [], []
        for t in range(100):
            now = {k: v[t] for k, v in d.items()}
            if alt and t in (3, 50): tot.append(sum(np.exp(float(m.step(jnp.asarray(x, F32), s, {**now, "me": np.eye(4, dtype=np.float32)[j]})[1])) for j in range(4)))
            s, l = m.step(jnp.asarray(x, F32), s, now); out.append(float(l))
        return np.array(out), tot
    a, _ = path_of(S, x0); b, _ = path_of(reader(((), ())), x0); good = np.abs(a - b).max() < 1e-4; ok &= good; print(f"  {'PASS' if good else 'FAIL'}  the base is script 151's NOVA (gap {np.abs(a - b).max():.1e})")
    for p in PARTS:
        m = reader(((p,), ())); off = np.array([{"slip": -60., "g_in": 0., "g_out": 0.}.get(n, 0.) for n in PARTS[p]]); c, tot = path_of(m, np.r_[x0, off], True); on, tot2 = path_of(m, np.r_[x0, off + np.where(np.array(list(PARTS[p])) == "slip", 59., .6)], True); good = np.abs(b - c).max() < 1e-4 and np.abs(b - on).max() > 1e-3 and np.abs(np.array(tot + tot2) - 1).max() < 1e-4; ok &= good; print(f"  {'PASS' if good else 'FAIL'}  {NAMES.get(p, p)}: off = NOVA (gap {np.abs(b - c).max():.1e}), on changes up to {np.abs(b - on).max():.2f}, the four chances add up to 1 (gap {np.abs(np.array(tot + tot2) - 1).max():.0e})")
    for g in LESS: m = reader(((), (g,))); e, tot = path_of(m, x0[m.keep], True); good = np.isfinite(e).all() and m.Q == len(OLD_NUMBERS) - len(LESS[g]) and np.abs(np.array(tot) - 1).max() < 1e-4; ok &= good; print(f"  {'PASS' if good else 'FAIL'}  without {g}: {m.Q} numbers")
    f = more_facts(np.array([0, 1, 2, 2, 3, 3]), np.array([1., -1, 0, 5, 5, 5])); good = np.allclose(f["b_step"][3, [3, 0, 1]], [.51, 0, 0]) and f["b_settle"][3, 2] == 1 and f["b_settle"][4].sum() == 0 and np.isclose(f["b_run"][4, 2], np.log(2) / np.log(100)) and f["b_back"][3, 1] == 1 and f["b_back"][4].sum() == 0 and f["b_lose"][2, 1] == 1 and f["b_win"][2].sum() == 0 and np.isclose(f["b_new"][4, 2], 1 / 3) and np.isclose(f["b_long"][4, 0], np.log(4) / np.log(100)); ok &= good
    print(f"  {'PASS' if good else 'FAIL'}  the new facts of the player A B C C D D, counted by hand"); print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "search"
    if what == "check": sys.exit(0 if check() else 1)
    o = os.path.join(OUT, "locked_result.txt" if what == "open" else "parts.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    os.makedirs(WORK, exist_ok=True); text = []; say = lambda x="": (text.append(x), print(x, flush=True))
    with mp.get_context("spawn").Pool(S.CORES) as pool:
        if what == "open": open_them(pool, say)
        else: say(f"Supernova, step 2: which new parts does NOVA need? {time.strftime('%Y-%m-%d %H:%M')}. Exploration; the rules are at the top of scripts/152_supernova_parts.py" + (". A TEST ON MADE-UP PEOPLE" if TEST else "") + f"\n{len(S.people()['fold'])} open people; the 200 others stay locked\n"); search(pool, say)
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
