#!/usr/bin/env python3
"""Which numbers of Supernova are constants, the same for everybody, and which ones does a person need? Written January 1, 2027, after the locked people were opened (script 154: all four tests held) and before this run

WHY. Supernova can be written in three lines: every memory m learns with m <- m + t (e - m); the votes of the seven memories are added; two gears are mixed. But each person has 18 numbers of his own, and many of them can hardly be read from 100 choices. In the law of paper 4 many numbers turned out
to be the same for all kinds of player. Here we ask the same about people. And two exceptions may go: habit is the only memory that counts and never forgets, and the three memories of what a person did (momentum, route, two-step route) each have a speed of their own
HOW. As in script 154, one fifth of the people is always predicted from what was learned from the other four fifths, from the start. Personal numbers have a bell curve over people; a constant has one value, which is moved uphill in every round (the slope of the log chance of all choices of these
people; a step of Newton's method with the spread of the slopes over people, at most .7 on the scale of the draws)
RULES, set before the run (the 400 open people; they were used for many models before, so this is exploration; new people have to confirm it: first the 59 of Test 5)
  1  HABIT LIKE THE OTHERS? Habit as it is (a count) against a slow step with a speed of .01, .02, .05 or .10. The best of the four takes the place of the count if the upper limit (one-sided 95%) of its loss is below .001 per choice. THE MARK for all that follows is Supernova with 18 personal
     numbers and the habit that is taken, or the count if it predicts better. The mark is learned twice, its score is the mean of the two
  2  THE ORDER. Quick and only to get an order: from the groups of step 1, each personal number is fixed at five values (from one spread below to one above the middle), the others keep what the group says about them then. The number that is missed least becomes a constant. Then again, until none is left
  3  HOW FEW? In this order, models with 16, 14, 12, 10, 8, 6, 4, 2 and 0 personal numbers are learned from the start, all constants learned too. Taken is the one with the fewest personal numbers whose loss against the mark has an upper limit below .001 per choice; then one fewer is tried by the same rule.
     (The sizes are looked at from the top: the first size that fails ends the search, all sizes are reported)
  4  ONE SPEED? If the speeds of momentum and of the route are constants then: one speed for momentum, route and two-step route together, .10, .15, .20 or .30. The other constants are learned. The best one is taken by the same rule, against the mark
  5  ROUND NUMBERS. All constants are rounded to one digit that counts (the weight on money, e^w, too); if that fails by the same rule, to two digits; if that fails too, they stay as they are.
     To predict one fifth of the people, the constants that the other four fifths have taught are rounded; the values that are printed and frozen come from all 400
  6  CAN THE NUMBERS BE READ NOW? As in script 154: 200 made-up people of the final model with known numbers, the constants are known to the reader. r is the rank correlation of true and found numbers
Everything that is lost is counted together against the mark. But order, size, habit and speed are chosen on the same 400 people, so the true loss can be a little larger than it looks here.

  ~/.venvs/p4/bin/python scripts/155_constants.py check        # a few minutes
  ~/.venvs/p4/bin/python scripts/155_constants.py              # if it stops, run it again: finished pieces are kept
Writes output/supernova/constants.txt and supernova_small.pkl. Needs scripts 149 to 154 and their work files (no file of data-raw). P4_CORES sets the cores; NOVA_TEST=folder: a small test on made-up people.
"""
import os, sys
import hashlib, importlib.util, multiprocessing as mp, time
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
s_ = importlib.util.spec_from_file_location("simpler154", os.path.join(HERE, "154_simpler.py")); M = importlib.util.module_from_spec(s_); sys.modules["simpler154"] = M; s_.loader.exec_module(M)
P = M.P; S, np, jax, jnp, F32, TEST, OUT, get, save, gap, line = P.S, P.np, P.jax, P.jnp, P.F32, P.TEST, P.OUT, P.get, P.save, P.gap, P.line
MODEL = (("gears up", "weight"), ()); FIRST, MEAN, THIN, FAKE, LIM = *((3, 2) if TEST else (5, 4)), M.THIN, M.FAKE, .001; QUICK = 600 if TEST else 3000; SLOPES = 16 if TEST else 48; TINY, FAR = .03, 5.
HABITS, SPEEDS, SIZES, LOOKS = ((.02, .10), (.10, .20), (14, 10, 6, 2, 0), (-.5, 0, .5)) if TEST else ((.01, .02, .05, .10), (.10, .15, .20, .30), (16, 14, 12, 10, 8, 6, 4, 2, 0), (-1, -.5, 0, .5, 1)); FOLDS = range(P.FOLDS)
WORK = os.path.join(OUT, "constants_" + hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("149_nova_rematch.py", "151_supernova_reader.py", "152_supernova_parts.py", "153_one_memory.py", "154_simpler.py", os.path.basename(__file__))) + repr((FIRST, MEAN, THIN, P.DRAWS, P.WANDER, QUICK)).encode()).hexdigest()[:10])
place = lambda *a: os.path.join(WORK, hashlib.sha256(repr(a).encode()).hexdigest()[:12] + ".pkl")
SAY = dict(Arew="learning speed after a gain", Apun="learning speed after a loss", Kprime="fading of the recent pick (K)", alpha="curve on money", Q0="start value of EV", D="what EV keeps of decks not picked", tau="speed of momentum", tT="speed of the route", betaF="strength of win frequency", betaP="strength of the recent pick",
           betaH="strength of habit", bm="strength of momentum", bT="strength of the route", bW="strength of the two-step route", gear="pull of the gear", g_in="getting into the gear", g_out="getting out of the gear", w_ev="weight on money (e^w)")

# ------------------------------------------------------------------ the model with a habit that forgets and with another speed of the two-step route
def slow(ch, t):
    """Habit before every choice as a slow step m <- m + t (picked - m). The unit is chosen so that 100 picks in a row give 1 for every speed, as with the count; so the strengths can be compared (t = 0: the count)."""
    H = np.zeros((len(ch), 4)); unit = t / (1 - (1 - t) ** 100) if t else .01
    for i in range(1, len(ch)): H[i] = H[i - 1] * (1 - t); H[i, ch[i - 1]] += unit
    return H.astype(np.float32)
def two_steps(ch, t):
    W, out = np.zeros((4, 4, 4)), np.zeros((len(ch), 4))
    for i in range(2, len(ch)): a, b = ch[i - 2], ch[i - 1]; out[i] = W[a, b]; W[a, b] += t * (np.eye(4)[ch[i]] - W[a, b])
    return out.astype(np.float32)
def reader(habit=0., speed=None):
    m = P.reader(MODEL); m.plain = getattr(m, "plain", m.facts); m.facts = lambda ch, net: {**m.plain(ch, net), **(dict(H=slow(ch, habit)) if habit else {}), **(dict(two=two_steps(ch, speed)) if speed else {})}; return m
def to_x(m, n, v): j = m.free.index(n); u = np.clip((v - m.LO[j]) / (m.HI[j] - m.LO[j]), 1e-3, 1 - 1e-3); return float(np.log(u / (1 - u)))
def to_natural(m, n, x): j = m.free.index(n); return float(m.LO[j] + (m.HI[j] - m.LO[j]) / (1 + np.exp(-x)))

# ------------------------------------------------------------------ learning: bell curves for personal numbers, one value for constants
def em(X, base, shrink, rounds):
    """The group of the personal numbers from draws (people x draws x numbers) and their weights: the same steps as learn_group of script 151 for one bell curve."""
    n, _, q = X.shape
    if q == 0: return np.zeros(0), np.zeros((0, 0))
    w = np.full(base.shape, 1 / base.shape[1]); mu = X.mean(1).mean(0); v = X - mu; C = (w[..., None] * v).reshape(-1, q).T @ v.reshape(-1, q) / n + 1e-6 * np.eye(q); old = -np.inf
    for _ in range(rounds):
        e = normal(X, mu, C) + base; tot = S.lse(e, 1); w = np.exp(e - tot[:, None]); mu = np.einsum("nd,nda->a", w, X) / n; v = X - mu; c = (w[..., None] * v).reshape(-1, q).T @ v.reshape(-1, q); C = (c + shrink * np.diag(np.diag(c) / n)) / (n + shrink) + 1e-6 * np.eye(q)
        if abs(tot.mean() - old) < 1e-4: break
        old = tot.mean()
    return mu, C
def normal(X, mu, C): L = np.linalg.cholesky(C); z = np.linalg.solve(L, (X - mu).reshape(-1, len(mu)).T); return (-.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - .5 * len(mu) * np.log(2 * np.pi)).reshape(X.shape[:2])
def whole(q, A, K, mu, C, c, tiny):
    """All 18 numbers as one group: the bell curve of the personal numbers A, and the constants K with next to no spread."""
    m_, C_ = np.zeros(q), np.zeros((q, q)); m_[A], m_[K] = mu, c; C_[np.ix_(A, A)] = C; C_[K, K] = tiny ** 2; return m_, C_
def slopes(m):
    if not hasattr(m, "slopes"):
        def total(x, d): return jax.lax.scan(lambda s, now: m.step(x, s, now), m.begin(x), d)[1].sum()
        m.slopes = jax.jit(lambda X, d: jax.vmap(jax.grad(total), (0, None))(X, d).mean(0))
    return m.slopes
def uphill(G):
    """One step for the constants from the slopes (people x constants): Newton with the spread of the slopes as the curvature. A step that is too long is made shorter as a whole, so that it still goes uphill."""
    g = G - G.mean(0); s = np.linalg.solve(g.T @ g + np.eye(G.shape[1]), G.sum(0)); return s * min(1, .7 / np.abs(s).max())
def learn(m, ch, net, first, key, const, pinned):
    """const: names of the constants. pinned: values of some or all of them that are given (natural scale); the others are learned. Returns the group of the personal numbers, the constants (scale of the draws) and how many draws count."""
    K = [m.free.index(n) for n in const]; A = [j for j in range(m.Q) if j not in K]; free = [i for i, n in enumerate(const) if n not in pinned]; mu, C = P.place(m, first); mu, C = mu[0], C[0]; c = np.array([to_x(m, n, pinned[n]) if n in pinned else np.clip(mu[j], -FAR, FAR) for n, j in zip(const, K)]); mu, C = mu[A], C[np.ix_(A, A)]; kept, left, f = [], [], slopes(m)
    facts = [{k: jnp.asarray(v) for k, v in m.facts(ch[i], net[i]).items()} for i in range(len(ch))] if free else []
    def climb(c, draws): G = np.array([np.asarray(f(jnp.asarray(draws(i), F32), facts[i]), float)[K] for i in range(len(ch))])[:, free]; assert np.isfinite(G).all(); c = c.copy(); c[free] = np.clip(c[free] + uphill(G), -FAR, FAR); return c
    if not A:          # nothing is personal: no draws, only the constants
        for r in range(40 if free else 0): c = climb(c, lambda i: c[None][:, np.argsort(K)])
        return mu, C, c, 0.
    for r in range(FIRST + MEAN):
        a, B = (v[0] for v in M.near(mu, C)); B = B * (1.5 if r == 0 else 1.3); m_, C_ = whole(m.Q, A, K, a, B, c, TINY); X, _ = P.draw(m, dict(ch=ch, net=net), m_[None], C_[None], (key, r), thin=THIN); XA = X[..., A]; base = -normal(XA, a, B); mu, C = em(XA, base, 40 if r < 2 else P.SHRINK, 80 if r >= FIRST - 1 else 30)
        e = normal(XA, mu, C) + base; w = np.exp(e - S.lse(e, 1)[:, None]); left.append(np.median(1 / (w ** 2).sum(1)))
        if free: rng = np.random.default_rng([S.SEED, 155, r]); X[..., K] = c; c = climb(c, lambda i: X[i][rng.choice(X.shape[1], SLOPES, p=w[i] / w[i].sum())])          # slopes at the constants themselves, for draws that count under the new group
        if r >= FIRST: kept.append((mu, C, c))
    return *(np.mean(v, 0) for v in zip(*kept)), float(np.median(left[FIRST:]))
def judge(a):
    """One fifth of the people predicted from the others; or (k = all) what all 400 teach. digits: the constants that the same people have taught before (digits = 0) are rounded and given."""
    const, pinned, habit, speed, digits, k, run = a; f = place(*a); t0 = time.time()
    if os.path.exists(f): return a, 0.
    m, d = reader(habit, speed), S.people(); given = dict(pinned); given.update({n: rounded(m, n, v, digits) for n, v in get(place(const, pinned, habit, speed, 0, k, run))["const"].items() if n not in given} if digits else {}); tr = np.ones(len(d["fold"]), bool) if k == "all" else d["fold"] != k; mu, C, c, left = learn(m, d["ch"][tr], d["net"][tr], M.start(k), ("constants", k, run), const, given); K = [m.free.index(n) for n in const]; A = [j for j in range(m.Q) if j not in K]
    m_, C_ = whole(m.Q, A, K, mu, C, c, 1e-3); g = m.pack(np.zeros(1), m_[None], C_[None]); L = {int(i): np.asarray(m.drift(m.facts(d["ch"][i], d["net"][i]), g, P.WAY, m.moves("all"), m.key_("constants", run, int(i)), P.WANDER)) for i in np.flatnonzero(~tr)}; assert all(np.isfinite(l).all() for l in L.values())
    save(f, dict(a=a, L=L, group=(m.free, m_, C_), const={n: float(v) for n, v in zip(const, c)}, natural={n: given[n] if n in given else to_natural(m, n, v) for n, v in zip(const, c)}, left=left)); return a, (time.time() - t0) / 60

# ------------------------------------------------------------------ the quick look that gives the order
def fix(mu, C, j, c):
    """What a bell curve says about the other numbers if number j is c for everybody."""
    b = C[:, j] / C[j, j]; mu2, C2 = mu + b * (c - mu[j]), C - np.outer(b, C[j]); C2[j], C2[:, j] = 0, 0; C2[j, j] = 1e-6; mu2[j] = c; return mu2, (C2 + C2.T) / 2 + 1e-9 * np.eye(len(mu))
def quick(a):
    habit, groups, j, c = a; m, d = reader(habit), S.people(); L = np.zeros(len(d["ch"])); g = {k: m.pack(np.zeros(1), *(v[None] for v in (fix(*groups[k], j, c) if j is not None else groups[k]))) for k in FOLDS}
    for i in range(len(L)): L[i] = np.asarray(m.drift(m.facts(d["ch"][i], d["net"][i]), g[d["fold"][i]], P.WAY, m.moves("all"), m.key_("quick", int(i)), QUICK), float)[1:].mean()
    return (j, c), L

# ------------------------------------------------------------------ can the numbers be read now?
def read_numbers(a):
    const, pinned, habit, speed, group = a; f = place("read", const, pinned, habit, speed); t0 = time.time()
    if os.path.exists(f): return a, 0.
    m = reader(habit, speed); ch, net, x, really = M.make_people(MODEL, group, FAKE); mu, C, c, left = learn(m, ch, net, M.start("all"), "read", const, dict(pinned)); K = [m.free.index(n) for n in const]; A = [j for j in range(m.Q) if j not in K]; m_, C_ = whole(m.Q, A, K, mu, C, c, TINY); g = m.pack(np.zeros(1), m_[None], C_[None])
    nat = jax.jit(jax.vmap(lambda v: m.natural(v)[:m.Q])); share = jax.jit(jax.vmap(lambda v, d, k: M.gear_time(m, v, d, k), (0, None, 0))); true, found, inside = [], [], []
    for i in range(FAKE):
        d = {k: jnp.asarray(v) for k, v in m.facts(ch[i], net[i]).items()}; _, X, w, _ = m.average(d, g, m.key_("read", i), P.DRAWS); X = X[m.pick(m.key_("pick", i), w, 400)]; T = np.r_[np.asarray(nat(jnp.asarray(x[i], F32)[None]), float)[0][A], really[i]]; B = np.c_[np.asarray(nat(X), float)[:, A], np.asarray(share(X, d, jax.random.split(m.key_("way", i), 400)))]
        lo, hi = np.quantile(B, [.1, .9], axis=0); true.append(T); found.append(B.mean(0)); inside.append((T >= lo) & (T <= hi))
    true, found, inside = map(np.array, (true, found, inside)); names = [m.free[j] for j in A] + ["time in the second gear"]; save(f, dict(names=names, r=[M.rank_r(true[:, j], found[:, j]) for j in range(len(names))], inside=inside.mean(0), true=true, found=found, left=left)); return a, (time.time() - t0) / 60

# ------------------------------------------------------------------ the work
def rounded(m, n, x, digits):
    """A constant with few digits that count. The weight on money is rounded as e^w, because that is what stands in the equation."""
    v = to_natural(m, n, x); v = float(np.exp(v)) if n == "w_ev" else v; v = float(f"{v:.{digits - 1}e}"); j = m.free.index(n); lo, hi = float(m.LO[j]), float(m.HI[j]); v = float(np.log(v)) if n == "w_ev" else v; return float(np.clip(v, lo + .001 * (hi - lo), hi - .001 * (hi - lo)))
def search(pool, say):
    t0 = time.time(); m = P.reader(MODEL); names = tuple(m.free); show = lambda n, v: f"{np.exp(v):.3g}" if n == "w_ev" else f"{v:.3g}"
    def run(what, jobs):
        for i, (a, t) in enumerate(pool.imap_unordered(what, jobs, 1), 1): print(f"  {m.Q - len(a[0])} personal numbers, habit {a[2]}, speed {a[3]}, {f'digits {a[4]}, part {a[5]}' if len(a) > 5 else 'read'}: {t:.0f} minutes ({i}/{len(jobs)}); {(time.time() - t0) / 60:.0f} in all", flush=True) if t > .05 else None
    def learnt(models, r=1): run(judge, [(*mo, k, r) for mo in models for k in FOLDS])
    def once(mo, r=1): q = {i: l for k in FOLDS for i, l in get(place(*mo, k, r))["L"].items()}; return np.array([q[i] for i in range(len(q))])
    twice = set(); L = lambda mo: (once(mo) + once(mo, 2)) / 2 if mo in twice else once(mo); at = lambda mo: L(mo)[:, 1:].mean()          # the mark is learned twice: the mean of its two scores
    def lost(mo, ref): v = gap(L(ref), L(mo)); return v[0], v[0] + 1.645 * v[1]
    tell = lambda mo, ref: "loses {:+.4f} (upper limit {:+.4f})".format(*lost(mo, ref)); full = lambda h: ((), (), h, None, 0)
    say("1 HABIT LIKE THE OTHERS? 18 personal numbers"); learnt([full(h) for h in (0., *HABITS)]); count = full(0.); say(f"    habit as a count                 {at(count):.4f}"); [say(f"    habit as a slow step, speed {h:.2f}  {at(full(h)):.4f}   {tell(full(h), count)}   half of it is forgotten after {np.log(.5) / np.log(1 - h):.0f} choices") for h in HABITS]
    best = max(HABITS, key=lambda h: at(full(h))); yes = lost(full(best), count)[1] < LIM; habit = best if yes else 0.; say(f"    -> {f'HABIT IS LIKE THE OTHERS, with a speed of {best}' if yes else 'the count stays'}"); mark = max((count, full(habit)), key=at); learnt([mark], 2); w = gap(once(mark, 2), once(mark)); twice.add(mark)
    say(f"    THE MARK: 18 personal numbers, {'the count' if mark == count else f'habit with a speed of {best}'}, {at(mark):.4f}. By chance alone its score moves by {w[0]:+.4f}")
    nova = [os.path.exists(M.place(((), ()), k, 1)) for k in FOLDS]
    if all(nova): q = {i: l for k in FOLDS for i, l in get(M.place(((), ()), k, 1))["L"].items()}; base = np.array([q[i] for i in range(len(q))]); say(f"    for comparison, NOVA with 14 personal numbers (script 154): {base[:, 1:].mean():.4f}")
    say("\n2 THE ORDER (quick, not learned again): which number is missed least if everybody has the same value?"); f = place("order", habit); q = get(f) if os.path.exists(f) else dict(path=[], groups={k: get(place(*full(habit), k, 1))["group"][1:] for k in FOLDS}, L=None)
    if q["L"] is None: q["L"] = quick((habit, q["groups"], None, None))[1]
    top = q["L"].mean()
    while len(q["path"]) < m.Q:
        free = [j for j in range(m.Q) if names[j] not in [p[0] for p in q["path"]]]; mid, sd = (np.mean([v(k) for k in FOLDS], 0) for v in (lambda k: q["groups"][k][0], lambda k: np.sqrt(np.diag(q["groups"][k][1])))); jobs = [(habit, q["groups"], j, float(np.clip(mid[j] + v * sd[j], -FAR, FAR))) for j in free for v in LOOKS]
        (j, c), l = max(pool.imap_unordered(quick, jobs, 1), key=lambda v: v[1].mean()); q["groups"] = {k: fix(*q["groups"][k], j, c) for k in FOLDS}; q["path"].append((names[j], c, l.mean() - top)); save(f, q); print(f"  {names[j]} {to_natural(m, names[j], c):.3g}: {l.mean() - top:+.4f}; {(time.time() - t0) / 60:.0f} minutes in all", flush=True)
    for i, (n, c, v) in enumerate(q["path"], 1): say(f"    {m.Q - i:2d} personal numbers left: {SAY[n]:36s}the same for all, {show(n, to_natural(m, n, c)):>6s}   {v:+.4f} against all 18")
    order = [p[0] for p in q["path"]]; of = lambda size, pinned=(), sp=None: (tuple(n for n in names if n in order[:m.Q - size]), pinned, habit, sp, 0); enough = lambda mo: lost(mo, mark)[1] < LIM
    def tried(s): say(f"    {s:2d} personal numbers, {m.Q - s:2d} constants: {at(of(s)):.4f}, {tell(of(s), mark)}   {'enough' if enough(of(s)) else 'no'}")
    say("\n3 HOW FEW PERSONAL NUMBERS? Learned from the start, with the constants. Lost against the mark"); learnt([of(s) for s in SIZES]); [tried(s) for s in SIZES]; size = m.Q
    for s in SIZES:
        if not enough(of(s)): break
        size = s
    if size: learnt([of(size - 1)]); tried(size - 1); size -= enough(of(size - 1))
    now = of(size); say(f"    -> {size} PERSONAL NUMBERS: {', '.join(SAY[n] for n in names if n not in now[0]) or 'none'}")
    say("\n4 ONE SPEED for momentum, route and two-step route?")
    if not {"tau", "tT"} <= set(now[0]): say("    not asked: the speed of momentum or of the route is personal"); speed = None
    else:
        ones = {v: of(size, (("tau", v), ("tT", v)), v) for v in SPEEDS}; learnt(ones.values()); [say(f"    {v:.2f} for all three: {at(mo):.4f}, {tell(mo, mark)}") for v, mo in ones.items()]; v = max(SPEEDS, key=lambda v: at(ones[v])); ok = enough(ones[v]); speed = v if ok else None; now = ones[v] if ok else now; say(f"    -> {f'ONE SPEED: {v}' if ok else 'no: each keeps its own'}")
    say("\n5 ROUND NUMBERS"); final = now; run(judge, [(*now, "all", 1)])
    if len(now[0]) > len(now[1]):
        tries = {"one digit": (*now[:4], 1), "two digits": (*now[:4], 2)}; learnt(tries.values()); run(judge, [(*mo, "all", 1) for mo in tries.values()])
        for t, mo in tries.items():
            v = get(place(*mo, "all", 1))["natural"]; same = np.mean([abs(get(place(*mo, k, 1))["natural"][n] - v[n]) < 1e-9 for k in FOLDS for n in v if n not in dict(now[1])]); say(f"    {t:12s}{at(mo):.4f}, {tell(mo, mark)}; the round values that the five parts of the people give are those of all 400 in {same:.0%} of the cases")
        say(f"    as they are {at(now):.4f}, {tell(now, mark)}"); t = next((t for t, mo in tries.items() if enough(mo)), None); final = tries[t] if t else now; say(f"    -> {t or 'neither: they stay as they are'}")
    z = get(place(*final, "all", 1)); given, group = z["natural"], z["group"]; mu, C = group[1:]; sd = np.sqrt(np.diag(C))
    say(f"\nTHE SMALL SUPERNOVA: {size} personal numbers, {m.Q - size} constants, {at(final):.4f} per choice; {tell(final, mark)} against the mark with 18 personal numbers"); [say(f"  against NOVA with 14 personal numbers: {line(gap(L(final), base))}") for _ in range(all(nova))]
    say("  CONSTANTS, the same for everybody"); [say(f"    {SAY[n]:36s}{show(n, given[n])}") for n in final[0]]; say(f"    {'speed of habit':36s}{habit or 'none, it counts'}"); say(f"    {'speed of the two-step route':36s}{speed or .3}")
    say("  PERSONAL NUMBERS, the middle person (and from 1 spread below to 1 above)"); [say(f"    {SAY[n]:36s}{show(n, to_natural(m, n, mu[j]))} ({show(n, to_natural(m, n, mu[j] - sd[j]))} to {show(n, to_natural(m, n, mu[j] + sd[j]))})") for j, n in enumerate(names) if n not in final[0]]
    say(f"\n6 CAN THE NUMBERS BE READ NOW? {FAKE} made-up people. r: true against found; in brackets how often the truth lies in the 80% range"); ask = (final[0], tuple(given.items()), habit, speed, group); run(read_numbers, [ask]); z = get(place("read", *ask[:4])); word = lambda r: "can be read" if r >= .7 else "partly" if r >= .5 else "no"
    for n, r, i in sorted(zip(z["names"], z["r"], z["inside"]), key=lambda v: -v[1]): say(f"    {SAY.get(n, n):36s}{r:5.2f} ({i:.0%})  {word(r)}")
    f = os.path.join(OUT, "supernova_small.pkl"); save(f, dict(model=MODEL, const=final[0], values=given, habit=habit, speed=speed or .3, group=group, L=L(final), way=P.WAY, script=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest())); say(f"\nFrozen: output/supernova/supernova_small.pkl, SHA-256 {hashlib.sha256(open(f, 'rb').read()).hexdigest()}\n{(time.time() - t0) / 60:.0f} minutes.")
def check():
    rng = np.random.default_rng(8); ok = True; ch = rng.integers(0, 4, 100); ch[1:] = np.where(rng.random(99) < .6, ch[:-1], ch[1:]); net = rng.choice([100., 50, -200, 0, 25], 100); m = P.reader(MODEL); x = rng.normal(0, .7, m.Q).astype(np.float32); plain = m.facts(ch, net); J = lambda d: {k: jnp.asarray(v) for k, v in d.items()}
    def tell(good, text): print(f"  {'PASS' if good else 'FAIL'}  {text}"); return good
    def score(m, x, d): return np.asarray(jax.lax.scan(lambda s, now: m.step(x, s, now), m.begin(x), J(d))[1])
    ok &= tell(np.allclose(slow(ch, 0.), plain["H"], atol=1e-6) and np.allclose(two_steps(ch, .3), plain["two"], atol=1e-6), "habit with speed 0 is the count; the two-step table with .30 is the old one")
    hand = np.array([.05 / (1 - .95 ** 100) * sum((ch[:t] == j) * .95 ** np.arange(t - 1, -1, -1.)) for t in range(100) for j in range(4)]).reshape(100, 4); ok &= tell(np.allclose(slow(ch, .05), hand, atol=1e-6) and all(abs(slow(np.zeros(101, int), h)[100, 0] - 1) < 1e-5 for h in (0., *HABITS)), "habit as a slow step, by hand; 100 picks in a row give 1 for every speed")
    n = m.free.index("tau"); y = x.copy(); y[n] = to_x(m, "tau", .18); less = P.reader((MODEL[0], ("own speed of momentum",))); ok &= tell(np.abs(score(m, jnp.asarray(y), plain) - score(less, jnp.asarray(np.delete(y, n)), less.facts(ch, net))).max() < 1e-4, "a constant gives the same chances as the same number taken out by script 152")
    f = slopes(m); g = np.asarray(f(jnp.asarray(x)[None], J(plain)), float); num = []
    for j in range(m.Q): e = np.zeros(m.Q, np.float32); e[j] = 2e-2; num.append(float(score(m, jnp.asarray(x + e), plain).astype(float).sum() - score(m, jnp.asarray(x - e), plain).astype(float).sum()) / 4e-2)
    ok &= tell(np.abs(g - num).max() < .02 * np.abs(num).max() + .02, f"the slopes against small steps to both sides (largest gap {np.abs(g - num).max():.3f}, largest slope {np.abs(num).max():.1f})")
    A_ = rng.normal(size=(5, 5)); C = A_ @ A_.T + np.eye(5); mu = rng.normal(size=5); mu2, C2 = fix(mu, C, 2, 1.5); o = [0, 1, 3, 4]; i = np.linalg.inv(np.linalg.inv(C)[np.ix_(o, o)]); ok &= tell(np.allclose(C2[np.ix_(o, o)], i, atol=1e-6) and np.allclose(mu2[o], mu[o] + C[o, 2] / C[2, 2] * (1.5 - mu[2])) and mu2[2] == 1.5, "fixing one number of a bell curve")
    X = rng.normal(size=(60, 80, m.Q)) * .5 + rng.normal(size=(60, 1, m.Q)); b = rng.normal(size=(60, 80)) * .1; a1, a2 = em(X, b, 10, 80), m.learn_group(X, b, "full", 1, 10, rounds=80); ok &= tell(np.abs(a1[0] - a2[1][0]).max() < 1e-6 and np.abs(a1[1] - a2[2][0]).max() < 1e-6, "the group is learned as in script 151")
    ok &= tell(abs(to_natural(m, "bm", to_x(m, "bm", 1.56)) - 1.56) < 1e-6 and rounded(m, "tT", to_x(m, "tT", .163), 1) == .2 and abs(np.exp(rounded(m, "w_ev", to_x(m, "w_ev", .246), 2)) - 1.3) < 1e-9 and rounded(m, "betaP", to_x(m, "betaP", -3.73), 1) == -4, "from one scale to the other, and round numbers")
    G = rng.normal(size=(300, 3)) @ np.diag([1, 5, .2]) + [.5, 2, .1]; s = uphill(G); ok &= tell((s * G.sum(0)).sum() > 0 and np.abs(s).max() <= .7 + 1e-9 and np.allclose(np.cross(s, np.linalg.solve((G - G.mean(0)).T @ (G - G.mean(0)) + np.eye(3), G.sum(0))), 0, atol=1e-9), "the step for the constants goes uphill and is at most .7")
    few = M.make_people(MODEL, (m.free, np.zeros(m.Q), np.eye(m.Q) * .3), 12)[:2]; a = learn(reader(), *few, M.start("all"), "check", ("tau", "tT", "bW"), dict(tau=.15, tT=.15)); b = learn(reader(), *few, M.start("all"), "check", tuple(m.free), {}); ok &= tell(abs(to_natural(m, "tau", a[2][0]) - .15) < 1e-6 and abs(to_natural(m, "tT", a[2][1]) - .15) < 1e-6 and abs(a[2][2] - M.start("all")[1][P.OLD_NUMBERS.index("bW")]) > 1e-3 and len(a[0]) == m.Q - 3 and len(b[0]) == 0 and len(b[2]) == m.Q and np.isfinite(b[2]).all(), "given constants stay, the others are learned; also with no personal number at all")
    mu, C = whole(6, [0, 2, 5], [1, 3, 4], np.array([1., 2, 3]), np.eye(3) * 4, np.array([7., 8, 9]), .1); ok &= tell(np.allclose(mu, [1, 7, 2, 8, 9, 3]) and np.allclose(np.diag(C), [4, .01, 4, .01, .01, 4]), "personal numbers and constants in one group"); print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    if sys.argv[1:] == ["check"]: sys.exit(0 if check() else 1)
    o = os.path.join(OUT, "constants.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    os.makedirs(WORK, exist_ok=True); text = []; say = lambda x="": (text.append(x), print(x, flush=True))
    with mp.get_context("spawn").Pool(S.CORES) as pool: say(f"Supernova: which numbers are the same for everybody? {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/155_constants.py" + (". A TEST ON MADE-UP PEOPLE" if TEST else "") + f"\n{len(S.people()['fold'])} open people\n"); search(pool, say)
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
