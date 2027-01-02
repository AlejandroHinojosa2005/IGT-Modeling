#!/usr/bin/env python3
"""The repair network: Supernova stays as it is, and a small network may only add what Supernova misses. Written January 1, 2027, before this run

WHY. A small network that learned only from people's choices in this game (script 102) adds about .012 per choice when it is mixed half and half with Supernova (72 people). What it knows was not found yet: constants for forty patterns (right neighbor, finishing a round, a rhythm of one's own) left almost all of it. But that network had to learn
everything, also what Supernova knows, so it cannot show what is new in it. Here the network gets Supernova's chances for free and pays for every bit that it carries itself. So what stays open is what Supernova misses. Alejandro asked for it on January 1, 2027
THE MODEL. Before every choice Supernova (17 personal numbers, script 155) gives four chances p. The network, an option-wise disentangled recurrent network (script 80), gives every deck a number r. The repaired chances go with p e^r. All r = 0 is Supernova. The network sees the choices, the wins and the losses, and never Supernova's numbers. Supernova's
chances for a person come from a group that was learned without this person's fifth of the people, and stay as they are
SIX KINDS
  both         r moves all four chances
  when         r moves only the chance to stay; which other deck is taken stays Supernova's guess
  where        r moves only the chances among the three other decks; the chance to stay is Supernova's
  no money     as "both", but the network sees only the choices: wins and losses are hidden from it
  with places  as "both", and four constants without a price: a pull to the deck on the right and to the one on the left of the last deck, and the same two for a deck that was never picked. All decks share one rule in this network, so it cannot know which deck lies to the right of another; this kind can
  alone        the same network without Supernova, trained on the same people: the old way, for the comparison (alone, and mixed half and half with Supernova)
HOW. The 400 open people in the five parts of the scripts before. A network that is judged on one fifth learned from the other four (3,000 steps, three starts, as in script 102). Price for a nat that it carries: .00001, .00003, .0001, .0003 or .001. The price for one fifth is the one that is best for the four other fifths. Score: the log chance of the choice,
choices 2 to 100, the mean of the three starts. z = the mean over people divided by its standard error. (People of one fifth are judged by the same networks, so the true error is a little larger than this one)
THE CONTROL. Perhaps Supernova is only a little too sure or not sure enough, or stays a little too much. So two constants, one sharpness for its four log chances and one pull to the last deck, are learned from the same four fifths. "both" has to beat this, too
RULES, set before the run
  0  THE ALARM TEST comes first. 400 people are made by Supernova itself, with numbers that wander and spread as its reader believes: there the network has nothing to find. If it gains there with z > 3 and .001 or more, nothing below counts. (It shows if the method sees things that are not there. It does not show what wrong groups do: real people can spread
     in other ways than a bell curve.) 400 others are made in the same way with two things planted that Supernova does not have: a pull (.8) to the fourth deck after three different ones, and a push (-.8) away from a deck that lost when it was picked last. If the network does not find them by the same measure, it is not strong enough for things of this size:
     then a "no" below says nothing, but a "yes" still counts. The same steps are run for both with "both"
  1  A SMALL NETWORK FINDS SOMETHING THAT SUPERNOVA MISSES if "both" beats Supernova and the control, each with z > 3 and by .001 per choice or more, and gains against Supernova in each of the five fifths
  2  WHEN OR WHERE: each of the two holds against Supernova by the same measure (z > 3 and .001). PLACES: "with places" against "both" by the same measure
  3  MOST OF IT IS IN THE CHOICES ALONE if rule 1 holds and "no money" keeps more than three quarters of the gain of "both" (one-sided 95%, for the difference of .75 x the gain of "both" and the gain of "no money"). (Supernova itself sees the money in every kind, and how a person chooses can give a loss away)
  4  If rule 1 holds, three networks learn from all 400 with the price that most fifths took (if two are taken as often: the higher one), and are frozen. `open` then tests them once on the 200 other people, after the frozen file is committed: better than Supernova, z > 1.645 and .001 or more. These 200 were opened for Supernova on January 1, 2027, and nobody chose
     anything for this network with them. But on January 2, 2027, Claude's small test of this step read them once by mistake, with a network after 40 of its 3,000 steps (+.0003 per choice, z = .9). Nothing was changed because of it, and a test now takes people of the 400 in their place
  5  READING, described only: how many bits each number of the network carries and what it is updated with; which simple facts about the past, and Supernova's own chances, go along with r in people it did not learn from (the share of r that they explain, each alone and all together); for which choices it helps
It does not enter the registered match on the 59 new people. Supernova's chances for the people a network learns from come from groups that also saw the fifth that is judged; the network itself never sees these people.

  ~/.venvs/p4/bin/python scripts/159_repair_network.py check        # a minute or two
  ~/.venvs/p4/bin/python scripts/159_repair_network.py              # if it stops, run it again: finished pieces are kept
  ~/.venvs/p4/bin/python scripts/159_repair_network.py open         # once, only if rule 1 holds
Writes output/supernova/repair.txt and repair.pkl; open: repair_200.txt. Needs scripts 80 and 149 to 155 and their work files (no file of data-raw). P4_CORES sets the cores; REPAIR_TEST=folder: a small test, fewer steps and people, writes there.
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NPROC"): os.environ.setdefault(v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import functools, hashlib, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); TEST = os.environ.get("REPAIR_TEST"); OUT = TEST or os.path.join(ROOT, "output", "supernova"); CORES = max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 2)), 16))
KINDS, PRICES, STARTS, STEPS, SCALE, LIM, BITS = ("both", "when", "where", "no money", "with places", "alone"), (1e-5, 1e-3) if TEST else (1e-5, 3e-5, 1e-4, 3e-4, 1e-3), (0,) if TEST else (0, 1, 2), int(os.environ.get("REPAIR_STEPS", 300)) if TEST else 3000, 277.0, .001, 1 / np.log(2); WIDE = dict(D=6, E=3, hidden=16); MADE, PARTICLES, PLANT = 80 if TEST else 400, 1500 if TEST else 12000, (.8, -.8); SMALL = os.path.join(ROOT, "output", "supernova", "supernova_small.pkl")
PIECES = open(os.path.abspath(__file__), "rb").read().split(b"import os, sys\n", 1)[1].split(b"# " + b"-" * 66 + b" results", 1)[0]          # the code that makes the pieces: a change in the texts or in the report does not throw them away
WORK = os.path.join(OUT, "repair_" + hashlib.sha256(PIECES + repr((PRICES, STARTS, STEPS, MADE, PARTICLES)).encode()).hexdigest()[:10]); at = lambda *a: os.path.join(WORK, "_".join(str(v).replace(" ", "-") for v in a) + ".pkl")
def load(name, file):
    if name in sys.modules: return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
def get(f):
    with open(f, "rb") as h: return pickle.load(h)
def save(f, x):
    with open(f + ".tmp", "wb") as h: pickle.dump(x, h)
    os.replace(f + ".tmp", f)

# ------------------------------------------------------------------ Supernova's four chances (processes that load scripts 149 to 155, with 64-bit numbers)
@functools.lru_cache(1)
def nova():
    """Supernova's equations, its groups (five without one fifth each, and the one of all 400), the 600 people, the fifth of each open person, and a function that gives the four chances before every choice: script 152's reader, asked about all four decks."""
    C = load("constants155", "155_constants.py"); M, P, S = C.M, C.P, C.P.S; m = C.reader(.05); G = {k: get(C.place(("tT",), (), .05, None, 1, k, 1))["group"] for k in range(5)}; G["all"] = get(SMALL)["group"]; d = S.people(); jax, jnp = S.jax, S.jnp; lse, F = jax.scipy.special.logsumexp, jnp.float32; eye = jnp.eye(4, dtype=F); n = PARTICLES; r = F(.5 ** (1 / P.WAY[0]))
    assert all(list(g[0]) == list(m.free) for g in G.values()) and get(SMALL)["model"] == C.MODEL
    @jax.jit
    def four(d, mu, C_, key):
        L = jnp.linalg.cholesky(C_) * F(np.sqrt(P.WAY[1])); k1, k2 = jax.random.split(key); z = jax.random.normal(k1, (n, len(mu)), F); flat = jnp.full(n, -float(np.log(n)), F); many = jax.vmap(m.step, (0, 0, None)); put = lambda z: mu + z @ L.T
        def one(q, i):
            z, s, w, key = q; now = {k: v[i] for k, v in d.items()}; x = put(z); l4 = jnp.stack([many(x, s, {**now, "me": eye[j]})[1] for j in range(4)]); s, l = many(x, s, now); out = lse(w + l4, 1); w = w + l - lse(w + l); key, a, b = jax.random.split(key, 3)
            def again(q): j = m.pick(a, jnp.exp(q[2]), n); return q[0][j], jax.tree_util.tree_map(lambda v: v[j], q[1]), flat
            z, s, w = jax.lax.cond(jnp.exp(-lse(2 * w)) < n / 2, again, lambda q: q, (z, s, w)); return (r * z + jnp.sqrt(1 - r ** 2) * jax.random.normal(b, z.shape, F), s, w, key), out
        return jax.lax.scan(one, (z, jax.vmap(m.begin)(put(z)), flat, k2), jnp.arange(d["me"].shape[0]))[1]
    return m, G, S, d, four, jax, jnp, M, C
def read_job(a):
    """Four log chances before every choice of one person. a: name of the set, number of the person, group, choices, net outcomes."""
    what, i, g, ch, net = a; m, G, _, _, four, jax, jnp, _, _ = nova(); _, mu, C_ = G[g]; x = np.asarray(four({k: jnp.asarray(v) for k, v in m.facts(ch, net).items()}, jnp.asarray(mu, jnp.float32), jnp.asarray(C_, jnp.float32), m.key_("repair", what, int(i))), float); x -= np.log(np.exp(x).sum(1, keepdims=True)); assert np.isfinite(x).all(); return i, x
def people_job(what):
    """open: the 400 and their fifths. shut: the 200 others. complete, planted: made-up people with known cards of the 400."""
    f = at("people", what)
    if os.path.exists(f): return
    m, G, S, d, _, jax, jnp, M, C = nova(); e, _ = S.everybody()
    if what in ("open", "shut"): i = np.asarray(d["index"] if what == "open" else d["index"][:60] if TEST else d["shut"]); save(f, dict(ch=e["ch"][i], win=e["win"][i], loss=e["loss"][i], fold=np.asarray(d["fold"]) if what == "open" else None, ids=[tuple(e["ids"][j]) for j in i], index=i)); return
    i = np.asarray(d["index"]); c, w, l = (e[k][i].ravel() for k in ("ch", "win", "loss")); cards = [np.flatnonzero(c == j) for j in range(4)]; rng = np.random.default_rng([159, what == "planted"]); _, mu, C_ = G["all"]; n = MADE; r, L = .5 ** (1 / C.P.WAY[0]), np.linalg.cholesky(C_) * np.sqrt(C.P.WAY[1]); y = rng.normal(size=(n, m.Q)); eye = np.eye(4, dtype=np.float32)
    numbers = lambda y: (lambda X: (X, *(np.asarray(jax.vmap(m.natural)(X), float)[:, m.ORDER.index(k)] for k in ("g_in", "g_out"))))(jnp.asarray(mu + y @ L.T, jnp.float32)); X, into, out = numbers(y); z = rng.random(n) < into / (into + out + 1e-6); s = jax.vmap(m.begin)(X); go = jax.jit(lambda X, s, d, z: jax.vmap(lambda x, s, d, z: M.in_gear(m, x, s, d, z))(X, s, d, z)); ch, win, loss = np.zeros((n, 100), int), np.zeros((n, 100)), np.zeros((n, 100))
    for t in range(100):
        net = win - loss; X, into, out = numbers(y); q = [m.facts(np.r_[ch[i, :t], 0].astype(int), np.r_[net[i, :t], 1.]) for i in range(n)]; now = {k: np.stack([v[k][t] for v in q]) for k in q[0]}; u = np.stack([np.asarray(go(X, s, {**now, "me": np.tile(eye[j], (n, 1))}, z)[1], float) for j in range(4)], 1)
        if what == "planted": u = u + tilt(ch[:, :t], net[:, :t])
        u = np.exp(u - u.max(1, keepdims=True)); u /= u.sum(1, keepdims=True); c = np.minimum((u.cumsum(1) < rng.random((n, 1))).sum(1), 3); k = np.array([rng.choice(cards[j]) for j in c]); ch[:, t], win[:, t], loss[:, t] = c, w[k], l[k]; v = w[k] - l[k]; now.update(me=eye[c], sg=np.sign(v).astype(np.float32), size=np.where(v == 0, 1, np.abs(v) / 100).astype(np.float32)); s, _ = go(X, s, now, z); v = rng.random(n); z = np.where(z, v >= out, v < into); y = r * y + np.sqrt(1 - r ** 2) * rng.normal(size=y.shape)
    save(f, dict(ch=ch, win=win, loss=loss, fold=np.arange(n) % 5, ids=None, index=None))
def tilt(ch, net):
    """What is planted, before the choice after these: a pull to the fourth deck after three different ones, a push away from a deck that lost when it was picked last."""
    n, t = ch.shape; u = np.zeros((n, 4)); last = np.zeros((n, 4), bool)
    for k in range(t): last[np.arange(n), ch[:, k]] = net[:, k] < 0
    u += PLANT[1] * last
    if t > 2: a, b, c = ch[:, -1], ch[:, -2], ch[:, -3]; w = (a != b) & (b != c) & (a != c); u[w, 6 - a[w] - b[w] - c[w]] += PLANT[0]
    return u
def chances(pool, what):
    """Supernova's chances for a set of people: people x 100 x 4."""
    f = at("nova", what)
    if os.path.exists(f): return get(f)
    d = get(at("people", what)); n = len(d["ch"]); g = lambda i: int(d["fold"][i]) if what == "open" else "all"; x = dict(pool.imap_unordered(read_job, [(what, i, g(i), d["ch"][i], (d["win"] - d["loss"])[i]) for i in range(n)], 4)); x = np.array([x[i] for i in range(n)]); save(f, x); return x

# ------------------------------------------------------------------ the networks (processes that load script 80 only, with 32-bit numbers)
@functools.lru_cache(1)
def net80():
    N = load("net80", "80_p4_network.py"); jnp = N.jnp; lse = N.jax.scipy.special.logsumexp; assert not N.jax.config.jax_enable_x64; init = N.init; N.init = lambda key, **o: {**init(key, **o), "places": jnp.zeros(4)}          # the four constants; they stay 0 where the places are hidden
    def objective(p, d, K, key, beta): r, kl, _ = N.run(p, d, K, key, True); r = r + d["places"] @ p["places"]; l = (repaired(d, r, jnp, lse) * N.jax.nn.one_hot(d["choice"], 4)).sum(-1); return -(l * d["score"]).sum() / d["score"].sum() + beta * sum(k.sum() for k in kl)
    N.objective = objective; return N          # this copy of script 80 only
def repaired(d, r, jnp, lse):
    """The four log chances after the repair. d: offset = Supernova's log chances, last = the deck before (0 or 1 for each deck), kind = 1 for each person in the place of its kind (both, when, where, alone)."""
    o, last, k = d["offset"], d["last"], d["kind"][:, None, :]; norm = lambda v: v - lse(v, -1, keepdims=True); inf = lambda v: jnp.where(last > 0, -1e9, v); stay = (o * last).sum(-1, keepdims=True); leave = lse(inf(o), -1, keepdims=True); rest = o - leave; w = lse(inf(rest + r), -1, keepdims=True); more = (r * last).sum(-1, keepdims=True) - w; both = jnp.logaddexp(stay + more, leave)
    when = jnp.where(last > 0, stay + more, leave + rest) - both; where = jnp.where(last > 0, stay, leave + rest + r - w); return k[..., 0:1] * norm(o + r) + k[..., 1:2] * when + k[..., 2:3] * where + k[..., 3:4] * norm(r)
def pack(d, off, kind, i=slice(None)):
    ch, win, loss, off = (v[i] for v in (d["ch"], d["win"], d["loss"], off)); n, T = ch.shape; f = lambda v: np.asarray(v, np.float32); one = np.ones((n, T)); reset, score = 0 * one, one.copy(); reset[:, 0] = 1; score[:, 0] = 0; last = np.zeros((n, T, 4)); last[:, 0, 0] = 1; last[:, 1:] = np.eye(4)[ch[:, :-1]]; see = 0. if kind == "no money" else 1. / SCALE
    return dict(choice=ch.astype(np.int32), gain=f(win * see), loss=f(loss * see), left=f(0 * one), reset=f(reset), score=f(score), seen=f(one), offset=f(off), last=f(last), places=f(places(ch) * (kind == "with places")), kind=f(np.tile(np.eye(4)[{"both": 0, "no money": 0, "with places": 0, "when": 1, "where": 2, "alone": 3}[kind]], (n, 1))), n_options=4, batch=64)
def places(ch):
    """For each deck before every choice: is it the one to the right, to the left of the last deck, and the same if it was never picked. People x 100 x 4 x 4."""
    n, T = ch.shape; out = np.zeros((n, T, 4, 4)); new = np.ones((n, 4), bool); i = np.arange(n)
    for t in range(1, T):
        a = ch[:, t - 1]; new[i, a] = False
        for k, s in enumerate((1, -1)): b = a + s; w = (b >= 0) & (b < 4); out[i[w], t, b[w], k] = 1; out[i[w], t, b[w], k + 2] = new[i[w], b[w]]
    return out
def play(N, p, q):
    """The four repaired log chances, and r (people x 100 x 4), without noise."""
    L, R = [], []
    for a in range(0, len(q["choice"]), 128): b = N.take(q, slice(a, a + 128)); r = N.run(p, b, 4, N.jax.random.PRNGKey(0), False)[0] + b["places"] @ N.jnp.asarray(p["places"]); L.append(np.asarray(repaired(b, r, N.jnp, N.jax.scipy.special.logsumexp))); R.append(np.asarray(r))
    return np.concatenate(L).astype(float), np.concatenate(R).astype(float)
def net_job(a):
    """One network. k: the fifth that it does not see and is judged on; all: it learns from everybody."""
    what, kind, price, start, k = a; f = at("net", *a); t0 = time.time()
    if os.path.exists(f): return a, 0.
    N = net80(); d, off = get(at("people", what)), get(at("nova", what)); tr = np.ones(len(off), bool) if k == "all" else d["fold"] != k; p, _ = N.train([pack(d, off, kind, tr)], [], price, seed=start, steps=STEPS, warmup=STEPS // 4, every=STEPS, **WIDE); p = N.jax.tree_util.tree_map(np.asarray, p); r = dict(p=p)
    if k != "all": q = pack(d, off, kind, ~tr); l, x = play(N, p, q); assert np.isfinite(l).all(); r.update(l=np.take_along_axis(l, d["ch"][~tr][..., None], -1)[..., 0], r=x, info=[np.asarray(v) for v in N.information(p, q)])
    else: r["info"] = [np.asarray(v) for v in N.information(p, pack(d, off, kind))]
    save(f, r); return a, (time.time() - t0) / 60

# ------------------------------------------------------------------ results
def z_of(x): s = x.std(ddof=1); return float(x.mean() / (s / np.sqrt(len(x)))) if s > 0 else 0.
def line(x): e = x.std(ddof=1) / np.sqrt(len(x)); return f"{x.mean():+.4f} per choice ({x.mean() - 1.96 * e:+.4f} to {x.mean() + 1.96 * e:+.4f}), z = {z_of(x):.2f}, better for {np.mean(x > 0):.0%}"
per = lambda l: l[:, 1:].mean(1); counts = lambda x: z_of(x) > 3 and x.mean() >= LIM
def judged(what, kind, fold):
    """(log chances, r) of the people from networks that did not see them, with the price that is best for the other fifths; and the prices taken."""
    R = {(p, s): [get(at("net", what, kind, p, s, k)) for k in range(5)] for p in PRICES for s in STARTS}; L = {p: np.zeros((len(STARTS), len(fold), 100)) for p in PRICES}; X = {p: np.zeros((len(STARTS), len(fold), 100, 4)) for p in PRICES}
    for (p, s), q in R.items():
        for k in range(5): L[p][STARTS.index(s), fold == k] = q[k]["l"]; X[p][STARTS.index(s), fold == k] = q[k]["r"]
    out, r, took = np.zeros((len(STARTS), len(fold), 100)), np.zeros((len(STARTS), len(fold), 100, 4)), []
    for k in range(5): p = max(PRICES, key=lambda p: per(L[p].mean(0))[fold != k].mean()); out[:, fold == k], r[:, fold == k] = L[p][:, fold == k], X[p][:, fold == k]; took.append(p)
    return out, r, took, {p: per(L[p].mean(0)).mean() for p in PRICES}
def facts(ch, net):
    """Simple facts about the past, before every choice and for every deck: people x 100 x 4 each."""
    n, T = ch.shape; eye = np.eye(4); F = {k: np.zeros((n, T, 4)) for k in ("the last deck", "the last deck x log of the choices in a row there", "the last deck after a net loss", "the last deck in the first 10 choices", "the deck 2 ago", "the deck 3 ago", "the deck 4 ago", "the deck 5 ago", "never picked", "the fourth deck after three different ones", "it lost when it was picked last", "log of the choices since it was picked", "share of all picks", "share of the last 10 picks", "mean outcome of its cards", "its last outcome", "where I went last time from here", "the last outcome was good: all other decks")}          # no places: the network cannot see them
    for i in range(n):
        N, tot, last, seen, run, went = np.zeros(4), np.zeros(4), np.zeros(4), np.full(4, -1.), 0, {}
        for t in range(T):
            if t:
                a = ch[i, t - 1]; y = net[i, t - 1] / 100; g = lambda k, v: F[k][i].__setitem__(t, v); h = eye[a]; g("the last deck", h); g("the last deck x log of the choices in a row there", h * np.log(run)); g("the last deck after a net loss", h * (y < 0)); g("the last deck in the first 10 choices", h * (t < 10))
                for k in (2, 3, 4, 5):
                    if t >= k: g(f"the deck {k} ago", eye[ch[i, t - k]] * (1 - h))
                g("never picked", 1. * (N == 0))
                if t > 2 and len({*ch[i, t - 3:t]}) == 3: g("the fourth deck after three different ones", eye[6 - ch[i, t - 3:t].sum()])
                g("it lost when it was picked last", 1. * (last < 0)); g("log of the choices since it was picked", np.log(np.where(seen >= 0, t - seen, t + 1))); g("share of all picks", N / t); g("share of the last 10 picks", eye[ch[i, max(0, t - 10):t]].mean(0)); g("mean outcome of its cards", np.sign(tot) * np.sqrt(np.abs(tot / np.maximum(N, 1)))); g("its last outcome", np.sign(last) * np.sqrt(np.abs(last))); g("the last outcome was good: all other decks", (1 - h) * (y > 0))
                if a in went: g("where I went last time from here", eye[went[a]])
            c = ch[i, t]; run = run + 1 if t and c == ch[i, t - 1] else 1
            if t and c != ch[i, t - 1]: went[ch[i, t - 1]] = c
            N[c] += 1; tot[c] += net[i, t] / 100; last[c] = net[i, t] / 100; seen[c] = t
    return F
def explained(r, F):
    """The share of r (over the four decks, without its mean) that facts explain, each alone and all together, with the slope."""
    mid = lambda v: (v - v.mean(-1, keepdims=True))[:, 1:].reshape(-1); y = mid(r)
    if not (y ** 2).sum() > 0: return 0., {k: (0., 0.) for k in F}, {k: (0., 0.) for k in F}, 0.
    X = np.stack([mid(v) for v in F.values()], 1); all_ = np.linalg.lstsq(X, y, rcond=None)[0]; one = {}
    for j, k in enumerate(F): x = X[:, j]; s = float(x @ x); b = float(x @ y) / s if s else 0.; one[k] = (1 - ((y - b * x) ** 2).sum() / (y ** 2).sum(), b)
    return 1 - ((y - X @ all_) ** 2).sum() / (y ** 2).sum(), one, {k: (b, abs(b) * X[:, j].std()) for j, (k, b) in enumerate(zip(F, all_))}, float(np.sqrt((y ** 2).mean()))
def two_constants(off, ch, fold):
    """The control: one sharpness and one pull to the last deck, learned from four fifths, judged on the fifth one."""
    from scipy.optimize import minimize
    last = np.eye(4)[ch[:, :-1]]; o, c = off[:, 1:], ch[:, 1:]; out = np.zeros(ch.shape); took = []
    def logp(b, w): u = b[0] * o[w] + b[1] * last[w]; u = u - u.max(-1, keepdims=True); return u - np.log(np.exp(u).sum(-1, keepdims=True))
    for k in range(5): b = minimize(lambda b: -np.take_along_axis(logp(b, fold != k), c[fold != k][..., None], -1).mean(), [1., 0.], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-8)).x; out[fold == k, 1:] = np.take_along_axis(logp(b, fold == k), c[fold == k][..., None], -1)[..., 0]; took.append(b)
    return out, np.mean(took, 0)
def sorts(ch, net):
    n = len(ch); stay, lost, first = (np.zeros((n, 100), bool) for _ in range(3)); stay[:, 1:] = ch[:, 1:] == ch[:, :-1]; lost[:, 1:] = net[:, :-1] < 0; T = np.broadcast_to(np.arange(1, 101), (n, 100))
    for t in range(1, 100): first[:, t] = (ch[:, :t] != ch[:, t:t + 1]).all(1)
    return {"leaves, the last card was no net loss": (T > 1) & ~stay & ~lost, "leaves after a net loss": (T > 1) & ~stay & lost, "stays, the last card was no net loss": stay & ~lost, "stays after a net loss": stay & lost, "first visit to a deck": first, "choices 2 to 10": (T > 1) & (T < 11), "choices 11 to 50": (T > 10) & (T < 51), "choices 51 to 100": T > 50}
def carries(r):
    """In bits: what each number of the network carries, and what it is updated with (above .1 nats)."""
    own = [f"h{j + 1}" for j in range(WIDE["D"])] + [f"g{j + 1}" for j in range(WIDE["E"])]; IN, GIN = ["chosen", "gain", "loss", "left"] + own, ["gain", "loss", "left"] + own; I = r["info"]; name = lambda row, names: ", ".join(names[k] for k in np.argsort(-row) if row[k] > .1) or "nothing"
    return [f"h{j + 1}, for every deck: {BITS * I[0][j]:.2f} bits, from {name(I[2][j], IN)}" for j in np.argsort(-I[0]) if I[0][j] > .1] + [f"g{j + 1}, for the whole game: {BITS * I[1][j]:.2f} bits, from {name(I[3][j], GIN)}" for j in np.argsort(-I[1]) if I[1][j] > .1] or ["nothing: the network is closed"]
def main_run(say):
    t0 = time.time(); sets = ("open", "complete", "planted")
    with mp.get_context("spawn").Pool(CORES) as pool: list(pool.imap_unordered(people_job, sets)); off = {w: chances(pool, w) for w in sets}          # these processes end before the networks begin
    D = {w: get(at("people", w)) for w in sets}; base = {w: np.take_along_axis(off[w], D[w]["ch"][..., None], -1)[..., 0] for w in sets}; d = D["open"]; fold = d["fold"]; net = d["win"] - d["loss"]
    jobs = [("open", kind, p, s, k) for kind in KINDS for p in PRICES for s in STARTS for k in range(5)] + [(w, "both", p, s, k) for w in sets[1:] for p in PRICES for s in STARTS for k in range(5)]; done = [0]
    with mp.get_context("spawn").Pool(CORES) as nets:
        def train(jobs):
            for i, (a, t) in enumerate(nets.imap_unordered(net_job, jobs, 1), 1): print(f"  {a}: {t:.1f} minutes ({i}/{len(jobs)}); {(time.time() - t0) / 60:.0f} in all", flush=True) if t > .01 else None
        train(jobs); a = get(SMALL)["L"]; say(f"{len(fold)} open people. Supernova with its four chances {per(base['open']).mean():.4f}; script 155 had {per(np.asarray(a, float)).mean():.4f}"); R = {k: judged("open", k, fold) for k in KINDS}; gain = {k: per(R[k][0].mean(0)) - per(base["open"]) for k in KINDS}; show = lambda q: f"prices taken {', '.join(f'{p:g}' for p in q[2])}; by price " + ", ".join(f"{p:g}: {v:.4f}" for p, v in q[3].items())
        say("\n0 THE ALARM TEST, made-up people"); C = {w: judged(w, "both", D[w]["fold"]) for w in sets[1:]}; x = {w: per(C[w][0].mean(0)) - per(base[w]) for w in sets[1:]}; best = off["planted"] + np.stack([tilt(D["planted"]["ch"][:, :t], (D["planted"]["win"] - D["planted"]["loss"])[:, :t]) for t in range(100)], 1); best -= np.log(np.exp(best).sum(-1, keepdims=True)); ideal = per(np.take_along_axis(best, D["planted"]["ch"][..., None], -1)[..., 0]) - per(base["planted"])
        say(f"  made by Supernova, nothing is missing: {line(x['complete'])}   {'FALSE ALARM' if counts(x['complete']) else 'no alarm'}\n    {show(C['complete'])}\n  with two things planted: {line(x['planted'])}   {'FOUND' if counts(x['planted']) else 'NOT FOUND'}; the planted things themselves, added to Supernova, would give {ideal.mean():+.4f}\n    {show(C['planted'])}"); fine, strong = not counts(x["complete"]), counts(x["planted"]); say(f"  {'THE ALARM TEST IS PASSED' if fine else 'THE ALARM TEST FAILED: NOTHING BELOW COUNTS'}; " + ("the method is strong enough for the planted things" if strong else 'the method is not strong enough for the planted things: a "no" below says nothing'))
        say("\nTHE 400 PEOPLE, each network judged on people it did not learn from; against Supernova")
        for k in KINDS: say(f"  {k:10s}{per(R[k][0].mean(0)).mean():9.4f}   {line(gain[k])}\n            {show(R[k])}")
        mix = per((np.logaddexp(base["open"][None], R["alone"][0]) - np.log(2)).mean(0)); say(f"  half Supernova, half the network alone {mix.mean():.4f}   {line(mix - per(base['open']))}; \"both\" against this mix: {line(per(R['both'][0].mean(0)) - mix)}")
        flat, b = two_constants(off["open"], d["ch"], fold); control = per(flat) - per(base["open"]); more = gain["both"] - control; fifths = [gain["both"][fold == k].mean() for k in range(5)]; spot = gain["with places"] - gain["both"]; spots = np.mean([get(at("net", "open", "with places", R["with places"][2][k], s, k))["p"]["places"] for k in range(5) for s in STARTS], 0); say(f"  the control: sharpness {b[0]:.3f}, pull to the last deck {b[1]:+.3f}: {line(control)}; \"both\" against it: {line(more)}\n  \"both\" in the five fifths: " + ", ".join(f"{v:+.4f}" for v in fifths) + f"\n  \"with places\" against \"both\": {line(spot)}; its constants, the mean of all networks that were taken: right {spots[0]:+.2f}, left {spots[1]:+.2f}, right and never picked {spots[2]:+.2f} more, left and never picked {spots[3]:+.2f} more")
        one = counts(gain["both"]) and counts(more) and min(fifths) > 0; lost = gain["both"] - gain["no money"]; keep = .75 * gain["both"] - gain["no money"]; up = keep.mean() + 1.645 * keep.std(ddof=1) / np.sqrt(len(keep)); say(f"\nTHE RULES{'' if fine else ' (they do not count)'}\n  1 {'A SMALL NETWORK FINDS SOMETHING THAT SUPERNOVA MISSES' if one else 'NOT SHOWN that a small network finds something that Supernova misses'}\n  2 WHEN people leave: {'found' if counts(gain['when']) else 'not shown'}; WHERE they go: {'found' if counts(gain['where']) else 'not shown'}; PLACES on top: {'found' if counts(spot) else 'not shown'}")
        say(f"  3 without the money it loses {lost.mean():+.4f} of {gain['both'].mean():+.4f}: " + ("MOST OF IT IS IN THE CHOICES ALONE" if one and up < 0 else "rule 1 does not hold, so nothing is said" if not one else "money is a part of it, or it cannot be told")); took = R["both"][2]; price = max(PRICES, key=lambda p: (took.count(p), p)); train([("open", "both", price, s, "all") for s in STARTS]); Z = [get(at("net", "open", "both", price, s, "all")) for s in STARTS]
    say(f"\n5 READING (described). Three networks from all 400 people, price {price:g}")
    for s, r in zip(STARTS, Z): say(f"  start {s}: " + "\n           ".join(carries(r)))
    F = {**facts(d["ch"], net), "Supernova's own log chance": off["open"]}; r = R["both"][1]; say("  What goes along with r, in people the network did not learn from (share of r explained; slope)")
    for s in range(len(STARTS)):
        all_, alone, slopes, sd = explained(r[s], F); say(f"    start {STARTS[s]}: size of r {sd:.3f}; all {len(F)} facts together {all_:.0%}. The best alone: " + "; ".join(f"{k} {v[0]:.0%} ({v[1]:+.2f})" for k, v in sorted(alone.items(), key=lambda v: -v[1][0])[:6])); top = sorted(slopes, key=lambda k: -slopes[k][1])[:8]; say("      together, the strongest: " + "; ".join(f"{k} {slopes[k][0]:+.2f}" for k in top))
    x = (r - r.mean(-1, keepdims=True))[:, :, 1:]; say("    do the starts agree? correlation of their r: " + ", ".join(f"{np.corrcoef(x[a].ravel(), x[b].ravel())[0, 1]:.2f}" for a in range(len(STARTS)) for b in range(a))) if len(STARTS) > 1 else None
    g = R["both"][0].mean(0) - base["open"]; say("  For which choices it helps")
    for k, w in sorts(d["ch"], net).items(): t = np.where(w, g, 0).sum(1) / 99; say(f"    {k:40s}{w[:, 1:].mean():5.0%} of the choices; {g[w].mean():+.4f} for one of them; {t.mean():+.4f} per choice of the whole game (z {z_of(t):.1f})")
    save(os.path.join(OUT, "repair.pkl"), dict(price=price, nets=[z["p"] for z in Z], rule_1=bool(one and fine), control=b, r=r.astype(np.float32), nova=off["open"].astype(np.float32), index=d["index"], pieces=hashlib.sha256(PIECES).hexdigest())); say(f"\nFrozen: repair.pkl, SHA-256 {hashlib.sha256(open(os.path.join(OUT, 'repair.pkl'), 'rb').read()).hexdigest()}\n{(time.time() - t0) / 60:.0f} minutes.")
def open_run(say):
    z = get(os.path.join(OUT, "repair.pkl"))
    if z["pieces"] != hashlib.sha256(PIECES).hexdigest(): sys.exit("repair.pkl was made by another version of this script.")
    if not z["rule_1"]: sys.exit("Rule 1 did not hold, or the alarm test failed: the 200 stay as they are.")
    with mp.get_context("spawn").Pool(CORES) as pool: list(pool.imap_unordered(people_job, ("shut",))); off = chances(pool, "shut")
    d = get(at("people", "shut")); save(at("frozen"), z["nets"])
    with mp.get_context("spawn").Pool(1) as one: L = one.apply(play_frozen)
    pick = lambda l: per(np.take_along_axis(l, d["ch"][..., None], -1)[..., 0]); base = pick(off); x = per(L.mean(0)) - base; u = off.copy(); u[:, 1:] = z["control"][0] * off[:, 1:] + z["control"][1] * np.eye(4)[d["ch"][:, :-1]]; u -= np.log(np.exp(u - u.max(-1, keepdims=True)).sum(-1, keepdims=True)) + u.max(-1, keepdims=True); say(f"THE 200 OTHER PEOPLE, for the repair network. {time.strftime('%Y-%m-%d %H:%M')}. {len(x)} people, choices 2 to 100; everything learned from the 400\n\n  Supernova {base.mean():.4f}\n  repaired  {per(L.mean(0)).mean():.4f}\n\n{'THE REPAIR HOLDS for other people' if z_of(x) > 1.645 and x.mean() >= LIM else 'NOT SHOWN that the repair holds for other people'}: {line(x)}\nDescribed: against the control with two constants {line(per(L.mean(0)) - pick(u))}")
def play_frozen():
    N = net80(); d, off = get(at("people", "shut")), get(at("nova", "shut")); return np.array([np.take_along_axis(play(N, p, pack(d, off, "both"))[0], d["ch"][..., None], -1)[..., 0] for p in get(at("frozen"))])
def check_nets():
    """In a process without 64-bit numbers."""
    N = net80(); jnp, lse = N.jnp, N.jax.scipy.special.logsumexp; rng = np.random.default_rng(4); n = 6; d = dict(ch=rng.integers(0, 4, (n, 100)), win=rng.choice([50., 100], (n, 100)), loss=rng.choice([0., 250, 0], (n, 100))); off = rng.normal(0, 1, (n, 100, 4)); off -= np.log(np.exp(off).sum(-1, keepdims=True)); r = rng.normal(0, 1, (n, 100, 4)); out = []; soft = lambda v: np.exp(v) / np.exp(v).sum()
    L = {k: np.asarray(repaired({a: jnp.asarray(b) for a, b in pack(d, off, k).items() if a in ("offset", "last", "kind")}, jnp.asarray(r, jnp.float32), jnp, lse), float) for k in KINDS}; bad = {k: 0. for k in KINDS}
    for i in range(n):
        for t in range(1, 100):
            p = np.exp(off[i, t]); a = d["ch"][i, t - 1]; o = [j for j in range(4) if j != a]; b = p * np.exp(r[i, t]); b /= b.sum(); when = p * (1 - b[a]) / (1 - p[a]); when[a] = b[a]; where = p.copy(); where[o] = (1 - p[a]) * b[o] / b[o].sum(); want = {"both": b, "no money": b, "with places": b, "when": when, "where": where, "alone": soft(r[i, t])}
            for k in KINDS: bad[k] = max(bad[k], np.abs(np.exp(L[k][i, t]) - want[k]).max())
    out.append((max(bad.values()) < 1e-5, f"the kinds against the same by hand, largest gap {max(bad.values()):.0e}")); z = np.asarray(repaired({a: jnp.asarray(b) for a, b in pack(d, off, "both").items() if a in ("offset", "last", "kind")}, 0 * jnp.asarray(r, jnp.float32), jnp, lse)); out.append((np.abs(z - off).max() < 1e-5, "r = 0 gives Supernova back"))
    p = N.init(N.jax.random.PRNGKey(1), **WIDE); e = {k: v.copy() for k, v in d.items()}; e["ch"][:, 59:] = (e["ch"][:, 59:] + 1) % 4; e["win"][:, 59:] = 9; e["loss"][:, 59:] = 700; off2 = off.copy(); off2[:, 60:] = -1.386; p = {**p, "places": np.array([.5, -.4, .3, .2])}; (la, a), (lb, b) = (play(N, p, pack(u, v, "with places")) for u, v in ((d, off), (e, off2))); out.append((np.array_equal(a[:, :60], b[:, :60]) and np.array_equal(la[:, :60], lb[:, :60]) and not np.allclose(a[:, 60:], b[:, 60:]), "neither r nor the repaired chances see the choice that they are asked about, its card, or anything after it")); e = {**d, "win": d["win"] * 3, "loss": d["loss"] * 0}; out.append((np.array_equal(play(N, p, pack(d, off, "no money"))[1], play(N, p, pack(e, off, "no money"))[1]), '"no money" does not see wins and losses')); v = places(np.array([[1, 2, 3, 0, 0]])); out.append((v[0, 1].T.tolist() == [[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]] and v[0, 3, :, 0].sum() == 0 and v[0, 4].T.tolist() == [[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]] and v[0, 0].sum() == 0, "right, left and never picked, by hand")); g = N.jax.grad(N.objective)({k: N.jax.tree_util.tree_map(jnp.asarray, w) for k, w in p.items()}, N.take(pack(d, off, "when"), slice(0, 4)), 4, N.jax.random.PRNGKey(2), 1e-4); out.append((all(np.isfinite(np.asarray(w)).all() for w in N.jax.tree_util.tree_leaves(g)) and np.abs(np.asarray(g["places"])).max() == 0, "the slopes are finite, and the places stay out where they are hidden")); g = N.jax.grad(N.objective)({k: N.jax.tree_util.tree_map(jnp.asarray, w) for k, w in p.items()}, N.take(pack(d, off, "with places"), slice(0, 4)), 4, N.jax.random.PRNGKey(2), 1e-4); i = N.information(p, pack(d, off, "with places")); out.append((np.isfinite(np.asarray(g["places"])).all() and np.abs(np.asarray(g["places"])).min() > 0 and len(i) == 4 and all(np.isfinite(np.asarray(v)).all() for v in i), "the places are learned where they are seen, and the bits can be counted")); return out
def check():
    ok = True; rng = np.random.default_rng(3)
    def tell(good, text): nonlocal ok; ok &= bool(good); print(f"  {'PASS' if good else 'FAIL'}  {text}")
    with mp.get_context("spawn").Pool(1) as one: [tell(*v) for v in one.apply(check_nets)]
    ch = np.array([[0, 1, 2, 3, 3, 0, 1, 1]]); net = np.array([[50., -50, 50, 50, -200, 50, 50, 50]]); a = [tilt(ch[:, :t], net[:, :t])[0].tolist() for t in range(8)]; tell(a[3] == [0, -.8, 0, .8] and a[2] == [0, -.8, 0, 0] and np.allclose(a[7], [0, 0, .8, -.8]) and a[0] == [0, 0, 0, 0], "what is planted, by hand"); F = facts(ch, net); tell(F["the fourth deck after three different ones"][0, 3].tolist() == [0, 0, 0, 1] and F["the deck 2 ago"][0, 4].tolist() == [0, 0, 1, 0] and F["never picked"][0, 2].tolist() == [0, 0, 1, 1] and F["where I went last time from here"][0, 6].tolist() == [0, 1, 0, 0] and F["it lost when it was picked last"][0, 6].tolist() == [0, 1, 0, 1], "the simple facts, by hand")
    r = 2 * F["the last deck"] - F["the deck 3 ago"]; s, one_, all_, _ = explained(r, F); tell(s > .999 and max(one_.values())[0] < s, "the facts explain an r that is made of two of them")
    m, G, S, d, four, jax, jnp, M, C = nova(); i = int(d["index"][0]); e, _ = S.everybody(); c, y = e["ch"][i], (e["win"] - e["loss"])[i]; x = read_job(("check", 0, int(d["fold"][0]), c, y))[1]; tell(np.allclose(np.exp(x).sum(1), 1), "Supernova's four chances add up to 1"); g = G[int(d["fold"][0])]; old = np.asarray(m.drift(m.facts(c, y), m.pack(np.zeros(1), np.asarray(g[1])[None], np.asarray(g[2])[None]), C.P.WAY, m.moves("all"), m.key_("check"), PARTICLES), float); tell(abs(x[np.arange(100), c].mean() - old.mean()) < (.05 if TEST else .012), f"and the one of the real choice agrees with script 152's reader: {x[np.arange(100), c].mean():.4f} and {old.mean():.4f} per choice for one person")
    c2, y2 = c.copy(), y.copy(); c2[60:], y2[59:] = (c[60:] + 1) % 4, -900; x2 = read_job(("check", 0, int(d["fold"][0]), c2, y2))[1]; tell(np.array_equal(x[:60], x2[:60]) and not np.allclose(x[60:], x2[60:]), "Supernova's chances do not see later choices and cards"); f = {k: np.asarray(v) for k, v in m.facts(c, y).items()}; s = m.begin(jnp.asarray(g[1], jnp.float32)); now = {k: v[0] for k, v in f.items()}; a, b = (float(m.step(jnp.asarray(g[1], jnp.float32), s, {**now, **w})[1]) for w in ({}, dict(sg=np.float32(-1), size=np.float32(25)))); tell(a == b, "the chances do not see the card that comes after the choice"); rng = np.random.default_rng(1); q = rng.normal(0, 1, (200, 100, 4)); q -= np.log(np.exp(q).sum(-1, keepdims=True)); c = np.zeros((200, 100), int)
    for t in range(100): v = .7 * q[:, t] + (.5 * np.eye(4)[c[:, t - 1]] if t else 0); v = np.exp(v) / np.exp(v).sum(1, keepdims=True); c[:, t] = np.minimum((v.cumsum(1) < rng.random((200, 1))).sum(1), 3)
    b = two_constants(q, c, np.arange(200) % 5)[1]; tell(abs(b[0] - .7) < .05 and abs(b[1] - .5) < .08, f"the control finds its two constants again: {b[0]:.2f} and {b[1]:.2f} (made with .70 and .50)")
    print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    if what not in ("check", "run", "open"): sys.exit("check, open, or nothing")
    if what == "check": sys.exit(0 if check() else 1)
    o = os.path.join(OUT, "repair_200.txt" if what == "open" else "repair.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    os.makedirs(WORK, exist_ok=True); text = []; say = lambda x="": (text.append(x), print(x, flush=True))
    if what == "open": open_run(say)
    else: say(f"The repair network: what does Supernova miss? {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/159_repair_network.py" + (". A TEST" if TEST else "")); main_run(say)
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
