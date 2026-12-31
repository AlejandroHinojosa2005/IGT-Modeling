#!/usr/bin/env python3
"""NOVA's rematch in the Iowa Gambling Task. Alejandro's wish of December 30, 2026: "I want to know what my NOVA is capable of". Exploration; the rules below were written before the run.

Paper 4's registered prediction H3b failed in the good direction: our small network, trained on six OTHER games, predicted 600 IGT players better than NOVA did (z = 9.95; -1.0091 against -1.0462 per choice). That NOVA was the
one of paper 2. Since then we found what it misses: momentum (a pull to go on staying that grows while a person stays), routes (people repeat the way they went the last times they left a deck) and two-step routes.
Here the repaired NOVA meets the same network, on the same 600 people and the same choices (2 to 100).

  people      the 600 of H3 (Horstmann 162, replication 438), from data-raw/p4_igt.csv, the file that script 97 scored. This script is started by Alejandro
  network     exactly as in H3: script 97's frozen network of all six games, three starts, their loss averaged. It never saw an IGT choice and has no numbers of single people
  NOVA        as NOVA was scored in H3 (script 57): choice t is predicted from a fit to that person's choices 1 to t - 1 only, under a group prior that comes from the OTHER sample. The fit starts at the fit before and at the
              prior mean; the better one ON THE EARLIER CHOICES is taken. No choice informs its own prediction
  the prior   empirical Bayes as in script 99, but settled: until no mean and no spread moves by .001 (at most 400 rounds), from two starts (all numbers at their usual values with a wide spread; the next smaller model's fit with
              the new numbers switched off, or, for NOVA itself, a narrow spread). The start with the higher evidence (Laplace) in the sample that GIVES the prior is taken; the people who are judged have no say
  models      NOVA; NOVA + habit (paper 3); NOVA + momentum; + route; + two-step route = THE REPAIRED NOVA, the last step of the registered Test 5; + habit = everything

RULES, set before the run. z: differences summed for each person, then paired over people
  1  THE MATCH. NOVA IS BACK IN FRONT if the repaired NOVA beats the network with z > 1.96 over all 600 people and leads in each of the two samples. THE NETWORK STAYS IN FRONT if the same is true the other way round. Everything
     else is A TIE.
  2  DOES THE NETWORK KNOW SOMETHING THAT THE REPAIRED NOVA DOES NOT? Mixing alone can help, because a mix is less sure of itself. So the even mix of the two (half and half, no weight is fitted) must beat with z > 1.96 the best
     SOFTENED NOVA: the repaired NOVA mixed with its own group version (one set of numbers for everybody) and with chance, in the shares that are best for these very people. That gives the softened NOVA an advantage. It knows
     nothing that NOVA does not, so if the mix with the network still wins, the network holds something that NOVA lacks.
  3  CAN IT BE FOOLED? Three times, made-up players who follow the OLD NOVA, one for each person, with that person's numbers and cards of that sample, go through everything again. If the repaired NOVA beats the old one there with
     z > 1.645 in two of the three, a lead of the repaired NOVA in people is not trusted. The old NOVA must beat the network there each time (z > 1.645), because these players are its own; if it does not, the match says nothing.
  4  IS THE FITTING SOUND? The registered numbers of H3 must come back (to the fourth decimal); the old NOVA fitted here may differ from paper 2's by at most .01 per choice; and at most 1 fit in 100 may be left without its lowest
     point. Otherwise nothing counts.
  Described: every step of NOVA against the one before it and against the network; NOVA with one set of numbers for everybody (the prior mean: no single person is fitted, as for the network); where the lead comes from (after a
  loss or not; thirds of the session); and on the 104 people whom Minitaur never saw, how much of the way from the old NOVA to Minitaur the repaired NOVA goes.
Changed before the first run after an outside audit (Gemini): an own search for the lowest point (script 99's stops when 98% of the people are done); the network runs in a process of its own, as in H3; the guard asks at every start;
rule 1 is the same for both sides; rule 2 has a control that is made as strong as it can be; rule 3 has three draws in place of one.

WHAT IT CANNOT SAY. Momentum and the routes were found in these same 600 people (scripts 99, 104, 105), so NOVA's result here is a little too good, and the network's is not. Rule 3 cannot see that. A clean match needs new people: the 59 of Test 5, once
Test 5 is scored, with rules that are written down before their data are downloaded. NOVA also has a prior from other IGT players and is fitted to each person; the network has neither. Nothing registered is touched.

  ~/.venvs/p4/bin/python scripts/149_nova_rematch.py check     # the equations against plain numpy and against scripts 99 and 103; no look ahead. Made-up players only
  ~/.venvs/p4/bin/python scripts/149_nova_rematch.py           # everything. If it stops, start it again: finished fits are kept, those of another version of the script are not used
Writes output/nova_rematch/summary.txt. Needs scripts 97, 99 and 103 with the frozen networks. P4_CORES sets the cores; "quick" is a test of the script with few people, saved apart; REMATCH_ROOT: a folder with made-up data.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NPROC"): os.environ.setdefault(v, "1")          # NPROC: one thread for JAX's own pool; many jobs side by side stand in each other's way without it
import csv, hashlib, importlib.util, multiprocessing as mp, pickle, re, subprocess, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); DATA = os.environ.get("REMATCH_ROOT", ROOT); QUICK = "quick" in sys.argv; CORES = max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 2)), 16)); sys.path.insert(0, HERE)
def load(name, file):
    if name in sys.modules: return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
CLEAN = "network" in sys.argv          # a process of its own for script 97, which works with 32-bit numbers; script 99 would switch 64-bit numbers on
if not CLEAN: N = load("p4parts", "99_p4_nova_parts.py"); jax, jnp = N.jax, N.jnp
OUT = os.path.join(DATA, "output", "nova_rematch" + ("_quick" if QUICK else "")); FILE = os.path.join(DATA, "data-raw", "p4_igt.csv")
def content(*paths):
    h = hashlib.sha256()
    for p in paths:
        if os.path.exists(p):
            with open(p, "rb") as f: h.update(f.read())
    return h.hexdigest()[:10]
NETS = [os.path.join(DATA, "output", "p4", "frozen", "weights", f"together_network_0.0003_{i}.pkl") for i in range(3)]
WORK = os.path.join(OUT, "fits_" + content(*(os.path.join(HERE, x) for x in ("97_p4_score.py", "99_p4_nova_parts.py", os.path.basename(__file__))), FILE, *NETS))          # other scripts, data or networks: another folder
Z95, Z2, TRACE, ROUNDS, STILL, DRAWS = 1.645, 1.96, .3, (6 if QUICK else 400), .001, 3

# ------------------------------------------------------------------ the models
# number: lower limit, upper limit, value where a fit starts (for a new part: the value that switches it off). As in scripts 99 and 103
NUM = dict(Arew=(.01, 1, .4), Apun=(.01, 1, .25), Kprime=(0, 5, .45), betaF=(-10, 10, 1.5), betaP=(-10, 10, -.4), alpha=(.01, 2, .45), Q0=(-5, 5, 1.7), D=(0, 1, .96), betaH=(-10, 10, 0.), bm=(-10, 10, 0.), tau=(0, 1, .2), bT=(-10, 10, 0.), tT=(0, 1, .3), bW=(-10, 10, 0.))
BASE, PART = ("Arew", "Apun", "Kprime", "betaF", "betaP", "alpha", "Q0", "D"), dict(habit=("betaH",), momentum=("bm", "tau"), route=("bT", "tT"), two=("bW",))
MODELS = ["nova", "nova+habit", "nova+momentum", "nova+momentum+route", "nova+momentum+route+two", "nova+momentum+route+two+habit"]; OLD, NEW, ALL = MODELS[0], MODELS[4], MODELS[5]; before = lambda m: m.rsplit("+", 1)[0] if "+" in m else None
NAMES = {"nova": "NOVA", "nova+habit": "NOVA + habit", "nova+momentum": "NOVA + momentum", "nova+momentum+route": "  + route", NEW: "    + two-step route (REPAIRED)", ALL: "      + habit (everything)"}
def numbers(m): return [*BASE, *(n for p in m.split("+")[1:] for n in PART[p])]
def limits(m): q = np.array([NUM[n] for n in numbers(m)], float); return q[:, 0], q[:, 1], q[:, 2]
def natural(m, X): lo, hi, _ = limits(m); return lo + (hi - lo) / (1 + np.exp(-X))
def lp_of(m):
    """Log chance of every choice of one person. A number that the model does not have stands at 0, which switches its part off."""
    ix = {n: i for i, n in enumerate(numbers(m))}; lo, hi, _ = (jnp.array(v) for v in limits(m)); one = jnp.eye(4)
    def f(x, ch, net):
        p = lo + (hi - lo) * jax.nn.sigmoid(x); g = lambda n: p[ix[n]] if n in ix else 0.; Ar, Ap, K, D = g("Arew"), g("Apun"), 3 ** g("Kprime") - 1, g("D")
        def step(s, a):
            Ev, EF, PS, H, S, M, M2, last, prev = s; j, y = a; pair = prev[:, None] * last[None]
            V = Ev + EF * g("betaF") + PS * g("betaP") + H * g("betaH") + g("bm") * S * last + g("bT") * (last @ M) + g("bW") * jnp.einsum("ab,abk->k", pair, M2); l = jax.nn.log_softmax(V)[j]
            me = one[j]; xx = y / 100; sg = jnp.sign(xx); u = sg * jnp.where(xx == 0, 1., jnp.abs(xx)) ** g("alpha"); lost = xx < 0; A, B = jnp.where(lost, Ap, Ar), jnp.where(lost, Ar, Ap)
            has = last.sum() > 0; left = has & (last[j] < .5)          # has: there is a choice before this one; left: the person went to another deck
            return (jnp.where(me > 0, Ev + A * (u - Ev), D * Ev), jnp.where(me > 0, EF + A * (sg - EF), EF + B * (-sg / 3 - EF)), jnp.where(me > 0, 1., PS) / (1 + K), H + me / 100, jnp.where(has, S + g("tau") * (last[j] - S), S),
                    jnp.where(left, M + g("tT") * last[:, None] * (me - M), M), M2 + TRACE * pair[..., None] * (me - M2), me, last), l
        z = jnp.zeros(4); return jax.lax.scan(step, (g("Q0") + z, z, z, z, jnp.array(0.), jnp.zeros((4, 4)), jnp.zeros((4, 4, 4)), z, z), (ch, net))[1]
    return f
TOOLS = {}
def tools(m):
    if m not in TOOLS:
        f = lp_of(m); obj = lambda x, ch, net, w, mu, s2: -(f(x, ch, net) * w).sum() + ((x - mu) ** 2 / (2 * s2)).sum(); every = (0, 0, 0, 0, None, None)
        TOOLS[m] = jax.jit(jax.vmap(lambda *a: (obj(*a), jax.grad(obj)(*a), jax.hessian(obj)(*a)), every)), jax.jit(jax.vmap(obj, every)), jax.jit(jax.vmap(f))
    return TOOLS[m]
def play(m, P, cards, rng, T=100):
    """Made-up players of a model, one trial at a time, in plain numpy. P: people x numbers; cards: for each deck the pairs (win, loss) that can come. Returns choices, wins, losses and the log chance of every choice."""
    ch, win, loss, lp = np.zeros((len(P), T), int), np.zeros((len(P), T)), np.zeros((len(P), T)), np.zeros((len(P), T))
    for i, q in enumerate(P):
        p = {k: 0. for k in NUM} | dict(zip(numbers(m), q)); Ev, EF, PS, H, S, M, M2, a, b = np.full(4, p["Q0"]), np.zeros(4), np.zeros(4), np.zeros(4), 0., np.zeros((4, 4)), np.zeros((4, 4, 4)), None, None          # a: the deck before, b: the one before that
        for t in range(T):
            V = Ev + p["betaF"] * EF + p["betaP"] * PS + p["betaH"] * H
            if a is not None: V = V + p["bT"] * M[a]; V[a] += p["bm"] * S
            if b is not None: V = V + p["bW"] * M2[b, a]
            c = np.exp(V - V.max()); c /= c.sum(); j = min(int(np.searchsorted(c.cumsum(), rng.random(), side="right")), 3); w, l = cards[j][rng.integers(len(cards[j]))]; ch[i, t], win[i, t], loss[i, t], lp[i, t] = j, w, l, np.log(c[j]); one = np.eye(4)[j]
            if a is not None: S += p["tau"] * ((j == a) - S)
            if a is not None and j != a: M[a] += p["tT"] * (one - M[a])
            if b is not None: M2[b, a] += TRACE * (one - M2[b, a])
            x = (w - l) / 100; sg = np.sign(x); u = sg * (abs(x) if x else 1.) ** p["alpha"]; A, B = (p["Apun"], p["Arew"]) if x < 0 else (p["Arew"], p["Apun"]); e, f = Ev[j], EF[j]
            Ev = Ev * p["D"]; EF = EF + B * (-sg / 3 - EF); Ev[j], EF[j] = e + A * (u - e), f + A * (sg - f); PS[j] = 1.; PS = PS / 3 ** p["Kprime"]; H[j] += .01; b, a = a, j
    return ch, win, loss, lp

# ------------------------------------------------------------------ the prior, and one choice after the other
def lowest(m, X, data, mu, s2, steps=80, tol=1e-6):
    """Damped Newton for everybody at once, each person with an own damping and an own end: done when a step gained nothing more and the slope is flat (below .001). Returns the numbers, the penalized loss, its curvature, and who is done."""
    both, val, _ = tools(m); X = X.copy(); n = len(X); sizes = sorted({min(n, 32), min(n, 128), n})
    def ask(f, i, Y):          # only the people i, filled up to one of three sizes, so that nothing is compiled again and again
        k = next(v for v in sizes if v >= len(i)); j = np.r_[i, np.repeat(i[:1], k - len(i))]; Y = np.r_[Y, np.repeat(Y[:1], k - len(i), 0)]; out = f(Y, *(v[j] for v in data), mu, s2); return [np.array(o)[:len(i)] for o in out] if isinstance(out, tuple) else np.array(out)[:len(i)]
    lam, done = np.full(n, 1e-2), np.zeros(n, bool); fx, g, H = ask(both, np.arange(n), X)
    for _ in range(steps):
        i = np.flatnonzero(~done)
        if not len(i): break
        e, U = np.linalg.eigh(H[i]); e = np.maximum(np.abs(e), 1e-3) + lam[i, None]; d = -np.einsum("nij,nj->ni", U, np.einsum("nij,ni->nj", U, g[i]) / e); d *= np.minimum(1, 3 / np.maximum(np.abs(d).max(1), 1e-12))[:, None]; Y = X[i] + d; fy = np.nan_to_num(ask(val, i, Y), nan=np.inf); ok = fy <= fx[i] + 1e-12
        gain = fx[i] - fy; lam[i] = np.where(ok, np.maximum(lam[i] / 5, 1e-6), np.minimum(lam[i] * 10, 1e8)); j = i[ok]
        if len(j): X[j] = Y[ok]; fx[j], g[j], H[j] = ask(both, j, X[j]); done[j] = (gain[ok] < tol) & (np.abs(g[j]).max(1) < 1e-3)
    return X, fx, H, done
def settle(m, ch, net, X, mu, s2):
    """The group prior by EM, until nothing moves. Returns the people's numbers, mean, variance, rounds, the evidence (Laplace) and how many people have no lowest point."""
    data = (ch, net, np.ones(ch.shape))
    for r in range(ROUNDS):
        X, _, H, _ = lowest(m, X, data, mu, s2); e, U = np.linalg.eigh(H); V = np.einsum("nij,nj,nij->ni", U, 1 / np.maximum(e, 1 / (4 * s2.max())), U); m2 = X.mean(0); v2 = np.maximum((X ** 2 + V).mean(0) - m2 ** 2, 1e-4); change = max(np.abs(m2 - mu).max(), np.abs(np.sqrt(v2) - np.sqrt(s2)).max()); mu, s2 = m2, v2
        if change < STILL: break
    X, fx, H, done = lowest(m, X, data, mu, s2); e = np.linalg.eigvalsh(H); bad = ~done | (e[:, 0] <= 0); return X, mu, s2, r + 1, float((-fx - .5 * np.log(s2).sum() - .5 * np.log(np.maximum(e, 1e-6)).sum(1)).sum()), int(bad.sum())
def prior(m, ch, net, small):
    """From two starts; the higher evidence counts, but a start that leaves more than 1% of the people without a lowest point loses to one that does not."""
    lo, hi, at_ = limits(m); x0 = N.to_x(at_, lo, hi); n, k = len(ch), len(at_); wide = (np.tile(x0, (n, 1)), x0.copy(), np.ones(k)); starts = [("usual values", *wide)]
    if small: q = small["mu"].size; X, mu, s2 = (v.copy() for v in wide); X[:, :q], mu[:q], s2[:q] = small["X"], small["mu"], small["s2"]; starts.append(("smaller model", X, mu, s2))
    else: starts.append(("narrow spread", wide[0].copy(), wide[1].copy(), np.full(k, .25)))
    got = [(name, *settle(m, ch, net, X, mu, s2)) for name, X, mu, s2 in starts]; b = max(got, key=lambda g: (g[6] <= .01 * n, g[5] if np.isfinite(g[5]) else -np.inf)); assert np.isfinite(b[5]) and np.isfinite(b[2]).all(), f"no start gave a prior for {m}"; return dict(start=b[0], X=b[1], mu=b[2], s2=b[3], rounds=b[4], evidence=b[5], bad=b[6], others=[(g[0], g[4], g[5]) for g in got])
def roll(m, ch, net, mu, s2):
    """Choice t from a fit to choices 1 to t - 1. Returns the log chances (choice 1 at chance), the numbers fitted to choices 1 to 99, the log chances with the prior mean for everybody, and the share of fits without a lowest point."""
    every = tools(m)[2]; n, T = ch.shape; M = np.tile(mu, (n, 1)); X = M.copy(); lp = np.full((n, T), -np.log(4)); r = np.arange(n); bad = 0
    for t in range(1, T):
        w = np.tile((np.arange(T) < t) * 1., (n, 1)); ways = [lowest(m, S, (ch, net, w), mu, s2) for S in (X, M)]; k = np.nan_to_num(np.array([q[1] for q in ways]), nan=np.inf).argmin(0); X = np.array([q[0] for q in ways])[k, r]; bad += (~np.array([q[3] for q in ways])[k, r]).sum(); lp[:, t] = np.array(every(X, ch, net))[:, t]
    return lp, X, np.array(every(M, ch, net)), bad / (n * (T - 1))

# ------------------------------------------------------------------ the work, in pieces that are kept
def get(f):
    with open(f, "rb") as h: return pickle.load(h)
def save(f, x):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f + ".tmp", "wb") as h: pickle.dump(x, h)
    os.replace(f + ".tmp", f)
at = lambda *a: os.path.join(WORK, "_".join(a).replace("+", "-") + ".pkl"); SAMPLES = ("horstmann", "replication"); other = lambda s: SAMPLES[1 - SAMPLES.index(s)]
def set_of(kind, s): d = get(at("people", kind)); w = d["sample"] == s; return d["ch"][w], (d["win"] - d["loss"])[w]
def prior_job(a):
    """All priors that one sample gives, from the smallest model to the biggest."""
    kind, s, models = a; t0 = time.time(); ch, net = set_of(kind, s); have = {}
    for m in models:
        f = at("prior", kind, s, m); have[m] = get(f) if os.path.exists(f) else prior(m, ch, net, have.get(before(m)))
        if not os.path.exists(f): save(f, have[m]); print(f"  prior from {kind} {s}, {m}: {have[m]['rounds']} rounds, {(time.time() - t0) / 60:.0f} minutes", flush=True)
def roll_job(a):
    kind, s, m = a; f = at("roll", kind, s, m)
    if not os.path.exists(f): t0 = time.time(); q = get(at("prior", kind, other(s), m)); lp, X, same, bad = roll(m, *set_of(kind, s), q["mu"], q["s2"]); assert np.isfinite(lp).all() and np.isfinite(same).all(), f"{m}: a chance is not a number"; save(f, dict(lp=lp, X=X, same=same, bad=bad)); print(f"  {kind} {s}, {m}: choice after choice, {(time.time() - t0) / 60:.0f} minutes", flush=True)
def clean(kind):
    """Runs in a process that has never loaded script 99. real: script 97's guard compares every script and frozen file with the registered list, then its own reader gives the 600 people of H3. Then, for every kind: its frozen network
    of all six games, called as its step igt calls it."""
    P4 = load("p4score", "97_p4_score.py")
    if DATA == ROOT: P4.guard.check()
    if kind == "real":
        sample, ch, win, loss, nova, _ = P4.igt_people(FILE); ids = ids_of(FILE); assert set(sample) == set(SAMPLES) and [i[0] for i in ids] == list(sample); k = np.concatenate([np.flatnonzero(sample == s)[:24] for s in SAMPLES]) if QUICK else np.arange(len(ch)); save(at("people", kind), dict(sample=sample[k], ch=ch[k], win=win[k], loss=loss[k], paper=nova[k], ids=[ids[i] for i in k]))
    f = at("network", kind); d = get(at("people", kind)); ch, win, loss = d["ch"], d["win"], d["loss"]
    if os.path.exists(f): return
    n, T = ch.shape; s = np.sqrt((win ** 2 + loss ** 2).mean()); g = lambda v: np.asarray(v, np.float32); one = np.ones((n, T)); reset = 0 * one; reset[:, 0] = 1; q = dict(choice=ch.astype(np.int32), gain=g(win / s), loss=g(loss / s), left=g(0 * one), reset=g(reset), score=g(one), seen=g(one), n_options=4, batch=64, person=np.arange(n))
    old = os.path.join(DATA, "output", "p4", "frozen"); assert all(os.path.exists(x) for x in NETS) and NETS == [P4.weights(old, "together", "network", P4.PRICE, i) for i in P4.E.STARTS], "the three frozen networks are not where they were"; nets = P4.networks(old, "together"); lp = -P4.net_loss(nets, q); assert np.isfinite(lp).all(); save(f, lp)
def network(kind):
    if subprocess.run([sys.executable, os.path.abspath(__file__), "network", kind] + ["quick"] * QUICK).returncode: sys.exit("The network's own process stopped. Nothing is scored.")
def ids_of(path):
    with open(path, newline="") as f: return sorted({(r["sample"], int(r["subj"])) for r in csv.DictReader(f)})          # the order of igt_people
FAKES = [f"made-up {i + 1}" for i in range(DRAWS)]
def made_up(kind):
    """One player of the old NOVA for each person: that person's numbers (from choices 1 to 99) and cards that the sample saw on each deck."""
    if os.path.exists(at("people", kind)): return
    d = get(at("people", "real")); out = {k: np.zeros_like(d[k]) for k in ("ch", "win", "loss")}
    for i, s in enumerate(SAMPLES):
        w = d["sample"] == s; seen = [d["ch"][w] == k for k in range(4)]; cards = [np.c_[d["win"][w][k], d["loss"][w][k]] for k in seen]
        out["ch"][w], out["win"][w], out["loss"][w], _ = play(OLD, natural(OLD, get(at("roll", "real", s, OLD))["X"]), cards, np.random.default_rng([149, FAKES.index(kind), i]))
    save(at("people", kind), dict(sample=d["sample"], **out))

# ------------------------------------------------------------------ results
def z_of(d): return d.sum() / (d.std(ddof=1) * np.sqrt(len(d)))
def verdict(z, leads): return "NOVA IS BACK IN FRONT" if z > Z2 and all(v > 0 for v in leads) else "THE NETWORK STAYS IN FRONT" if z < -Z2 and all(v < 0 for v in leads) else "A TIE"
def softened(a, b):
    """The repaired NOVA mixed with its group version and with chance, in the shares that predict these people best."""
    best = max(((g, c) for g in np.arange(0, .71, .1) for c in (0, .01, .02, .05, .1, .15, .2, .3)), key=lambda q: np.log((1 - sum(q)) * np.exp(a) + q[0] * np.exp(b) + q[1] / 4).sum() if sum(q) < 1 else -np.inf); return np.log((1 - sum(best)) * np.exp(a) + best[0] * np.exp(b) + best[1] / 4), best
def lp_all(kind, m, what="lp"):
    d = get(at("people", kind)); out = np.zeros((len(d["ch"]), 99))
    for s in SAMPLES: out[d["sample"] == s] = get(at("roll", kind, s, m))[what][:, 1:]
    return out
def results(say):
    d = get(at("people", "real")); who = d["sample"]; net = get(at("network", "real"))[:, 1:]; L = {m: lp_all("real", m) for m in MODELS}; same = {m: lp_all("real", m, "same") for m in (OLD, NEW, ALL)}; per = lambda a: a.sum(1); lines = {s: who == s for s in SAMPLES}; ok = True; n = len(who)
    say(f"{n} people ({lines['horstmann'].sum()} Horstmann, {lines['replication'].sum()} replication), choices 2 to 100, each predicted from the ones before it\n\nIS EVERYTHING AS IT WAS?")
    f = os.path.join(DATA, "output", "p4", "score", "2_igt.txt"); m_ = re.search(r"network of all tasks (-[\d.]+),.*? NOVA (-[\d.]+)", open(f).read()) if os.path.exists(f) else None
    if m_ and not QUICK: a = [float(v) for v in m_.groups()]; good = abs(a[0] - net.mean()) < 6e-5 and abs(a[1] - d["paper"].mean()) < 6e-5; ok &= good; say(f"  {'PASS' if good else 'FAIL'}  the registered result comes back: network {net.mean():.4f} (then {a[0]:.4f}), NOVA of paper 2 {d['paper'].mean():.4f} (then {a[1]:.4f})")
    else: say("  not compared with the registered result (a test, or its file is missing)"); ok &= QUICK or DATA != ROOT
    gap = (L[OLD] - d["paper"]).mean(); good = abs(gap) < .01; ok &= good or QUICK; say(f"  {'PASS' if good else 'FAIL'}  the old NOVA, fitted here: {L[OLD].mean():.4f}, {gap:+.4f} from paper 2's (allowed: .01; the prior here is settled, that one stopped earlier)")
    kinds = [("real", m) for m in MODELS] + [(k, m) for k in FAKES for m in (OLD, NEW)]; worst = max((get(at("roll", k, s, m))["bad"], f"{k} {s}, {m}") for k, m in kinds for s in SAMPLES); lost_ = max((get(at("prior", k, s, m))["bad"] / (get(at("people", k))["sample"] == s).sum(), f"{k} {s}, {m}") for k, m in kinds for s in SAMPLES); good = worst[0] <= .01 and lost_[0] <= .01; ok &= good or QUICK
    say(f"  {'PASS' if good else 'FAIL'}  fits without a lowest point, the worst case: {worst[0]:.2%} choice after choice ({worst[1]}), {lost_[0]:.2%} for a prior ({lost_[1]}); allowed: 1%")
    say(f"\n  {'':34s}{'per choice':>11s}{'chance of':>11s}{'against the network':>24s}{'':>9s}{'against the step before':>26s}\n  {'':34s}{'':>11s}{'the choice':>11s}{'gain':>12s}{'z':>7s}{'better for':>12s}{'gain':>14s}{'z':>7s}{'better for':>12s}")
    def row(name, a, b=None): x = per(a - net); y = None if b is None else per(a - b); say(f"  {name:34s}{a.mean():11.4f}{np.exp(a.mean()):11.4f}{x.sum():+12.1f}{z_of(x):7.2f}{np.mean(x > 0):12.0%}" + ("" if y is None else f"{y.sum():+14.1f}{z_of(y):7.2f}{np.mean(y > 0):12.0%}"))
    say(f"  {'the network of six other games':34s}{net.mean():11.4f}{np.exp(net.mean()):11.4f}")
    for m in MODELS: row(NAMES[m], L[m], L[before(m)] if before(m) else None)
    say("  One set of numbers for everybody (the mean of the other sample); no single person is fitted"); [row({OLD: "NOVA", NEW: "REPAIRED", ALL: "everything"}[m], same[m]) for m in same]
    x = per(L[NEW] - net); z = z_of(x); leads = [x[lines[s]].sum() for s in SAMPLES]; say("\nTHE MATCH, repaired NOVA against the network\n  " + "\n  ".join(f"{name:12s} {v.sum():+9.1f}, z = {z_of(v):6.2f}, better for {np.mean(v > 0):.0%}" for name, v in [("all", x)] + [(s, x[lines[s]]) for s in SAMPLES]))
    lost = (d["win"] - d["loss"])[:, :-1] < 0; third = np.broadcast_to(np.arange(99) // 33, lost.shape); say("  Where, per choice: " + ", ".join(f"{name} {(L[NEW] - net)[w].mean():+.4f}" for name, w in (("after a loss", lost), ("after the other outcomes", ~lost), ("choices 2 to 34", third == 0), ("35 to 67", third == 1), ("68 to 100", third == 2))))
    half = lambda a, b: np.logaddexp(a, b) - np.log(2); mix = half(L[NEW], net); soft, shares = softened(L[NEW], same[NEW]); y1, y2 = per(mix - L[NEW]), per(mix - soft); q1, q2, q3 = z_of(y1), z_of(y2), z_of(per(mix - net)); knows = q2 > Z2
    say(f"  The even mix of the two: {mix.mean():.4f} per choice; against the repaired NOVA {y1.sum():+.1f}, z = {q1:.2f}; against the network z = {q3:.2f}; against the softened NOVA ({soft.mean():.4f}; {shares[0]:.0%} group version, {shares[1]:.0%} chance) {y2.sum():+.1f}, z = {q2:.2f}")
    f = os.path.join(DATA, "centaur", "minitaur8b_scores.csv")
    if os.path.exists(f): minitaur(f, d, net, L, say)
    F = [(lp_all(k, OLD), lp_all(k, NEW), get(at("network", k))[:, 1:]) for k in FAKES]; z1, z2 = [z_of(per(b - a)) for a, b, _ in F], [z_of(per(a - c)) for a, _, c in F]; fooled, blind = sum(v > Z95 for v in z1) >= 2, min(z2) <= Z95; show = lambda v: ", ".join(f"{x:.2f}" for x in v)
    say(f"\nMADE-UP PLAYERS of the old NOVA, one for each person, {DRAWS} times\n  repaired NOVA against the old one: " + ", ".join(f"{per(b - a).sum():+.1f}" for a, b, _ in F) + f"; z = {show(z1)} (a win here would be false)\n  the old NOVA against the network: z = {show(z2)} (it must win: these are its own players)")
    say("\nWhat the priors came to (mean of the group, back in the numbers' own units), and how they were found")
    for s in SAMPLES: q = get(at("prior", "real", s, ALL)); say(f"  {s:12s}" + ", ".join(f"{k} {v:.2f}" for k, v in zip(numbers(ALL), natural(ALL, q["mu"]))))
    for s in SAMPLES: say(f"  {s:12s}" + "; ".join(f"{m}: " + " / ".join(f"{r} rounds, {e:.1f}" for _, r, e in get(at("prior", "real", s, m))["others"]) for m in MODELS))
    say("\nTHE VERDICTS (exploration)")
    if not ok: say("  A CHECK FAILED, SO NOTHING HERE COUNTS. Tell Claude"); return
    if blind: say("  THE MATCH SAYS NOTHING: the old NOVA does not beat the network on its own players"); return
    v = verdict(z, leads); say(f"  1 {v}: z = {z:.2f}, {x.sum() / (99 * n):+.4f} per choice; leads by {leads[0]:+.1f} (Horstmann) and {leads[1]:+.1f} (replication)" + (". NOT TRUSTED: see 3" if fooled and v.startswith("NOVA") else ""))
    say(f"  2 {'THE NETWORK KNOWS SOMETHING that the repaired NOVA does not' if knows else 'no sign that the network knows something that the repaired NOVA does not'} (the mix against the softened NOVA: z = {q2:.2f})")
    say(f"  3 {'IT IS FOOLED: the new parts win where they are not' if fooled else 'not fooled'} (z = {show(z1)})"); say("  Momentum and the routes were found in these same people. The clean match needs new ones.")
def minitaur(f, d, net, L, say):
    R = {}
    with open(f, newline="") as h:
        for r in csv.DictReader(h): R.setdefault((r["sample"], int(r["subj"])), {})[int(r["trial"])] = (int(r["deck"]) - 1, float(r["lp_4"]) if r["lp_4"] not in ("", "NA") else np.nan)
    ix = [i for i, k in enumerate(d["ids"]) if tuple(k) in R]
    ix = [i for i in ix if np.array_equal([R[tuple(d["ids"][i])].get(t, (-1, 0))[0] for t in range(1, 101)], d["ch"][i]) and all(np.isfinite(R[tuple(d["ids"][i])][t][1]) for t in range(2, 101))]          # the same choices in both files, and no gap
    if len(ix) < 5: say(f"\nHOW FAR TO MINITAUR? Left out: only {len(ix)} people have the same choices in both files"); return
    Q = [R[tuple(d["ids"][i])] for i in ix]; M = np.array([[q[t][1] for t in range(2, 101)] for q in Q]); per = lambda a: a.sum(1); way = per(M - L[OLD][ix]); draws = np.random.default_rng(149).integers(0, len(ix), (10000, len(ix)))
    say(f"\nHOW FAR TO MINITAUR? {len(ix)} people whom it never saw: Minitaur {M.mean():.4f} per choice")
    for name, a in [(NAMES[m].strip(), L[m]) for m in MODELS[1:]] + [("the network", net)]: x = per(a[ix] - L[OLD][ix]); s = x[draws].sum(1) / way[draws].sum(1); say(f"  {name:34s}{a[ix].mean():9.4f}   goes {x.sum() / way.sum():5.0%} of the way from the old NOVA to Minitaur ({np.quantile(s, .025):.0%} to {np.quantile(s, .975):.0%})")

# ------------------------------------------------------------------ the checks
def check():
    ok = True; rng = np.random.default_rng(149); cards = [np.array(c, float) for c in ([(100, 0), (100, 250), (100, 100)], [(100, 0), (100, 0), (100, 1250)], [(50, 0), (50, 50)], [(50, 0), (50, 250)])]
    def say(good, s): nonlocal ok; ok &= bool(good); print(f"{'PASS' if good else 'FAIL'}  {s}", flush=True)
    H7 = load("p4h7", "103_p4_h7.py"); inner = lambda m: "+".join(m.split("+")[1:]) or "nova"
    for m in MODELS:
        lo, hi, at_ = limits(m); x = N.to_x(at_, lo, hi) + rng.normal(0, .8, (4, len(at_))); x[:, len(BASE):] += rng.normal(0, .8, (4, len(at_) - len(BASE))); ch, win, loss, lp = play(m, natural(m, x), cards, rng); net = win - loss; mine = np.array(jax.vmap(lp_of(m))(x, ch, net)); say(np.abs(mine - lp).max() < 1e-9, f"{m}: {len(at_)} numbers; against plain numpy {np.abs(mine - lp).max():.0e}")
        G = H7.W if set(m.split("+")[1:]) <= {"momentum", "route", "two"} else N if m == "nova+habit" else None
        if G is not None: s = (H7.engine(inner(m)) if G is H7.W else N).spec(inner(m)); assert s[1] == numbers(m); d = np.abs(np.array(jax.vmap((H7.lp_of if G is H7.W else N.lp_of)(*s[:4]))(x, ch, net)) - mine).max(); say(d < 1e-9, f"    against script {'103' if G is H7.W else '99'}: {d:.0e}")
        else: d = np.abs(np.array(jax.vmap(lp_of(NEW))(x[:, :-1], ch, net)) - np.array(jax.vmap(lp_of(m))(np.c_[x[:, :-1], np.zeros(4)], ch, net))).max(); say(d < 1e-9, f"    habit switched off is the repaired NOVA: {d:.0e}")
    lo, hi, at_ = limits(NEW); mu = N.to_x(at_, lo, hi); s2 = np.full(len(mu), .5); X = mu + rng.normal(0, .7, (6, len(mu))); ch, win, loss, _ = play(NEW, natural(NEW, X), cards, rng); net = win - loss; a, Xa, sa, _ = roll(NEW, ch, net, mu, s2); c2, n2 = ch.copy(), net.copy(); c2[:, 61:] = rng.integers(0, 4, c2[:, 61:].shape); n2[:, 60:] = rng.choice([100., -150., -1150.], n2[:, 60:].shape); b = roll(NEW, c2, n2, mu, s2)[0]
    say(np.abs(a[:, :61] - b[:, :61]).max() < 1e-9 and np.abs(a[:, 61:] - b[:, 61:]).max() > 1e-3, f"no look ahead: other outcomes from choice 61 on and other choices from 62 on leave the predictions of choices 1 to 61 as they are ({np.abs(a[:, :61] - b[:, :61]).max():.0e})")
    c, _, s, _ = roll(NEW, ch, net, mu, np.full(len(mu), 1e-8)); say(np.abs(c[:, 1:] - s[:, 1:]).max() < 1e-3, f"with a prior that leaves no room, everybody has the prior mean ({np.abs(c[:, 1:] - s[:, 1:]).max():.0e})")
    both, val, _ = tools(NEW); w = np.tile((np.arange(100) < 99) * 1., (6, 1)); g = np.abs(np.array(both(Xa, ch, net, w, mu, s2)[1])).max(); say(g < 1e-2, f"the last fit is a best fit to choices 1 to 99 (largest slope {g:.0e})")
    n = 200; X = mu + rng.normal(0, 1.2, (n, len(mu))); ch, win, loss, _ = play(NEW, natural(NEW, X), cards, rng); net = win - loss; w = np.tile((np.arange(100) < 40) * 1., (n, 1)); Y, fx, H, done = lowest(NEW, np.tile(mu, (n, 1)), (ch, net, w), mu, s2); g = np.abs(np.array(tools(NEW)[0](Y, ch, net, w, mu, s2)[1])).max(1); low = np.linalg.eigvalsh(H)[:, 0]
    say(done.all() and g.max() < 1e-2 and low.min() > 0, f"{n} players at once, 40 choices each: {done.sum()} fits end at a lowest point (largest slope {g.max():.0e}, smallest curvature {low.min():.2f})")
    a, b = np.log(rng.uniform(.01, .99, (50, 99))), np.log(np.full((50, 99), .25)); y, q = softened(a, b); u, v = softened(np.log(np.full((50, 99), .9)), b); say(y.sum() >= a.sum() and sum(v) == 0, f"the softened NOVA is never worse than NOVA, and is NOVA itself where softness does not help (shares {q[0]:.0%} and {q[1]:.0%}; {v[0]:.0%} and {v[1]:.0%})")
    say([verdict(3, (1, 1)), verdict(3, (-1, 5)), verdict(1, (1, 1)), verdict(-3, (-1, -1)), verdict(-3, (1, -5))] == ["NOVA IS BACK IN FRONT", "A TIE", "A TIE", "THE NETWORK STAYS IN FRONT", "A TIE"], "the verdicts follow rule 1"); print("ALL CHECKS PASSED" if ok else "SOMETHING FAILED"); return ok
def main():
    if "check" in sys.argv: sys.exit(not check())
    if CLEAN: return clean(sys.argv[sys.argv.index("network") + 1])
    t0 = time.time(); os.makedirs(WORK, exist_ok=True); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); run = lambda P, f, jobs: list(P.imap_unordered(f, jobs, chunksize=1)); network("real")
    with mp.get_context("spawn").Pool(CORES) as P:
        run(P, prior_job, [("real", s, [OLD]) for s in reversed(SAMPLES)]); run(P, prior_job, [("real", s, ms) for s in reversed(SAMPLES) for ms in ([OLD] + MODELS[2:], MODELS[:2])]); run(P, roll_job, [("real", s, m) for s in reversed(SAMPLES) for m in reversed(MODELS)]); [made_up(k) for k in FAKES]
        run(P, prior_job, [(k, s, [OLD] + MODELS[2:5]) for s in reversed(SAMPLES) for k in FAKES]); run(P, roll_job, [(k, s, m) for s in reversed(SAMPLES) for m in (NEW, OLD) for k in FAKES])
    [network(k) for k in FAKES]
    say(f"NOVA's rematch in the Iowa Gambling Task, {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/149_nova_rematch.py" + (". QUICK: a test of the script, not a result" if QUICK else "")); results(say); say(f"\n{(time.time() - t0) / 60:.0f} minutes.")
    with open(os.path.join(OUT, "summary.txt"), "w") as f: f.write("\n".join(S) + "\n")
    print("->", os.path.relpath(os.path.join(OUT, "summary.txt"), ROOT))
if __name__ == "__main__": main()
