#!/usr/bin/env python3
"""Paper 4: which new part does NOVA need? Written December 27, 2026. Exploration on the two disclosed IGT samples (paper 3): built on the replication sample (438 people), checked on
Horstmann (162). The blind IGT data stay closed; Ahn et al. (2014) is not touched. What wins here becomes a candidate for H7, which is tested on the blind data.

NOVA + habit (paper 3):  V_j = EV_j + betaF EF_j + betaP PS_j + betaH H_j.  Every part below adds one mechanism, with a switch: at its off value the model is NOVA + habit exactly.
  what a loss does to a deck
    scar        a deck that you left after a loss stays marked until you try it again: V_j + bS on every deck, other than the last one chosen, whose last card was a net loss
    mark        the same mark, also on the deck just chosen (the lose-shift flag of a 2026 preprint, arXiv 2612.08619)
    slowfade    decks with a value below zero are forgotten at another speed than the others
    lossweight  a loss counts lambda times its size
  what practice does
    slowing     learning slows with every look at a deck: the learning rate is multiplied by (looks + 1)^-c
    usedto      you get used to losses: each loss counts (losses so far + 1)^-c of the first one
    settling    all differences between decks count for more as the session goes on: V x ((t + 5)/55)^c   (the expectancy-valence model's choice rule)
    letgo       only the outcomes' pull changes over the session: (EV + betaF EF) x ((t + 5)/55)^-c. c > 0: outcomes let go (control moves to habit). c < 0: they gain weight
  how choices repeat
    run         the pull to stay grows with the run: V + bR log(run length) on the deck just chosen; it is gone at the first switch
    chase       a pull to stay right after a loss (paper 3's loss chaser)
    back2       the card before last also speaks: V + b2 x its sign on the deck chosen two trials ago
  where people start and what they do not see
    fresh       a deck that was never tried keeps its starting value (in NOVA it fades). No new number
    start       the four decks do not start equal (three numbers); learned away like any value
    side        a liking for a place on the table (three numbers); never learned away
    others      decks not chosen also learn from the card, in the other direction: EV - f A u/3
  how the choice is made
    surprise    the learning rate grows (or shrinks) with the size of the surprise
    lapses      a share of the choices is random
    gears       two gears, one at a time: gear 1 is NOVA + habit; in gear 2 everything that NOVA + habit says counts less (wv) and the last deck pulls (bg). The chance to change gear is
                p12 (into gear 2) and p21 (back). Four numbers (the preprint's policy switching). The model never sees the gear: before each choice it holds a belief, from the earlier choices
  rivals and variants of the gears (added after the gears had won, to see what exactly wins)
    gearstay    gears whose second gear only adds the pull (wv = 1).  gearweak: whose second gear only weakens the values (bg = 0).  gearblind: whose second gear is a coin with four sides
    gearhabit   gears whose second gear pulls to the decks chosen most, not to the last one
    blend       the same two ways to choose, mixed anew at every choice: no gear lasts
    momentum    no gears: a pull to stay that follows how often the person stayed lately, on any deck (a fading average), and so changes gradually.
                S <- S + tau (stayed - S);  V + bm S on the deck just chosen: the one rule of paper 4, fed whether you stayed
    gate        (with momentum) a loss lets the momentum go for one choice: the pull counts (1 - gl) after a net loss (rats: Hermoso-Mendizabal et al., 2020, Nature Communications)
    mood        the same, but the trace follows how often the last cards were wins, on any deck
    deckmom     the same as momentum, but a new trace starts at every switch (each run on its own)
    left        the deck that was left last: a push or pull on going back to it, one if its last card was a net loss (bkl), one if not (bkw)
    average     a second memory of each deck that forgets nothing: V + bA x the mean of all its bent outcomes so far (a rival of side: liked for its place, or for its long record?)
    nops        NOVA without its perseverance (is it still needed?). No new number

Fitting as in paper 3 (script 54): a group prior by empirical Bayes (EM, Laplace), ten folds; fold f holds out trials f, f + 10, ...; held-out cards still update the model. Every part starts from the
NOVA + habit fit of the same fold with the part switched off (starting prior sd 1). Difference: Newton steps on exact derivatives in place of R's BFGS.
A part helps if it beats NOVA + habit on held-out choices in the build sample with z > 1.645 after Holm's correction over all parts, and goes the same way in Horstmann. Added after the first results:
it must also win forward (the numbers from choices 1 to 70, judged on 71 to 100), because folds spread over the session reward a part that only describes how a person's whole session went.

Data: output/rnn/nova_misses_{replication438,horstmann}.csv, written by script 65 for paper 3: the deck and the net outcome of the trial before, for trials 2 to 100. That gives choices 1 to 99 and their net
outcomes; choice 100 is known only when the person stayed, and is left out otherwise. data-raw is not read.

  ~/.venvs/p4/bin/python scripts/99_p4_nova_parts.py check                    # off = NOVA + habit exactly, for every part; NOVA here = NOVA in plain numpy
  ~/.venvs/p4/bin/python scripts/99_p4_nova_parts.py fit replication438 all   # or one or more names joined by +, e.g. scar+run
  ~/.venvs/p4/bin/python scripts/99_p4_nova_parts.py table replication438      # every part, held out and forward
  ~/.venvs/p4/bin/python scripts/99_p4_nova_parts.py ladder replication438    # the way to the model with the three new parts; also fitted on choices 1 to 70 and judged on 71 to 100
  ~/.venvs/p4/bin/python scripts/99_p4_nova_parts.py look replication438      # which patterns the models get right
  ~/.venvs/p4/bin/python scripts/99_p4_nova_parts.py recover replication438   # made-up players: does a part win where it is not in the players? Can momentum and gears be told apart?
Development: the parts were written one after the other on December 27, 2026, and judged on these two samples each time, so this is exploration. "all" fits every one of them.
Writes output/p4/nova/. P4_NOVA_OUT sets another folder.
"""
import os, sys
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, functools, multiprocessing as mp, pickle, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.environ.get("P4_NOVA_OUT", os.path.join(ROOT, "output", "p4", "nova")); FOLDS = 10
# name: (parameters, lower, upper, off value or start, starting prior mean on the unbounded scale if it is not the off value)
BASE = dict(names=["Arew", "Apun", "Kprime", "betaF", "betaP", "alpha", "Q0", "D"], lo=[.01, .01, 0, -10, -10, .01, -5, 0], hi=[1, 1, 5, 10, 10, 2, 5, 1], at=[.4, .25, .45, 1.5, -.4, .45, 1.7, .96])
PARTS = {"habit": (["betaH"], [-10], [10], [0]), "scar": (["bS"], [-10], [10], [0]), "mark": (["bM"], [-10], [10], [0]), "slowfade": (["dneg"], [-6], [6], [0]), "lossweight": (["lam"], [0], [4], [1]),
         "slowing": (["cS"], [-1.5], [1.5], [0]), "usedto": (["cU"], [-1.5], [1.5], [0]), "settling": (["cT"], [-2], [2], [0]), "letgo": (["cG"], [-2], [2], [0]),
         "run": (["bR"], [-5], [5], [0]), "chase": (["bL"], [-10], [10], [0]), "back2": (["b2"], [-5], [5], [0]), "fresh": ([], [], [], []), "start": (["sA", "sB", "sC"], [-5] * 3, [5] * 3, [0] * 3), "side": (["pA", "pB", "pC"], [-5] * 3, [5] * 3, [0] * 3),
         "others": (["f"], [-3], [3], [0]), "surprise": (["cP"], [-3], [3], [0]), "lapses": (["eps"], [0], [.5], [.01]), "gears": (["wv", "bg", "p12", "p21"], [0, -10, 0, 0], [1, 10, .5, .5], [.5, 1, .02, .02]),
         "gearstay": (["bg", "p12", "p21"], [-10, 0, 0], [10, .5, .5], [1, .02, .02]), "gearweak": (["wv", "p12", "p21"], [0, 0, 0], [1, .5, .5], [.5, .02, .02]), "gearblind": (["p12", "p21"], [0, 0], [.5, .5], [.02, .02]),
         "gearhabit": (["wv", "bh2", "p12", "p21"], [0, -20, 0, 0], [1, 20, .5, .5], [.5, 1, .02, .02]), "blend": (["wv", "bg", "mix"], [0, -10, 0], [1, 10, 1], [.5, 1, .1]), "momentum": (["bm", "tau"], [-10, 0], [10, 1], [0, .2]), "mood": (["bw", "tw"], [-10, 0], [10, 1], [0, .2]), "deckmom": (["bd", "td"], [-10, 0], [10, 1], [0, .2]), "left": (["bkw", "bkl"], [-10, -10], [10, 10], [0, 0]), "average": (["bA"], [-10], [10], [0]), "nops": ([], [], [], []), "gate": (["gl"], [-1], [1], [0])}
GEARS = {"gears", "gearstay", "gearweak", "gearblind", "gearhabit", "blend"}
VARIANTS = ["gearstay", "gearweak", "gearblind", "gearhabit", "blend", "momentum", "mood", "deckmom", "left", "average", "nops", "gate"]; NEW = [p for p in PARTS if p != "habit" and p not in VARIANTS]
def spec(model):
    """model: 'nova' or parts joined by +, e.g. habit+scar"""
    parts = [] if model == "nova" else model.split("+"); n, lo, hi, at = (list(BASE[k]) for k in ("names", "lo", "hi", "at"))
    for p in parts: a = PARTS[p]; n += a[0]; lo += a[1]; hi += a[2]; at += a[3]
    return parts, n, np.array(lo, float), np.array(hi, float), np.array(at, float)
def to_x(p, lo, hi): q = np.clip((p - lo) / (hi - lo), 1e-4, 1 - 1e-4); return np.log(q / (1 - q))

# ------------------------------------------------------------------ the model: log-probability of every choice of one person
def lp_of(parts, names, lo, hi):
    has = set(parts); ix = {n: i for i, n in enumerate(names)}; lo, hi = jnp.array(lo), jnp.array(hi); one = jnp.eye(4)
    def logp(V): return jax.nn.log_softmax(V)
    def f(x, ch, net):
        p = lo + (hi - lo) * jax.nn.sigmoid(x); g = lambda n, d=0.: p[ix[n]] if n in ix else d; Arew, Apun, K = g("Arew"), g("Apun"), 3 ** g("Kprime") - 1; T = ch.shape[0]
        S = jnp.array([g("sA"), g("sB"), g("sC"), 0.]); P = jnp.array([g("pA"), g("pB"), g("pC"), 0.]); D = g("D")
        def step(s, a):
            Ev, EF, PS, H, bad, n, last, prev2, runlen, m, belief, was, stays, wins, own, gone, total = s; j, y, t = a; out = Ev + EF * g("betaF"); rest = (0. if "nops" in has else PS * g("betaP")) + H * g("betaH") + P; age = jnp.log((t + 5) / 55)
            if "letgo" in has: out = out * jnp.exp(-g("cG") * age)
            if "scar" in has: rest = rest + g("bS") * bad * (1 - last)
            if "mark" in has: rest = rest + g("bM") * bad
            if "chase" in has: rest = rest + g("bL") * bad * last
            if "run" in has: rest = rest + g("bR") * jnp.log(jnp.maximum(runlen, 1.)) * last
            if "back2" in has: rest = rest + g("b2") * prev2
            if "momentum" in has: rest = rest + g("bm") * stays * last * (1 - g("gl") * bad)
            if "left" in has: rest = rest + (g("bkw") * (1 - bad) + g("bkl") * bad) * gone
            if "average" in has: rest = rest + g("bA") * total / jnp.maximum(n, 1.)
            if "mood" in has: rest = rest + g("bw") * wins * last
            if "deckmom" in has: rest = rest + g("bd") * own * last
            V = out + rest
            if "settling" in has: V = V * jnp.exp(g("cT") * age)
            l = logp(V)
            if has & GEARS:
                l2 = logp(g("wv", 1. if "gearstay" in has else 0.) * V + g("bg") * last + g("bh2") * H); both = jnp.stack([l, l2])
                if "blend" in has: belief = jnp.array([1 - g("mix"), g("mix")])
                joint = jnp.log(belief) + both[:, j]; lnow = jax.nn.logsumexp(joint); post = jnp.exp(joint - lnow); move = jnp.array([[1 - g("p12"), g("p12")], [g("p21"), 1 - g("p21")]]); belief = jnp.clip(post @ move, 1e-9, 1.)
            else: lnow = l[j]
            if "lapses" in has: lnow = jnp.logaddexp(lnow + jnp.log1p(-g("eps")), jnp.log(g("eps") / 4))
            me = one[j]; xx = y / 100; sgn = jnp.sign(xx); size = jnp.where(xx == 0, 1., jnp.abs(xx)); u = sgn * size ** g("alpha"); lost = xx < 0
            if "lossweight" in has: u = jnp.where(lost, g("lam") * u, u)
            if "usedto" in has: k = jnp.where(lost, (m + 1) ** -g("cU"), 1.); u, sgn = u * k, sgn * k
            A, A2 = jnp.where(lost, Apun, Arew), jnp.where(lost, Arew, Apun); ev = Ev[j]
            if "surprise" in has: A = jax.nn.sigmoid(jnp.log(A / (1 - A)) + g("cP") * (jnp.abs(u - ev) - 1))
            if "slowing" in has: A = jnp.minimum(A * (n[j] + 1) ** -g("cS"), 1.)
            keep = jnp.where(Ev < 0, jax.nn.sigmoid(jnp.log(D / (1 - D)) + g("dneg")), D) if "slowfade" in has else D * jnp.ones(4)
            if "fresh" in has: keep = jnp.where(n < .5, 1., keep)
            other = keep * Ev - (g("f") * A * u / 3 if "others" in has else 0.)
            Ev = jnp.where(me > 0, Ev + A * (u - Ev), other); EF = jnp.where(me > 0, EF + A * (sgn - EF), EF + A2 * (-sgn / 3 - EF)); PS = jnp.where(me > 0, 1., PS) / (1 + K); H = H + me / 100; bad = jnp.where(me > 0, lost * 1., bad); n = n + me; runlen = jnp.where(last[j] > 0, runlen + 1, 1.); prev2 = last * was; m = m + lost
            return (Ev, EF, PS, H, bad, n, me, prev2, runlen, m, belief, jnp.sign(xx), stays + g("tau") * (last[j] - stays), wins + g("tw") * (jnp.sign(xx) - wins), jnp.where(last[j] > 0, own + g("td") * (1 - own), 0.), jnp.where(last[j] > 0, gone, last), total + me * u), lnow          # was: the sign of the last card
        z = jnp.zeros(4); s0 = (g("Q0") + S, z, z, z, z, z, z, z, jnp.array(1.), jnp.array(0.), jnp.array([1 - 1e-9, 1e-9]) if not has & GEARS else jnp.array([.5, .5]), jnp.array(0.), jnp.array(0.), jnp.array(0.), jnp.array(0.), z, z)
        return jax.lax.scan(step, s0, (ch, net, jnp.arange(1, T + 1) * 1.))[1]
    return f

# ------------------------------------------------------------------ data
def people(name):
    """choices (0 to 3) and net outcomes, people x 100; known: 0 where choice 100 is not in the file."""
    if name.startswith("sim_"): q = np.load(os.path.join(OUT, name + ".npz")); return q["ch"], q["net"], np.ones(q["ch"].shape)
    R = {}
    with open(os.path.join(ROOT, "output", "rnn", f"nova_misses_{name}.csv"), newline="") as f:
        for r in csv.DictReader(f): R.setdefault(int(r["subj"]), {})[int(r["trial"])] = ("ABCD".index(r["prev_deck"]), float(r["prev_net"]), r["stayed"] == "TRUE")
    ids = sorted(R); n = len(ids); ch, net, known = np.zeros((n, 100), int), np.zeros((n, 100)), np.ones((n, 100))
    for i, s in enumerate(ids):
        for t in range(2, 101): ch[i, t - 2], net[i, t - 2] = R[s][t][:2]
        stay = R[s][100][2]; ch[i, 99] = ch[i, 98] if stay else 0; known[i, 99] = stay
    return ch, net, known
def folds(): t = np.arange(1, 101); return np.stack([(t % 10 == f % 10) & (t > 1) for f in range(1, FOLDS + 1)] + [t > 70])          # row 11: fit on choices 1 to 70, predict 71 to 100

# ------------------------------------------------------------------ empirical Bayes
def tools(model):
    parts, names, lo, hi, at = spec(model); f = lp_of(parts, names, lo, hi)
    def obj(x, ch, net, w, mu, s2): return -(f(x, ch, net) * w).sum() + ((x - mu) ** 2 / (2 * s2)).sum()
    both = jax.jit(jax.vmap(lambda x, c, n, w, mu, s2: (obj(x, c, n, w, mu, s2), jax.grad(obj)(x, c, n, w, mu, s2), jax.hessian(obj)(x, c, n, w, mu, s2)), (0, 0, 0, 0, None, None))); val = jax.jit(jax.vmap(obj, (0, 0, 0, 0, None, None))); every = jax.jit(jax.vmap(f)); return both, val, every, names, lo, hi, at
def newton(X, both, val, data, mu, s2, steps=40, tol=1e-6):
    """Damped Newton for everyone at once; each person has an own damping."""
    ch, net, w = data; lam = np.full(len(X), 1e-2); fx, g, H = (np.array(a) for a in both(X, ch, net, w, mu, s2)); I = np.eye(X.shape[1])
    for _ in range(steps):
        e, U = np.linalg.eigh(H); e = np.maximum(np.abs(e), 1e-3) + lam[:, None]; d = -np.einsum("nij,nj->ni", U, np.einsum("nij,ni->nj", U, g) / e); d *= np.minimum(1, 3 / np.maximum(np.abs(d).max(1), 1e-12))[:, None]; Y = X + d; fy = np.nan_to_num(np.array(val(Y, ch, net, w, mu, s2)), nan=np.inf); ok = fy <= fx + 1e-12
        gain = np.where(ok, fx - fy, 0); X = np.where(ok[:, None], Y, X); lam = np.where(ok, np.maximum(lam / 5, 1e-6), np.minimum(lam * 10, 1e6))
        if (gain < tol).all() and ok.mean() > .98: break
        fx, g, H = (np.array(a) for a in both(X, ch, net, w, mu, s2))
    fx, g, H = (np.array(a) for a in both(X, ch, net, w, mu, s2)); e, U = np.linalg.eigh(H); e = np.maximum(e, 1 / (4 * np.max(s2))); V = np.einsum("nij,nj,nij->ni", U, 1 / e, U); return X, np.clip(V, 0, 100)
def eb(model, ch, net, train, start=None, rounds=30, log=None):
    """Group prior by EM. start: (X, mu, sd) of the same people's fit of the smaller model; the new part's numbers begin at off."""
    both, val, every, names, lo, hi, at = TOOLS[model] if model in TOOLS else TOOLS.setdefault(model, tools(model)); x0 = to_x(at, lo, hi); n, k = len(ch), len(at); X = np.tile(x0, (n, 1)); mu, s2 = x0.copy(), np.ones(k)
    if start is not None: q = start[0].shape[1]; X[:, :q] = start[0]; mu[:q], s2[:q] = start[1], start[2] ** 2
    for r in range(rounds):
        X, V = newton(X, both, val, (ch, net, train), mu, s2, 40 if r == 0 else 12); m2 = X.mean(0); v2 = np.maximum((X ** 2 + V).mean(0) - m2 ** 2, 1e-4); change = max(np.abs(m2 - mu).max(), np.abs(np.sqrt(v2) - np.sqrt(s2)).max()); mu, s2 = m2, v2
        if log: log(f"    round {r + 1}: largest change {change:.3f}")
        if change < .01: break
    return X, mu, np.sqrt(s2), np.array(every(X, ch, net)), r + 1
TOOLS = {}
def path(data, model, f): return os.path.join(OUT, data, f"{model}_{f}.pkl")
def job(a):
    data, model, f = a; o = path(data, model, f)
    if os.path.exists(o): return a, 0.
    t0 = time.time(); ch, net, known = people(data); test = folds()[f - 1]; w = known * ~test; parts = model.split("+"); start = None
    if model != "nova":          # start from the fit without the last part
        small = "+".join(parts[:-1]) or "nova"
        if not os.path.exists(path(data, small, f)): job((data, small, f))
        s = pickle.load(open(path(data, small, f), "rb")); start = (s["X"], s["mu"], s["sd"])
    X, mu, sd, lp, r = eb(model, ch, net, w, start); os.makedirs(os.path.dirname(o), exist_ok=True); pickle.dump(dict(X=X, mu=mu, sd=sd, held=(lp * known * test).sum(1), lp=(lp * known * test).astype(np.float32), rounds=r, names=spec(model)[1], minutes=(time.time() - t0) / 60), open(o + ".tmp", "wb")); os.replace(o + ".tmp", o); return a, (time.time() - t0) / 60

# ------------------------------------------------------------------ results
def z_of(d): return d.sum() / (d.std(ddof=1) * np.sqrt(len(d)))
def held(data, model): F = [path(data, model, f) for f in range(1, FOLDS + 1)]; return np.sum([pickle.load(open(p, "rb"))["held"] for p in F], 0) if all(os.path.exists(p) for p in F) else None
def group(data, model):
    q = [pickle.load(open(path(data, model, f), "rb")) for f in range(1, FOLDS + 1)]; _, names, lo, hi, _ = spec(model); m = np.array([lo + (hi - lo) / (1 + np.exp(-r["mu"])) for r in q]); return dict(zip(names, zip(np.median(m, 0), m.min(0), m.max(0))))
def forward(data, model): o = path(data, model, 11); return pickle.load(open(o, "rb"))["held"] if os.path.exists(o) else None
def table(data):
    """Every part twice: on held-out choices spread over the session, and forward (numbers from choices 1 to 70, judged on 71 to 100). A part that describes how a person's session went wins the first test only."""
    S = [f"NOVA + parts, {data} ({len(people(data)[0])} people). {time.strftime('%Y-%m-%d %H:%M')}"]; b, nova = held(data, "habit"), held(data, "nova"); S.append(f"NOVA {nova.sum():.1f}, NOVA + habit {b.sum():.1f}: habit {b.sum() - nova.sum():+.1f}, z {z_of(b - nova):.2f}; forward {(forward(data, 'habit') - forward(data, 'nova')).sum():+.1f}, z {z_of(forward(data, 'habit') - forward(data, 'nova')):.2f}")
    for base in ("habit", "habit+momentum", "habit+momentum+side"):
        b, fb = held(data, base), forward(data, base); rows = []; done = sorted({p[:p.rindex("_")] for p in os.listdir(os.path.join(OUT, data)) if p.endswith(".pkl") and p.startswith(base + "+")}); S += ["", f"On top of NOVA + {base.replace('+', ' + ')}", f"{'part':14s}{'gain':>9s}{'z':>7s}{'better for':>12s}{'forward':>10s}{'z':>7s}   group setting (median of the ten folds, range)"]
        for fn in done:
            n = fn[len(base) + 1:]; h, w = held(data, fn), forward(data, fn)
            if "+" not in n and h is not None: d = h - b; e = w - fb if w is not None and fb is not None else None; rows.append((z_of(d), n, d, e))
        for z, n, d, e in sorted(rows, reverse=True, key=lambda r: r[0]): g = group(data, base + "+" + n); S.append(f"{n:14s}{d.sum():+9.1f}{z:7.2f}{np.mean(d > 0):12.0%}" + (f"{e.sum():+10.1f}{z_of(e):7.2f}" if e is not None else " " * 17) + "   " + ", ".join(f"{k} {g[k][0]:+.2f} ({g[k][1]:+.2f} to {g[k][2]:+.2f})" for k in PARTS[n][0]))
    a, c = (forward(data, m) for m in ("habit+momentum", "habit+gearstay")); S += ["", f"Momentum against gears (gearstay): held-out {(held(data, 'habit+momentum') - held(data, 'habit+gearstay')).sum():+.1f}, z {z_of(held(data, 'habit+momentum') - held(data, 'habit+gearstay')):.2f}; forward {(a - c).sum():+.1f}, z {z_of(a - c):.2f}"]; return S

def make_players(data, truth, seed=1):
    """Made-up players of a model, one for each person of data, with that person's numbers (fold 1); each card is one that the sample saw on that deck. Written to OUT/sim_....npz"""
    name = f"sim_{data}_{truth}_{seed}"; o = os.path.join(OUT, name + ".npz")
    if not os.path.exists(o): ch, net, known = people(data); cards = [net[:, :99][ch[:, :99] == k] for k in range(4)]; c, y = simulate(truth, pickle.load(open(path(data, truth, 1), "rb"))["X"], cards, np.random.default_rng([99, seed])); np.savez(o, ch=c, net=y)
    return name
def simulate(model, X, cards, rng):
    """Players who follow a model, with their own numbers X; each card is drawn from the ones that this sample saw on that deck."""
    parts, names, lo, hi, _ = spec(model); f = lp_of(parts, names, lo, hi); n = len(X); ch, net = np.zeros((n, 100), int), np.zeros((n, 100)); every = jax.jit(jax.vmap(jax.vmap(f, (None, 0, None)), (0, 0, 0)))
    for t in range(100):          # the chance of each of the four decks on trial t, given the past (slow but surely the same model)
        c4 = np.repeat(ch[:, None], 4, 1); c4[:, :, t] = np.arange(4); p = np.exp(np.array(every(X, c4, net)[:, :, t])); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), 3); ch[:, t] = j; net[:, t] = [cards[k][rng.integers(len(cards[k]))] for k in j]
    return ch, net
def check():
    ok = True; rng = np.random.default_rng(1); ch, net = rng.integers(0, 4, (3, 100)), rng.choice([100., 50., -150., -1150., 0.], (3, 100)); _, n0, lo0, hi0, at0 = spec("habit"); x0 = to_x(at0, lo0, hi0) + rng.normal(0, .5, (3, 9)); base = np.array(jax.vmap(lp_of(*spec("habit")[:4]))(x0, ch, net))
    def plain(p, c, y):          # NOVA + habit in plain numpy, from paper 3's equations
        Ar, Ap, Kp, bF, bP, al, Q0, D, bH = p; K = 3 ** Kp - 1; E, F, S, H = np.full(4, Q0), np.zeros(4), np.zeros(4), np.zeros(4); o = []
        for j, v in zip(c, y):
            V = E + bF * F + bP * S + bH * H; o.append(V[j] - np.log(np.exp(V).sum())); x = v / 100; s = np.sign(x); u = s * abs(x) ** al; A, B = (Ar, Ap) if x >= 0 else (Ap, Ar); k = np.arange(4) != j; E[k] *= D; E[j] += A * (u - E[j]); F[j] += A * (s - F[j]); F[k] += B * (-s / 3 - F[k]); S /= 1 + K; S[j] = 1 / (1 + K); H[j] += .01
        return np.array(o)
    P = lo0 + (hi0 - lo0) / (1 + np.exp(-x0)); d = max(np.abs(plain(P[i], ch[i], net[i]) - base[i]).max() for i in range(3)); ok &= d < 1e-9; print(f"{'PASS' if d < 1e-9 else 'FAIL'}  NOVA + habit here and in plain numpy: largest difference {d:.0e}")
    for n in NEW + VARIANTS:
        parts, names, lo, hi, at = spec("habit+" + ("momentum+" if n == "gate" else "") + n); off = to_x(at, lo, hi)
        x = np.concatenate([x0, np.tile(off[9:], (3, 1))], 1); f = jax.vmap(lp_of(parts, names, lo, hi)); v = np.array(f(x, ch, net))
        if n == "lapses": p = np.array([.0]); want = np.logaddexp(base + np.log(1 - .01), np.log(.01 / 4)); d = np.abs(v - want).max()
        elif n in GEARS | {"fresh", "nops"}: d = np.abs(v[:, 0] - base[:, 0]).max() if n == "fresh" else 0.
        else: d = np.abs(v - base).max()
        y = x.copy(); y[:, 9:] += 1.; v = np.array(f(np.where(np.arange(x.shape[1]) == x.shape[1] - 1, x, y), ch, net)) if n == "gate" else v; moved = np.abs(np.array(f(y, ch, net)) - v).max() if len(at) > 9 else np.abs(v - base).max(); good = d < 1e-6 and moved > 1e-3 and np.isfinite(v).all(); ok &= good; print(f"{'PASS' if good else 'FAIL'}  {n}: off differs by {d:.0e}; on changes the predictions by up to {moved:.2f}")
    print("ALL CHECKS PASSED" if ok else "SOMETHING FAILED"); return ok

# ------------------------------------------------------------------ what the winner does: ladder, forward test, patterns, made-up players
LADDER = ["nova", "habit", "habit+momentum", "habit+momentum+side", "habit+momentum+side+average"]; 
ON_TOP = ["habit+momentum+" + q for q in ("side", "average", "gearstay", "back2", "left", "run", "mood", "others", "lossweight", "letgo", "settling", "slowing", "usedto", "scar", "chase", "slowfade", "lapses", "gate", "nops")] + ["habit+momentum+side+" + q for q in ("average", "back2", "left", "run", "others", "letgo", "mood", "gearstay")] + ["habit+momentum+side+average+nops", "momentum", "momentum+side+average"]
def ladder(data):
    ch, net, known = people(data); n = known[:, 1:].sum(1); S = [f"The way from NOVA to the model with the three new parts, {data} ({len(ch)} people), held-out choices. {time.strftime('%Y-%m-%d %H:%M')}", f"{'model':34s}{'numbers':>8s}{'log-lik':>11s}{'step':>8s}{'z':>7s}{'better for':>11s}{'mean chance of the choice made':>32s}{'| forward (71-100)':>19s}{'step':>8s}{'z':>7s}"]; last = None
    for m in LADDER + ["habit+gearstay", "momentum", "momentum+side+average"]:
        h = held(data, m); o = path(data, m, 11); w = pickle.load(open(o, "rb"))["held"] if os.path.exists(o) else None
        if h is None: continue
        ref = last if m in LADDER[1:] else (held(data, "habit"), pickle.load(open(path(data, "habit", 11), "rb"))["held"] if w is not None else None) if m != "nova" else None; d = h - ref[0] if ref else None; e = w - ref[1] if ref and w is not None and ref[1] is not None else None
        S.append(f"{m:34s}{len(spec(m)[1]):8d}{h.sum():11.1f}" + (f"{d.sum():+8.1f}{z_of(d):7.2f}{np.mean(d > 0):11.0%}" if ref else " " * 26) + f"{np.exp(h / n).mean():32.4f}" + (f"{w.sum():19.1f}" if w is not None else "") + (f"{e.sum():+8.1f}{z_of(e):7.2f}" if e is not None else ""))
        if m in LADDER: last = (h, w)
    return S + ["Steps: each model of the ladder against the one above it; the last three rows against NOVA + habit."]
def chances(data, m):
    """Held-out chance of every deck on every trial, people x 100 x 4: each trial from the fold that never saw it."""
    ch, net, known = people(data); parts, names, lo, hi, _ = spec(m); g = jax.jit(jax.vmap(lp_of(parts, names, lo, hi))); F = folds(); P = np.zeros((len(ch), 100, 4))
    for i in range(10):
        X = pickle.load(open(path(data, m, i + 1), "rb"))["X"]
        for t in np.where(F[i])[0]:
            for k in range(4): c = ch.copy(); c[:, t] = k; P[:, t, k] = np.exp(np.array(g(X, c, net)[:, t]))
    return ch, net, known, P
LAGS = (1, 2, 3, 5, 10, 20)
def rhythm(ch, known):
    """How stays cluster in time: autocorrelation of staying within a person, long runs, blocks of 11 choices without a switch or without a stay."""
    st = (ch[:, 1:] == ch[:, :-1]) * 1.; w = known[:, 1:] * 1.; m = (st * w).sum(1) / w.sum(1); r = (st - m[:, None]) * w; b = st.reshape(len(st), 9, 11).mean(2); longest = [np.diff(np.flatnonzero(np.r_[1, q == 0, 1])).max() for q in st]
    return [m.mean()] + [(r[:, k:] * r[:, :-k]).mean() / (r ** 2).mean() for k in LAGS] + [np.mean(longest), (b == 1).mean(), (b == 0).mean()]
def look(data, models=("nova", "habit", "habit+gearstay", "habit+momentum", "habit+momentum+side+average")):
    S = [f"What the models get right and wrong, {data}. {time.strftime('%Y-%m-%d %H:%M')}", "\nOne step ahead, held-out: people, and in brackets the model"]
    for m in models[1:]:
        ch, net, known, P = chances(data, m); prev = ch[:, :-1]; stay = (ch[:, 1:] == prev) * 1.; ps = np.take_along_axis(P[:, 1:], prev[..., None], -1)[..., 0]; w = known[:, 1:] > 0; lost = net[:, :-1] < 0; third = np.digitize(np.arange(2, 101), [35, 68]); run = np.ones_like(ch); two = lambda q: f"{stay[w & q].mean():.3f} ({ps[w & q].mean():.3f})"
        for t in range(1, 100): run[:, t] = np.where(ch[:, t] == ch[:, t - 1], run[:, t - 1] + 1, 1)
        r = run[:, :-1]; x = ch[:, :-2]; q = (x != ch[:, 1:-1]) & (known[:, 2:] > 0); pr = np.take_along_axis(P[:, 2:], x[..., None], -1)[..., 0]; back = ch[:, 2:] == x; l = net[:, :-2] < 0; never = (np.cumsum(np.eye(4)[ch], 1)[:, :-1] == 0) & w[..., None]
        S += [f"  {m}", "    stays after a loss, by third of the session: " + ", ".join(two(lost & (third == k)) for k in range(3)) + ";  after a gain: " + ", ".join(two(~lost & (third == k)) for k in range(3)), "    stays by the length of the run so far: " + ", ".join(f"{a} to {b}: {two((r >= a) & (r <= b))}" for a, b in ((1, 1), (2, 3), (4, 7), (8, 15), (16, 99))),
              "    goes back to the deck just left, seen against expected: " + "; ".join(f"{n} {back[q & y].sum()}/{pr[q & y].sum():.0f} = {back[q & y].sum() / pr[q & y].sum():.2f}" for n, y in (("after a loss on it", l), ("after a gain", ~l))) + f";  first tries of a deck: {(np.eye(4)[ch[:, 1:]] * never).sum():.0f}/{(P[:, 1:] * never).sum():.0f}"]
    S += ["\nPlaying on its own (ten made-up samples with the same people's numbers; standard deviation over samples in brackets). Lag k: is staying now linked to staying k choices ago?", f"  {'':32s}" + "".join(f"{h:>15s}" for h in ["share of stays"] + [f"lag {k}" for k in LAGS] + ["longest run", "blocks all stay", "blocks no stay"])]; ch, _, known = people(data); S.append(f"  {'people':32s}" + "".join(f"{v:15.3f}" for v in rhythm(ch, known)))
    for m in models: R = np.array([rhythm(*(lambda q: (q[0], q[2]))(people(make_players(data, m, s)))) for s in range(1, 11)]); S.append(f"  {m:32s}" + "".join(f"{f'{a:.3f} ({b:.3f})':>15s}" for a, b in zip(R.mean(0), R.std(0))))
    return S
WORLDS = {"habit": ["habit+momentum", "habit+gearstay", "habit+side", "habit+average"], "habit+momentum": ["habit+momentum", "habit+gearstay"], "habit+gearstay": ["habit+momentum", "habit+gearstay"], "habit+momentum+side+average": ["habit+momentum", "habit+momentum+side", "habit+momentum+side+average"]}
def recover(data="replication438"):
    S = [f"Can the test be fooled? Made-up players, one for each person of {data}, with that person's numbers. {time.strftime('%Y-%m-%d %H:%M')}"]; rank = lambda a: np.argsort(np.argsort(a))
    for truth, models in WORLDS.items():
        d = make_players(data, truth); b = held(d, "habit"); S.append(f"\nPlayers who follow {truth}:")
        for m in models: x = held(d, m) - b; S.append(f"  {m:32s} against NOVA + habit {x.sum():+8.1f}, z {z_of(x):6.2f}, better for {np.mean(x > 0):.0%}")
        if truth in models: T, R = (pickle.load(open(path(q, truth, 1), "rb"))["X"] for q in (data, d)); _, names, lo, hi, _ = spec(truth); nat = lambda X: lo + (hi - lo) / (1 + np.exp(-X.mean(0))); S.append("  numbers found back (rank correlation over people; group true, group found): " + "; ".join(f"{n} {np.corrcoef(rank(T[:, i]), rank(R[:, i]))[0, 1]:.2f} ({nat(T)[i]:.2f}, {nat(R)[i]:.2f})" for i, n in enumerate(names)))
    a, g = (held(data, m) for m in ("habit+momentum", "habit+gearstay")); S.append(f"\nPeople, {data}: momentum minus gears {(a - g).sum():+.1f}, z {z_of(a - g):.2f}"); return S

def main():
    a = sys.argv[1:] or [""]
    if a[0] == "check": sys.exit(not check())
    if a[0] == "table": s = table(a[1]); print("\n".join(s)); os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, f"table_{a[1]}.txt"), "w").write("\n".join(s) + "\n"); return
    if a[0] == "fit":
        data = a[1]; models = list(dict.fromkeys(["habit+" + n for n in NEW + VARIANTS if n != "gate"] + ["habit+momentum"] + LADDER[2:] + ON_TOP)) if a[2:] == ["all"] else ["nova" if m == "nova" else "habit" if m == "habit" else "habit+" + m for m in a[2:]]; pool = max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 1)), 16)); t0 = time.time()
        depth = lambda m: 0 if m == "nova" else m.count("+") + 1; every = {m for k in models + ["nova", "habit"] for m in ["nova"] * (k == "nova") + ["+".join(k.split("+")[:j]) for j in range(1, depth(k) + 1)]}
        for stage in [[(data, m, f) for m in sorted(every) if depth(m) == dep for f in list(range(1, 11)) + [11]] for dep in range(max(map(depth, every)) + 1)]:
            stage = [s for s in stage if not os.path.exists(path(*s))]
            if stage:
                with mp.get_context("spawn").Pool(min(pool, len(stage))) as P:
                    for i, (s, m) in enumerate(P.imap_unordered(job, stage), 1): print(f"  {i}/{len(stage)} {s[1]}, fold {s[2]}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
        return
    if a[0] in ("ladder", "look", "recover"):
        if a[0] == "recover":
            make = [(make_players(a[1], t), m) for t, ms in WORLDS.items() for m in ["nova", "habit"] + ms]
            with mp.get_context("spawn").Pool(max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 1)), 16))) as P:
                for dep in range(5): list(P.imap_unordered(job, [(d, m, f) for d, m in dict.fromkeys(make) if (0 if m == "nova" else m.count("+") + 1) == dep for f in range(1, 11)]))
        s = dict(ladder=ladder, look=look, recover=recover)[a[0]](a[1]); print("\n".join(s)); open(os.path.join(OUT, f"{a[0]}_{a[1]}.txt"), "w").write("\n".join(s) + "\n"); return
    sys.exit("Say check, fit, table, ladder, look or recover.")
if __name__ == "__main__": main()
