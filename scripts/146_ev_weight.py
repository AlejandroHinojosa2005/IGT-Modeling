#!/usr/bin/env python3
"""Does expected value need a weight of its own? Alejandro's question of December 30, 2026. Exploration on the two disclosed IGT samples; written before the run.

ORL (Haines et al., 2018), ORL + alpha and NOVA score a deck by V = EV + betaF EF + betaP PS (+ betaH H + momentum). Win frequency and perseverance have weights; the weight of EV is fixed at 1. The choice rule has no
other setting for how strongly people follow the values, so a net outcome of $100 counts as exactly 1 for everybody, whatever alpha is. Here EV gets a weight w (0 to 10; 1 gives the old model back):
    V = w EV + betaF EF + betaP PS + ...
The question for paper 1: alpha came out low (median .39). Low alpha also makes EV count less, so a part of alpha's success could be the missing weight. For papers 3 to 5: does the weight help NOVA, and can it be measured?

  models    ORL; ORL + w; ORL + alpha; both, reached from either side (orl+alpha+w and orl+w+alpha are one model; the two fits must agree)
            NOVA; NOVA + habit; NOVA + habit + momentum; each without and with w
  fits      script 99's, as in paper 3 (here up to 60 rounds, there 30): a group prior by empirical Bayes, ten folds of held-out choices, and forward (numbers from choices 1 to 70, judged on 71 to 100). A bigger model starts from the smaller one, switched off
  people    the replication sample (438) and Horstmann (162), from output/rnn/nova_misses_*.csv, as script 99. data-raw is not read; the blind IGT data and Ahn et al. (2014) stay closed

RULES, set before the run
  1  THE WEIGHT HELPS a model if w wins on held-out choices with z > 1.645 in BOTH samples and does not lose forward (summed gain above 0) in both.
  2  ALPHA AND THE WEIGHT. Alpha is REAL if alpha still wins on top of w (z > 1.645 held out, and not losing forward) in both samples. A PART OF ALPHA WAS THE WEIGHT if w also wins on top of alpha (as in rule 1) and alpha's median
     then rises (by more than .02). How much of alpha's gain w alone reaches is printed beside the same share in made-up players who have alpha and no weight: the two can imitate each other, so the share alone proves nothing.
     Both are one model reached from two sides; if the two fits differ (|z| > 1.645) in a sample, rule 2 stays open
  3  CAN IT BE FOOLED? Three samples of made-up players each, one player for each person of the replication sample, with that person's numbers:
       players with alpha and w = 1        does w win falsely on top of alpha? How much of alpha's gain can w alone imitate?
       players with w and alpha = 1        does alpha win falsely on top of w? How much of w's gain can alpha alone imitate?
       NOVA + habit + momentum, w = 1      does w win falsely?
       NOVA + habit + momentum + w         does w win, and are w and alpha found back? Trusted for single people only from a rank correlation of .60, the bar of paper 1
     If w wins falsely (z > 1.645) in two of the three samples without it, its win in people does not count for that family of models. If it does not win where it is there, a "does not help" says nothing.
     Limits: each card is drawn from all cards that the sample saw on that deck, not in the order of the task; and people's numbers from 100 choices lie closer together than their true ones, which makes them harder to find back
Changed before the first run after an outside audit (Gemini): choice 100 is not scored for anybody (it is known only for people who stayed, and scoring those alone would favor models that stay); rule 2; three samples instead of one.
Nothing in papers 1 to 3 changes by itself: the result says what to write and where. The registered tests of paper 4 are not touched.

  ~/.venvs/p4/bin/python scripts/146_ev_weight.py check          # the models against plain numpy, and off = the old models of script 99
  ~/.venvs/p4/bin/python scripts/146_ev_weight.py                # everything. If it stops, run it again: finished fits are kept, those of another version of this script are not used
Writes output/ev_weight/summary.txt. Needs script 99. P4_CORES sets the cores; EV_WEIGHT_OUT another folder; "quick" is a test of the script with few people, saved apart.
"""
import os, sys
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import hashlib, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
s_ = importlib.util.spec_from_file_location("p4nova", os.path.join(HERE, "99_p4_nova_parts.py")); N = importlib.util.module_from_spec(s_); sys.modules["p4nova"] = N; s_.loader.exec_module(N)
import jax, jax.numpy as jnp
QUICK = "quick" in sys.argv; OUT = os.environ.get("EV_WEIGHT_OUT", os.path.join(ROOT, "output", "ev_weight" + ("_quick" if QUICK else ""))); CORES = max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 2)), 16)); FOLDS = N.FOLDS; Z95 = 1.645
WORK = os.path.join(OUT, "fits_" + hashlib.sha256((str(QUICK)).encode() + b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("99_p4_nova_parts.py", os.path.basename(__file__)))).hexdigest()[:10])
SAMPLES = ("replication438", "horstmann"); MAIN = SAMPLES[0]
# name: lower limit, upper limit, value where a fit starts (for a part that is added: the value that switches it off). As in paper 1 and script 99; w is new
NUM = dict(Arew=(.01, 1, .4), Apun=(.01, 1, .25), Kprime=(0, 5, .45), betaF=(-10, 10, 1.5), betaP=(-10, 10, -.4), alpha=(.01, 2, 1.), Q0=(-5, 5, 1.7), D=(0, 1, .96), betaH=(-10, 10, 0.), bm=(-10, 10, 0.), tau=(0, 1, .2), w=(0, 10, 1.))
ORL = ("Arew", "Apun", "Kprime", "betaF", "betaP"); NOVA = (*ORL, "alpha", "Q0", "D"); PART = dict(alpha=("alpha",), w=("w",), habit=("betaH",), momentum=("bm", "tau"))
def numbers(model): a = model.split("+"); return [*(ORL if a[0] == "orl" else NOVA), *(n for p in a[1:] for n in PART[p])]
def limits(model): q = [NUM[n] for n in numbers(model)]; at = [.45 if n == "alpha" and model.startswith("nova") else x[2] for n, x in zip(numbers(model), q)]; return np.array([x[0] for x in q], float), np.array([x[1] for x in q], float), np.array(at, float)
def lp_of(names, lo, hi):
    """Log chance of every choice of one person. A number that the model does not have stands at its old value: alpha 1, Q0 0, D 1, betaH 0, no momentum, w 1."""
    ix = {n: i for i, n in enumerate(names)}; lo, hi = jnp.array(lo), jnp.array(hi); one = jnp.eye(4)
    def f(x, ch, net):
        p = lo + (hi - lo) * jax.nn.sigmoid(x); g = lambda n, d: p[ix[n]] if n in ix else d; Arew, Apun, K, al, D, w = g("Arew", 0.), g("Apun", 0.), 3 ** g("Kprime", 0.) - 1, g("alpha", 1.), g("D", 1.), g("w", 1.)
        def step(s, a):
            Ev, EF, PS, H, last, stays = s; j, y = a; V = w * Ev + EF * g("betaF", 0.) + PS * g("betaP", 0.) + H * g("betaH", 0.) + g("bm", 0.) * stays * last; l = jax.nn.log_softmax(V)[j]
            me = one[j]; xx = y / 100; sgn = jnp.sign(xx); u = sgn * jnp.where(xx == 0, 1., jnp.abs(xx)) ** al; lost = xx < 0; A, A2 = jnp.where(lost, Apun, Arew), jnp.where(lost, Arew, Apun)
            return (jnp.where(me > 0, Ev + A * (u - Ev), D * Ev), jnp.where(me > 0, EF + A * (sgn - EF), EF + A2 * (-sgn / 3 - EF)), jnp.where(me > 0, 1., PS) / (1 + K), H + me / 100, me, stays + g("tau", 0.) * (last[j] - stays)), l
        z = jnp.zeros(4); return jax.lax.scan(step, (g("Q0", 0.) * jnp.ones(4), z, z, z, z, jnp.array(0.)), (ch, net))[1]
    return f
def tools(model):
    """What script 99's eb() needs: the penalized loss with its derivatives, for everybody at once."""
    if model not in N.TOOLS:
        lo, hi, at = limits(model); f = lp_of(numbers(model), lo, hi)
        def obj(x, ch, net, w, mu, s2): return -(f(x, ch, net) * w).sum() + ((x - mu) ** 2 / (2 * s2)).sum()
        both = jax.jit(jax.vmap(lambda *a: (obj(*a), jax.grad(obj)(*a), jax.hessian(obj)(*a)), (0, 0, 0, 0, None, None))); N.TOOLS[model] = (both, jax.jit(jax.vmap(obj, (0, 0, 0, 0, None, None))), jax.jit(jax.vmap(f)), numbers(model), lo, hi, at)
    return N.TOOLS[model]

# ------------------------------------------------------------------ people, made-up players, fits
def at(data, model, f): return os.path.join(WORK, data, f"{model}_{f}.pkl")
def get(f):
    with open(f, "rb") as h: return pickle.load(h)
def save(f, x):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f + ".tmp", "wb") as h: pickle.dump(x, h)
    os.replace(f + ".tmp", f)
def people(data):
    """Choices, net outcomes, and which choices are known (the 100th only for those who stayed: see script 99). A made-up sample: "sim " and the model that its players follow."""
    if data.startswith("sim "): d = get(os.path.join(WORK, data + ".pkl")); return d["ch"], d["net"], (np.arange(100) < 99) * np.ones(d["ch"].shape)
    ch, net, known = N.people(data); known = known.copy(); known[:, 99] = 0; return (ch[:40], net[:40], known[:40]) if QUICK else (ch, net, known)          # choice 100: see above
def smaller(model): return "+".join(model.split("+")[:-1])
def fit(a):
    data, model, f = a; o = at(data, model, f); t0 = time.time()
    if os.path.exists(o): return a, 0.
    ch, net, known = people(data); test = N.folds()[f - 1]; start = None; tools(model)
    if "+" in model: s = get(at(data, smaller(model), f)); start = (s["X"], s["mu"], s["sd"])
    X, mu, sd, lp, r = N.eb(model, ch, net, known * ~test, start, rounds=4 if QUICK else 60); save(o, dict(X=X, mu=mu, sd=sd, held=(lp * known * test).sum(1), rounds=r)); return a, (time.time() - t0) / 60
TRUTH = {"alpha, no weight": "orl+alpha", "a weight, no alpha": "orl+w", "NOVA + habit + momentum, no weight": "nova+habit+momentum", "NOVA + habit + momentum and a weight": "nova+habit+momentum+w"}
REPS = 2 if QUICK else 3
def players(a):
    """One made-up player for each person of the main sample, with that person's numbers (fold 1). Each card is one that the sample saw on that deck."""
    truth, rep = a; o = os.path.join(WORK, f"sim {truth} {rep}.pkl")
    if os.path.exists(o): return a
    ch0, net0, _ = people(MAIN); cards = [net0[:, :99][ch0[:, :99] == k] for k in range(4)]; X = get(at(MAIN, truth, 1))["X"]; lo, hi, _ = limits(truth); P = lo + (hi - lo) / (1 + np.exp(-X)); q = {n: P[:, i] for i, n in enumerate(numbers(truth))}; g = lambda n, d: q.get(n, np.full(len(X), d))[:, None]
    rng = np.random.default_rng([146, list(TRUTH.values()).index(truth), rep]); n = len(X); ch, net = np.zeros((n, 100), int), np.zeros((n, 100)); E, F, S, H, last, stays = np.repeat(g("Q0", 0.), 4, 1), np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 1)); K = 3 ** g("Kprime", 0.) - 1
    for t in range(100):
        V = g("w", 1.) * E + g("betaF", 0.) * F + g("betaP", 0.) * S + g("betaH", 0.) * H + g("bm", 0.) * stays * last; c = np.exp(V - V.max(1, keepdims=True)); c = (c / c.sum(1, keepdims=True)).cumsum(1); c[:, -1] = 1.; j = (c > rng.random((n, 1))).argmax(1); y = np.array([cards[k][rng.integers(len(cards[k]))] for k in j]); ch[:, t], net[:, t] = j, y
        me = np.eye(4)[j]; x = (y / 100)[:, None]; sg = np.sign(x); u = sg * np.where(x == 0, 1, np.abs(x)) ** g("alpha", 1.); lost = x < 0; A, B = np.where(lost, g("Apun", 0.), g("Arew", 0.)), np.where(lost, g("Arew", 0.), g("Apun", 0.))
        E, F, S, H, stays = np.where(me > 0, E + A * (u - E), g("D", 1.) * E), np.where(me > 0, F + A * (sg - F), F + B * (-sg / 3 - F)), np.where(me > 0, 1., S) / (1 + K), H + me / 100, stays + g("tau", 0.) * ((last * me).sum(1, keepdims=True) - stays); last = me
    save(o, dict(ch=ch, net=net, P=P)); return a
def check():
    """The models against the equations in plain numpy, and with w = 1 against script 99's own models."""
    rng = np.random.default_rng(1); ch, net = rng.integers(0, 4, (3, 100)), rng.choice([100., 50., -150., -1150., 0.], (3, 100)); ok = True
    def plain(q, c, y):
        E, F, S, H, last, stays, o = np.full(4, q.get("Q0", 0.)), np.zeros(4), np.zeros(4), np.zeros(4), None, 0., []
        for j, v in zip(c, y):
            V = q.get("w", 1.) * E + q["betaF"] * F + q["betaP"] * S + q.get("betaH", 0.) * H
            if last is not None: V[last] += q.get("bm", 0.) * stays
            o.append(V[j] - np.log(np.exp(V).sum())); x = v / 100; s = np.sign(x); u = s * abs(x) ** q.get("alpha", 1.); A, B = (q["Arew"], q["Apun"]) if x >= 0 else (q["Apun"], q["Arew"]); k = np.arange(4) != j
            E[k] *= q.get("D", 1.); E[j] += A * (u - E[j]); F[j] += A * (s - F[j]); F[k] += B * (-s / 3 - F[k]); S[j] = 1.; S /= 3 ** q["Kprime"]; H[j] += .01; stays += q.get("tau", 0.) * ((j == last) - stays); last = j
        return np.array(o)
    for m in MODELS:
        lo, hi, at_ = limits(m); n = numbers(m); x = N.to_x(at_, lo, hi) + rng.normal(0, .5, (3, len(n))); v = np.array(jax.vmap(lp_of(n, lo, hi))(x, ch, net)); P = lo + (hi - lo) / (1 + np.exp(-x)); d = max(np.abs(plain(dict(zip(n, P[i])), ch[i], net[i]) - v[i]).max() for i in range(3)); good = d < 1e-9; ok &= good; print(f"{'PASS' if good else 'FAIL'}  {m}: {len(n)} numbers; against plain numpy {d:.0e}")
        if m.startswith("nova") and m.endswith("+w"):
            old = "+".join(m.split("+")[1:-1]) or "nova"; x[:, -1] = N.to_x(np.array([1.]), np.array([0.]), np.array([10.])); a = np.array(jax.vmap(lp_of(n, lo, hi))(x, ch, net)); b = np.array(jax.vmap(N.lp_of(*N.spec(old)[:4]))(x[:, :-1], ch, net)); d = np.abs(a - b).max(); good = d < 1e-9; ok &= good; print(f"{'PASS' if good else 'FAIL'}      with w = 1 it is script 99's {old}: {d:.0e}")
    print("ALL CHECKS PASSED" if ok else "SOMETHING FAILED"); return ok

# ------------------------------------------------------------------ results
MODELS = ["orl", "orl+w", "orl+alpha", "orl+alpha+w", "orl+w+alpha", "nova", "nova+w", "nova+habit", "nova+habit+w", "nova+habit+momentum", "nova+habit+momentum+w"]
FAMILY = (("ORL", "orl"), ("ORL + alpha", "orl+alpha"), ("NOVA", "nova"), ("NOVA + habit", "nova+habit"), ("NOVA + habit + momentum", "nova+habit+momentum"))
SIMS = {"orl+alpha": MODELS[:5], "orl+w": MODELS[:5], "nova+habit+momentum": MODELS[5:6] + ["nova+habit"] + MODELS[9:], "nova+habit+momentum+w": MODELS[5:6] + ["nova+habit"] + MODELS[9:]}
def z_of(d): return float(d.sum() / (d.std(ddof=1) * np.sqrt(len(d)))) if d.std() > 0 else 0.
def held(data, m): return np.sum([get(at(data, m, f))["held"] for f in range(1, FOLDS + 1)], 0)
def ahead(data, m): return get(at(data, m, 11))["held"]
def gain(data, big, small): d = held(data, big) - held(data, small); return float(d.sum()), z_of(d), float((d > 0).mean())
def rank(a, b): r = lambda x: (lambda u: (np.cumsum(u[2]) - (u[2] - 1) / 2)[u[1]])(np.unique(x, return_inverse=True, return_counts=True)); return float(np.corrcoef(r(a), r(b))[0, 1])
def natural(data, m, f=1): d = get(at(data, m, f)); lo, hi, _ = limits(m); return {n: lo[i] + (hi[i] - lo[i]) / (1 + np.exp(-d["X"][:, i])) for i, n in enumerate(numbers(m))}
def main():
    o = os.path.join(OUT, "summary.txt")
    if os.path.exists(o): sys.exit(f"{os.path.relpath(o, ROOT)} exists.")
    if not check(): sys.exit(1)
    S = []; say = lambda x="": (S.append(x), print(x, flush=True)); t0 = time.time(); depth = lambda m: m.count("+"); done = 0
    def run(pool, jobs):
        nonlocal done
        for k in range(4):
            q = [j for j in jobs if depth(j[1]) == k and not os.path.exists(at(*j))]
            for a, m in pool.imap_unordered(fit, q, 1): done += 1; print(f"  {done}: {a[0]}, {a[1]}, fold {a[2]}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    with mp.get_context("spawn").Pool(CORES) as pool:
        run(pool, [(d, m, f) for d in SAMPLES for m in MODELS for f in range(1, FOLDS + 2)]); list(pool.imap_unordered(players, [(t, r) for t in TRUTH.values() for r in range(REPS)], 1)); run(pool, [(f"sim {t} {r}", m, f) for r in range(REPS) for t, ms in SIMS.items() for m in ms for f in range(1, FOLDS + 1)])
    say(f"Does expected value need a weight of its own? {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/146_ev_weight.py" + (". QUICK: a test of the script, not a result" if QUICK else "")); W = {}
    for d in SAMPLES:
        n = len(people(d)[0]); say(f"\n{d}, {n} people. Held-out choices: gain in log-likelihood of the bigger model\n  {'':44s}{'gain':>9s}{'z':>7s}{'better for':>12s}{'forward':>10s}{'z':>7s}")
        def line(t, big, small): g, z, p = gain(d, big, small); e = ahead(d, big) - ahead(d, small); W[d, big, small] = (g, z, float(e.sum())); say(f"  {t:44s}{g:>+9.1f}{z:>7.2f}{p:>12.0%}{e.sum():>+10.1f}{z_of(e):>7.2f}")
        [line(f"{t}: + weight", m + "+w", m) for t, m in FAMILY]; line("ORL: + alpha", "orl+alpha", "orl"); line("ORL + weight: + alpha", "orl+w+alpha", "orl+w"); line("ORL + weight against ORL + alpha", "orl+w", "orl+alpha"); line("both, two ways to get there (should be about 0)", "orl+w+alpha", "orl+alpha+w")
        for m in ("orl+w", "orl+alpha", "orl+alpha+w", "orl+w+alpha", "nova+habit", "nova+habit+w", "nova+habit+momentum+w"):
            q = natural(d, m); say(f"  people's numbers, {m:24s}" + "; ".join(f"{k}: median {np.median(q[k]):.2f}, middle half {np.quantile(q[k], .25):.2f} to {np.quantile(q[k], .75):.2f}" for k in ("w", "alpha") if k in q) + (f"; rank correlation of w and alpha {rank(q['w'], q['alpha']):+.2f}" if "w" in q and "alpha" in q else ""))
        r = [get(at(d, m, f))["rounds"] for m in MODELS for f in range(1, FOLDS + 2)]; say(f"  fits that still moved after the last round: {sum(x >= (4 if QUICK else 60) for x in r)} of {len(r)}")
    say(f"\nMade-up players, one for each person of the main sample, {REPS} samples"); R = {}
    for t, m in TRUTH.items():
        say(f"  {t}"); pairs = [("ORL: + alpha", "orl+alpha", "orl"), ("ORL: + weight", "orl+w", "orl"), ("ORL + alpha: + weight", "orl+alpha+w", "orl+alpha"), ("ORL + weight: + alpha", "orl+w+alpha", "orl+w")] if m.startswith("orl") else [("NOVA + habit + momentum: + weight", "nova+habit+momentum+w", "nova+habit+momentum")]
        for name, a, b in pairs: R[m, a, b] = [gain(f"sim {m} {r}", a, b) for r in range(REPS)]; say(f"    {name:36s}" + "   ".join(f"{g:+8.1f} (z {z:5.2f})" for g, z, _ in R[m, a, b]))
        best = "orl+alpha+w" if m.startswith("orl") else "nova+habit+momentum+w"; F = []
        for r in range(REPS): true = dict(zip(numbers(m), get(os.path.join(WORK, f"sim {m} {r}.pkl"))["P"].T)); found = natural(f"sim {m} {r}", best); F.append({n: rank(true[n], found[n]) for n in ("w", "alpha") if n in true})
        R[m, "found"] = {n: float(np.mean([x[n] for x in F])) for n in F[0]}; say(f"    numbers of single people found back by {best} (rank correlation, mean): " + ", ".join(f"{k} {v:.2f}" for k, v in R[m, "found"].items()))
    often = lambda *k: sum(z > Z95 for _, z, _ in R[k]) >= 2; fooled = {"orl": often("orl+alpha", "orl+alpha+w", "orl+alpha"), "nova": often("nova+habit+momentum", "nova+habit+momentum+w", "nova+habit+momentum")}; seen = {"orl": often("orl+w", "orl+alpha+w", "orl+alpha"), "nova": often("nova+habit+momentum+w", "nova+habit+momentum+w", "nova+habit+momentum")}; helps = {}; say("\nTHE VERDICTS")
    for t, m in FAMILY:
        if m == "orl": continue          # without alpha the weight has two jobs: see 2
        k = "orl" if m.startswith("orl") else "nova"; w = [W[d, m + "+w", m] for d in SAMPLES]; good = all(x[1] > Z95 and x[2] > 0 for x in w); helps[m] = good and not fooled[k]
        say(f"  1 {t}: the weight " + ("wins, but it also wins in made-up players without it: DOES NOT COUNT" if good and fooled[k] else "HELPS" if good else "DOES NOT HELP" + ("" if seen[k] else ", but this test does not see a weight that is there either, so this says nothing")) + f" (held out z {w[0][1]:.2f} and {w[1][1]:.2f}; forward {w[0][2]:+.1f} and {w[1][2]:+.1f})")
    a = [W[d, "orl+w+alpha", "orl+w"] for d in SAMPLES]; share = [W[d, "orl+w", "orl"][0] / W[d, "orl+alpha", "orl"][0] if W[d, "orl+alpha", "orl"][0] > 0 else float("nan") for d in SAMPLES]; apart = [W[d, "orl+w+alpha", "orl+alpha+w"][1] for d in SAMPLES]; med = lambda d, m: float(np.median(natural(d, m)["alpha"])); up = [(med(d, "orl+alpha"), med(d, "orl+alpha+w")) for d in SAMPLES]
    alike = [x[0] / y[0] if y[0] > 0 else float("nan") for x, y in zip(R["orl+alpha", "orl+w", "orl"], R["orl+alpha", "orl+alpha", "orl"])]; real = all(x[1] > Z95 and x[2] > 0 for x in a); false = often("orl+w", "orl+w+alpha", "orl+w")
    split = any(abs(x) > Z95 for x in apart)
    if split: say(f"  2 OPEN: the two ways to the model with both do not agree (z {apart[0]:.2f} and {apart[1]:.2f}), so the next two lines are numbers and no verdicts")
    say(f"  2 ALPHA is {'(open)' if split else 'NOT SAFE: it also wins in made-up players who have a weight and no alpha' if real and false else 'REAL' if real else 'NOT SHOWN TO BE REAL once EV has a weight'} (on top of the weight: z {a[0][1]:.2f} and {a[1][1]:.2f}; forward {a[0][2]:+.1f} and {a[1][2]:+.1f})")
    say(f"  2 {'(open)' if split else 'A PART OF ALPHA WAS THE WEIGHT' if helps['orl+alpha'] and all(y > x + .02 for x, y in up) else 'no sign that a part of alpha was the weight'}: alpha's median goes from {up[0][0]:.2f} to {up[0][1]:.2f} and from {up[1][0]:.2f} to {up[1][1]:.2f} when the weight is added. The weight alone reaches {share[0]:.0%} and {share[1]:.0%} of alpha's gain; in made-up players with alpha and no weight " + ", ".join(f"{x:.0%}" for x in alike))
    q = R["nova+habit+momentum+w", "found"]; say("  3 SINGLE PEOPLE: " + "; ".join(f"{'the weight' if k == 'w' else 'alpha'} is {'found back well enough' if v >= .6 else 'NOT found back well enough'} ({v:.2f}, needed .60)" for k, v in q.items()))
    say(f"\n{(time.time() - t0) / 60:.0f} minutes."); save(os.path.join(OUT, "numbers.pkl"), dict(people=W, players=R))
    with open(o + ".part", "w") as h: h.write("\n".join(S) + "\n")
    os.replace(o + ".part", o); print("->", os.path.relpath(o, ROOT))
if __name__ == "__main__": sys.exit(0 if check() else 1) if "check" in sys.argv else main()
