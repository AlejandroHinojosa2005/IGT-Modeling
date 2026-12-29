#!/usr/bin/env python3
"""Paper 4, H7: do momentum and routes improve NOVA on IGT choices that no one here has seen? Written December 27, 2026, before the registration and before the blind data were downloaded.

Data: Chavez-Sanchez et al. (2026), 59 people, 200 choices each. They are downloaded only after the registration, and scored last. A small script, written when their format is known, puts them into
data-raw/p4_blind.csv with the columns subj, trial, choice (1 to 4; empty = no choice), win, loss. It may only rename and copy.
H7 has three steps in a fixed order. Each is NOVA with one piece more against NOVA without it: held-out choices of ten folds (fold f holds out choices f, f + 10, ...; choice 1 never), group prior by
empirical Bayes in these 59 people, as in scripts 54 and 99; z > 1.645, paired over people. A step counts only if the steps before it hold, so no correction for three tests is needed. All are reported.
  1  momentum        S <- S + tau (stayed - S), where stayed is 1 or 0;  bm S is added to the deck just chosen. Two numbers
  2  route           M[from, :] <- M[from, :] + tT (one(to) - M[from, :]) at every switch;  bT M[last deck, :] is added. Two numbers
  3  two-step route  the same for the last two decks: what followed after them in this order; speed .3 for everyone;  bW M2[deck before, last deck, :] is added. One number
Where they come from: scripts 99, 104 and 105, on the two disclosed samples.
Described beside them: momentum with no new number (tau = Apun, bm = -betaP), its rival with two gears, one memory for staying and going in place of momentum and route (moves), and NOVA + habit; the
forward test (numbers from the first 70% of the choices, judged on the rest); the gain in each half of the session; how staying clusters in time and how often routes are repeated, in people and models.
Rules set now: people with fewer than 80% valid choices are left out. A choice that was not made stays in its place (changed December 29, 2026, before the registration and before the data were
downloaded; Alejandro found that joining the choices around a gap makes neighbours of trials that are not): nothing is learned from it, the values and memories wait, and the chain is broken: the next choice
has no last deck, so it is no stay, no switch and no route, and momentum and routes say nothing about it. Folds and the forward test go by the number of the trial, for everyone the same. The models that are
only described and come from other scripts (habit, two gears, momentum with no new number) take the last deck that was chosen, also across a gap. Amounts are divided by 100 if the two most common wins are 50 and 100, as in the
original game; otherwise by the number that gives net outcomes the typical size (root mean square) that they have, divided by 100, in the two disclosed samples.

  ~/.venvs/p4/bin/python scripts/103_p4_h7.py rehearse                                       # made-up players at the size of the blind data. Needs the results of scripts 100 and 104 (igt)
  ~/.venvs/p4/bin/python scripts/103_p4_h7.py score --registered https://osf.io/XXXXX        # once, after every other step
Writes output/p4/score/h7_rehearsal.txt and 4_h7.txt. Needs scripts 99, 100 and 104.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import collections, csv, importlib.util, multiprocessing as mp, pickle, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.environ.get("P4_SCORE_OUT", os.path.join(ROOT, "output", "p4", "score")); DRAWS = os.environ.get("P4_ROUTE_OUT", os.path.join(ROOT, "output", "p4", "routes"))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
sys.path.insert(0, HERE)
G = load("p4parts", "99_p4_nova_parts.py"); TIED = load("p4links", "100_p4_explore_exploit.py").N; W = load("p4w", "99_p4_nova_parts.py"); jax, jnp = G.jax, G.jnp; Z95, TRACE = 1.645, .3
STEPS = [("momentum", "nova"), ("momentum+route", "momentum"), ("momentum+route+two", "momentum+route")]; BESIDE = ["tie_both", "gearstay", "moves", "habit"]
NAMES = {"nova": "NOVA", "momentum": "NOVA + momentum", "momentum+route": "  + route", "momentum+route+two": "    + two-step route", "tie_both": "NOVA + momentum, no new number", "gearstay": "NOVA + two gears", "moves": "NOVA + one memory (moves)", "habit": "NOVA + habit"}
W.PARTS = {"momentum": G.PARTS["momentum"], "route": (["bT", "tT"], [-10, 0], [10, 1], [0, .3]), "two": (["bW"], [-10], [10], [0]), "moves": (["bV", "tV"], [-10, 0], [10, 1], [0, .3])}
def lp_of(parts, names, lo, hi):
    """NOVA with momentum, routes, two-step routes, or one memory of moves. A choice below 0 was not made: values and memories wait, and there is no last deck after it."""
    ix = {n: i for i, n in enumerate(names)}; lo, hi = jnp.array(lo), jnp.array(hi); one = jnp.eye(4)
    def f(x, ch, net):
        p = lo + (hi - lo) * jax.nn.sigmoid(x); g = lambda n, d=0.: p[ix[n]] if n in ix else d; Ar, Ap, K, D = g("Arew"), g("Apun"), 3 ** g("Kprime") - 1, g("D")
        def step(s, a):
            Ev, EF, PS, last, S, M, V1, M2, prev = s; made, j, y = a[0] >= 0, jnp.maximum(a[0], 0), a[1]; pair = prev[:, None] * last[None]; V = Ev + EF * g("betaF") + PS * g("betaP") + g("bm") * S * last + g("bT") * (last @ M) + g("bV") * (last @ V1) + g("bW") * jnp.einsum("ab,abk->k", pair, M2); l = jax.nn.log_softmax(V)[j]
            me = one[j]; xx = y / 100; sgn = jnp.sign(xx); size = jnp.where(xx == 0, 1., jnp.abs(xx)); u = sgn * size ** g("alpha"); lost = xx < 0; A, A2 = jnp.where(lost, Ap, Ar), jnp.where(lost, Ar, Ap); Ev = jnp.where(me > 0, Ev + A * (u - Ev), D * Ev); EF = jnp.where(me > 0, EF + A * (sgn - EF), EF + A2 * (-sgn / 3 - EF)); PS = jnp.where(me > 0, 1., PS) / (1 + K)
            has = last.sum() > 0; left = has & (last[j] < .5); M = jnp.where(left, M + g("tT") * last[:, None] * (me - M), M); V1 = jnp.where(has, V1 + g("tV") * last[:, None] * (me - V1), V1); M2 = M2 + TRACE * pair[..., None] * (me - M2); S = jnp.where(has, S + g("tau") * (last[j] - S), S)
            return jax.tree_util.tree_map(lambda new, old: jnp.where(made, new, old), (Ev, EF, PS, me, S, M, V1, M2, last), (*s[:3], 0 * last, s[4], *s[5:8], 0 * last)), jnp.where(made, l, 0.)
        z = jnp.zeros(4); m = jnp.zeros((4, 4)); return jax.lax.scan(step, (g("Q0") + z, z, z, z, jnp.array(0.), m, m, jnp.zeros((4, 4, 4)), z), (ch, net))[1]
    return f
W.lp_of = lp_of; engine = lambda model: TIED if model == "tie_both" else W if set(model.split("+")) <= {"nova", "momentum", "route", "two", "moves"} else G
def folds(T): t = np.arange(1, T + 1); return np.stack([(t % 10 == f % 10) & (t > 1) for f in range(1, 11)] + [t > round(.7 * T)])
def together(ch):
    """The order that puts each person's made choices first, for the models of other scripts: they know no missed choices."""
    return np.argsort(ch < 0, 1, kind="stable")
def eb(E, m, ch, net, use, start):
    """E.eb, with missed choices: this script's own models take them as they are; the others get the made choices in a row, and their log-probabilities go back to their places."""
    if E is W or (ch >= 0).all(): return E.eb(m, ch, net, use, start)
    o = together(ch); f = lambda x: np.take_along_axis(x, o, 1); X, mu, sd, lp, r = E.eb(m, np.maximum(f(ch), 0), f(net), f(use), start); out = np.zeros(lp.shape); np.put_along_axis(out, o, lp, 1); return X, mu, sd, out * (ch >= 0), r
def fit(ch, net, on, models, which=range(1, 12)):
    """{model: (held-out log-probability of every choice, forward log-probability, numbers of fold 1)}. on: 1 where there is a choice."""
    F = folds(ch.shape[1]); out = {}; keep = {}
    for m in models:
        E = engine(m); parts = m.split("+"); small = None if m == "nova" else "+".join(parts[:-1]) or "nova"; held, fwd, X1 = np.zeros(ch.shape), np.zeros(ch.shape), None
        for f in which:
            start = keep.get((small, f)); X, mu, sd, lp, _ = eb(E, m, ch, net, on * ~F[f - 1], start); keep[m, f] = (X, mu, sd); part = lp * on * F[f - 1]; held, fwd = (held, part) if f == 11 else (held + part, fwd); X1 = X if f == 1 else X1
        out[m] = (held, fwd, X1)
    return out
def fold_job(a):
    f, models, (ch, net, on) = a; return f, fit(ch, net, on, models, [f])
def fit_all(ch, net, on, models, cores):
    with mp.get_context("spawn").Pool(min(11, cores)) as P: got = dict(P.imap_unordered(fold_job, [(f, models, (ch, net, on)) for f in range(1, 12)]))
    return {m: (sum(got[f][m][0] for f in range(1, 11)), got[11][m][1], got[1][m][2]) for m in models}
def z_of(d): return d.sum() / (d.std(ddof=1) * np.sqrt(len(d)))
def steps_hold(z):
    """Fixed order: a step counts only if it and every step before it hold."""
    ok, on = {}, True
    for m, base in STEPS: on = on and z[m] > Z95; ok[m] = on
    return ok

# ------------------------------------------------------------------ playing
def natural(model, X): _, names, lo, hi, _ = engine(model).spec(model); return dict(zip(names, (lo + (hi - lo) / (1 + np.exp(-X))).T))
def play(p, T, cards, rng, missed=0., fade=False):
    """Players of NOVA, with momentum (bm), route (bT) and two-step route (bW) if p has them; plain numpy. Returns choices, net outcomes and the log-probability of each choice.
    missed: the share of trials on which they make no choice (-1); fade: what they know fades on such a trial too, as on any other (against the rule of the model that is fitted)."""
    if missed: return play_missed(p, T, cards, rng, missed, fade)
    n = len(p["Arew"]); r = np.arange(n); K = 3 ** p["Kprime"] - 1; bm, tau = p.get("bm", np.zeros(n)), p.get("tau", np.zeros(n)); Ev, EF, PS, last, S = np.repeat(p["Q0"][:, None], 4, 1), np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4)), np.zeros(n); ch, net, lp = np.zeros((n, T), int), np.zeros((n, T)), np.zeros((n, T)); o = np.zeros(n); bT, tT, bW = p.get("bT", o), p.get("tT", o), p.get("bW", o); M, M2, one = np.zeros((n, 4, 4)), np.zeros((n, 4, 4, 4)), np.eye(4)
    for t in range(T):
        V = Ev + p["betaF"][:, None] * EF + p["betaP"][:, None] * PS + (bm * S)[:, None] * last + (bT[:, None] * M[r, ch[:, t - 1]] if t else 0) + (bW[:, None] * M2[r, ch[:, t - 2], ch[:, t - 1]] if t > 1 else 0); q = np.exp(V - V.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); j = np.minimum((q.cumsum(1) > rng.random((n, 1))).argmax(1), 3); y = np.array([cards[k][rng.integers(len(cards[k]))] for k in j]); ch[:, t], net[:, t], lp[:, t] = j, y, np.log(q[r, j])
        if t: i = ch[:, t - 1]; w = i != j; M[r[w], i[w]] += tT[w, None] * (one[j[w]] - M[r[w], i[w]])
        if t > 1: h = ch[:, t - 2]; M2[r, h, i] += TRACE * (one[j] - M2[r, h, i])
        x = y / 100; sg = np.sign(x); u = sg * np.where(x == 0, 1, np.abs(x)) ** p["alpha"]; A, B = np.where(x < 0, p["Apun"], p["Arew"]), np.where(x < 0, p["Arew"], p["Apun"]); e, f = Ev[r, j], EF[r, j]; Ev = Ev * p["D"][:, None]; EF = EF + B[:, None] * (-sg[:, None] / 3 - EF); Ev[r, j], EF[r, j] = e + A * (u - e), f + A * (sg - f); PS[r, j] = 1; PS /= (1 + K)[:, None]; S = S + tau * (last[r, j] - S); last[:] = 0; last[r, j] = 1
    return ch, net, lp
def play_missed(p, T, cards, rng, missed, fade):
    """The same players one trial at a time, written the slow way, with trials on which nothing is chosen."""
    n = len(p["Arew"]); ch, net, lp = np.full((n, T), -1), np.zeros((n, T)), np.zeros((n, T)); q = {k: p.get(k, np.zeros(n)) for k in ("bm", "tau", "bT", "tT", "bW")}
    for i in range(n):
        Ev, EF, PS, S, M, M2, last, prev = np.full(4, p["Q0"][i]), np.zeros(4), np.zeros(4), 0., np.zeros((4, 4)), np.zeros((4, 4, 4)), None, None; K, D = 3 ** p["Kprime"][i] - 1, p["D"][i]
        for t in range(T):
            if rng.random() < missed:
                last = prev = None
                if fade: Ev, PS = Ev * D, PS / (1 + K)
                continue
            V = Ev + p["betaF"][i] * EF + p["betaP"][i] * PS
            if last is not None: V = V + q["bT"][i] * M[last]; V[last] += q["bm"][i] * S
            if prev is not None: V = V + q["bW"][i] * M2[prev, last]
            e = np.exp(V - V.max()); e /= e.sum(); j = min(int((e.cumsum() > rng.random()).argmax()), 3); y = cards[j][rng.integers(len(cards[j]))]; ch[i, t], net[i, t], lp[i, t] = j, y, np.log(e[j]); one = np.eye(4)[j]
            if last is not None: S += q["tau"][i] * ((j == last) - S)
            if last is not None and j != last: M[last] += q["tT"][i] * (one - M[last])
            if prev is not None: M2[prev, last] += TRACE * (one - M2[prev, last])
            sg = np.sign(y); u = sg * (abs(y / 100) if y else 1.) ** p["alpha"][i]; A, B = (p["Apun"][i], p["Arew"][i]) if y < 0 else (p["Arew"][i], p["Apun"][i]); old = Ev[j], EF[j]; Ev = Ev * D; EF = EF + B * (-sg / 3 - EF); Ev[j], EF[j] = old[0] + A * (u - old[0]), old[1] + A * (sg - old[1]); PS[j] = 1.; PS = PS / (1 + K); prev, last = last, j
    return ch, net, lp
def waves(ch, on, lags=(1, 2, 3, 5, 10)):
    st = (ch[:, 1:] == ch[:, :-1]) * 1.; w = on[:, 1:] * on[:, :-1] * 1.; m = (st * w).sum(1) / w.sum(1); r = (st - m[:, None]) * w; return [m.mean()] + [(r[:, k:] * r[:, :-k]).mean() / (r ** 2).mean() for k in lags]
def again(ch, on):
    """Share of the switches away from a deck that was left before that go where the last one went."""
    n, T = ch.shape; to = np.full((n, 4), -1); r = np.arange(n); a = b = 0
    for t in range(1, T): i, j = ch[:, t - 1], ch[:, t]; w = (i != j) & (on[:, t] > 0) & (on[:, t - 1] > 0); k = to[r, i]; q = w & (k >= 0); a += (j[q] == k[q]).sum(); b += q.sum(); to[r[w], i[w]] = j[w]
    return a / b
def report(ch, net, on, R, say, cards, title):
    T = ch.shape[1]; half = np.arange(T) < T // 2; z = {}; head = f"{'held out':>10s}{'z':>7s}{'better for':>12s}{'per choice':>12s}{'first half':>12s}{'second half':>13s}{'forward':>10s}{'z':>7s}"
    def row(m, base): d = R[m][0] - R[base][0]; e = (R[m][1] - R[base][1]).sum(1); v = z_of(d.sum(1)); say(f"  {NAMES[m]:34s}{d.sum():+10.1f}{v:7.2f}{np.mean(d.sum(1) > 0):12.0%}{d.sum() / on[:, 1:].sum():+12.4f}{d[:, half].sum():+12.1f}{d[:, ~half].sum():+13.1f}{e.sum():+10.1f}{z_of(e):7.2f}"); return v
    say(f"\n{title}: {len(ch)} people, {int(on.sum())} choices\n  {'H7, each against the line above it':34s}{head}"); z = {m: row(m, b) for m, b in STEPS}; say(f"  {'Described, against NOVA':34s}{head}"); [row(m, "nova") for m in [x for x in R if x not in ("nova", "momentum")]]
    say(f"  NOVA itself: {R['nova'][0].sum():.1f}; mean chance of the choice made: " + ", ".join(f"{NAMES[m].strip(' +')} {np.exp(R[m][0].sum(1) / np.maximum(on[:, 1:].sum(1), 1)).mean():.4f}" for m in R)); say("\n  Do stays cluster in time? Share of stays, then the link with staying 1, 2, 3, 5 and 10 choices ago. Last: how many switches repeat the last route from that deck"); show = lambda v, a: f"{v[0]:7.3f}   " + " ".join(f"{x:6.3f}" for x in v[1:]) + f"{a:10.3f}"; say(f"  {'people':34s}{show(waves(ch, on), again(ch, on))}")
    for m in ["nova"] + [m for m, _ in STEPS]: p = natural(m, R[m][2]); C = [play(p, T, cards, np.random.default_rng([103, s]))[0] for s in range(10)]; say(f"  {NAMES[m]:34s}{show(np.mean([waves(c, on) for c in C], 0), np.mean([again(c, on) for c in C]))}")
    m = STEPS[-1][0]; p = natural(m, R[m][2]); say("\n  The new numbers in these people, middle (10% to 90%): " + ", ".join(f"{k} {np.median(p[k]):.2f} ({np.quantile(p[k], .1):.2f} to {np.quantile(p[k], .9):.2f})" for k in ("bm", "tau", "bT", "tT", "bW"))); return z

# ------------------------------------------------------------------ the blind data
def unit(win, loss):
    common = {round(float(v), 2) for v, _ in collections.Counter(win[win > 0].tolist()).most_common(2)}
    if common == {50., 100.}: return 1., "the original amounts, divided by 100"
    x = np.concatenate([(lambda q: q[1][:, :99].ravel())(G.people(d)) for d in ("replication438", "horstmann")]); k = np.sqrt((x ** 2).mean()) / np.sqrt(((win - loss) ** 2).mean()); return float(k), f"other amounts than in the original game; net outcomes multiplied by {k:.4g} to have the typical size of the disclosed samples, then divided by 100"
def blind(path):
    X = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f): X.setdefault(r["subj"], []).append([float(r[k]) if r[k] not in ("", "NA", "NaN") else np.nan for k in ("trial", "choice", "win", "loss")])
    A = [np.array(sorted(X[k])) for k in sorted(X)]; assert all((np.diff(a[:, 0]) == 1).all() for a in A), "trials are missing or doubled"; ok = [np.isfinite(a[:, 1:]).all(1) for a in A]; keep = [i for i in range(len(A)) if ok[i].mean() >= .8]; T = max(len(A[i]) for i in keep)
    ch, win, loss, on = np.full((len(keep), T), -1), np.zeros((len(keep), T)), np.zeros((len(keep), T)), np.zeros((len(keep), T))          # a missed choice stays in its place: -1
    for i, k in enumerate(keep): a, w = A[k][ok[k]], np.flatnonzero(ok[k]); assert np.isin(a[:, 1], (1, 2, 3, 4)).all(), "a choice that is not 1 to 4"; ch[i, w], win[i, w], loss[i, w], on[i, w] = a[:, 1] - 1, np.abs(a[:, 2]), np.abs(a[:, 3]), 1
    k, how = unit(win[on > 0], loss[on > 0]); return ch, (win - loss) * k, on, f"{len(X)} people in the file, {len(X) - len(keep)} left out (fewer than 80% valid choices), up to {T} trials each, {int((on == 0).sum())} without a choice; {how}"

# ------------------------------------------------------------------ the rehearsal
CHAIN = ["nova"] + [m for m, _ in STEPS]; GAPS = [("nova", False), ("nova", True), ("momentum+route", False)]          # players who miss 10% of their choices: does the test still see what is there, and nothing else?
def numbers(truth):
    """The numbers that people of the replication sample had: fold 1 of script 104's fits; for the two-step route, one more fit here."""
    f = os.path.join(DRAWS, "igt", "replication438", f"{truth}_1.pkl")
    if os.path.exists(f): return pickle.load(open(f, "rb"))["X"]
    o = os.path.join(RES, "h7_two_step_numbers.pkl")
    if not os.path.exists(o): s = pickle.load(open(os.path.join(DRAWS, "igt", "replication438", f"{STEPS[1][0]}_1.pkl"), "rb")); ch, net, known = G.people("replication438"); X = W.eb(truth, ch, net, known * ~G.folds()[0], (s["X"], s["mu"], s["sd"]))[0]; pickle.dump(X, open(o, "wb"))
    return pickle.load(open(o, "rb"))
def world(a):
    truth, seed, n, T, missed, fade = a; rng = np.random.default_rng([103, seed, CHAIN.index(truth)] + ([1 + fade] if missed else [])); ch0, net0, _ = G.people("replication438"); cards = [net0[:, :99][ch0[:, :99] == k] for k in range(4)]; X = numbers(truth); p = natural(truth, X[rng.choice(len(X), n, replace=False)]); ch, net, lp = play(p, T, cards, rng, missed, fade); R = fit(ch, net, (ch >= 0) * 1., CHAIN, range(1, 11)); return (truth, missed, fade), {m: z_of((R[m][0] - R[b][0]).sum(1)) for m, b in STEPS}, {m: (R[m][0] - R[b][0]).sum() for m, b in STEPS}
def rehearse(say, cores, worlds=30, n=59, T=200):
    say(f"Rehearsal of H7: {worlds} made-up samples of {n} people and {T} choices of each kind. The players have the numbers that people of the replication sample had (script 104), and get cards that this sample saw."); good = True
    for m in CHAIN:          # the plain player and the fitted model must be the same rule
        X = numbers(m)[:20]; ch, net, lp = play(natural(m, X), T, [np.array([100., -150, -250]), np.array([100., -1150]), np.array([50., 0.]), np.array([50., -200])], np.random.default_rng(1)); parts, names, lo, hi, _ = W.spec(m); d = np.abs(np.array(jax.vmap(lp_of(parts, names, lo, hi))(X, ch, net)) - lp).max(); good &= bool(d < 1e-8); say(f"  {'PASS' if d < 1e-8 else 'FAIL'}  {NAMES[m].strip(' +')}: the player and the fitted model give the same chances (difference {d:.0e})")
        ch, net, lp = play(natural(m, X), 60, [np.array([100., -150, -250]), np.array([100., -1150]), np.array([50., 0.]), np.array([50., -200])], np.random.default_rng(2), .1); d = np.abs(np.array(jax.vmap(lp_of(parts, names, lo, hi))(X, ch, net)) - lp).max(); good &= bool(d < 1e-8); say(f"  {'PASS' if d < 1e-8 else 'FAIL'}      and with {np.mean(ch < 0):.0%} of the choices missed (difference {d:.0e})")
    with mp.get_context("spawn").Pool(cores) as P:
        got = []
        for i, r in enumerate(P.imap_unordered(world, [w for s in range(worlds) for w in [(t, s, n, T, 0., False) for t in CHAIN] + [(t, s, n, T, .1, f) for t, f in GAPS]]), 1): got.append(r); print(f"  {i}/{(len(CHAIN) + len(GAPS)) * worlds}", flush=True)
    say(f"\n  {'the players have':30s}" + "".join(f"{NAMES[m].strip(' +') + ' holds':>34s}" for m, _ in STEPS) + "      middle gain of each step")
    for k, t in enumerate(CHAIN):
        q = [r for r in got if r[0] == (t, 0., False)]; ok = [steps_hold(r[1]) for r in q]; sh = [np.mean([o[m] for o in ok]) for m, _ in STEPS]; say(f"  {NAMES[t].strip(' +'):30s}" + "".join(f"{x:34.0%}" for x in sh) + "      " + ", ".join(f"{np.median([r[2][m] for r in q]):+.0f}" for m, _ in STEPS))
        if k < 3: good &= bool(sh[k] <= .1)          # the first piece that these players do not have must not be found
        if 0 < k < 3: good &= bool(sh[k - 1] >= .8)          # the pieces that they have must be found; for the two-step route the chance is reported, not judged
    say("  With 10% of the choices missed")
    for t, f in GAPS:
        q = [r for r in got if r[0] == (t, .1, f)]; ok = [steps_hold(r[1]) for r in q]; sh = [np.mean([o[m] for o in ok]) for m, _ in STEPS]; k = CHAIN.index(t); good &= bool(sh[k] <= .1 and (k == 0 or sh[k - 1] >= .8))
        say(f"  {NAMES[t].strip(' +') + (', fading in the gaps' if f else ''):30s}" + "".join(f"{x:34.0%}" for x in sh) + "      " + ", ".join(f"{np.median([r[2][m] for r in q]):+.0f}" for m, _ in STEPS))
    say("  Judged: no more than 10% false alarms for the first piece that the players lack, and at least 80% found for momentum and for routes. The chance to find the two-step route is only reported"); say("\n" + ("THE REHEARSAL PASSED" if good else "THE REHEARSAL FAILED")); return good

def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; os.makedirs(RES, exist_ok=True); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); write = lambda f: (open(os.path.join(RES, f), "w").write("\n".join(S) + "\n"), print("-> output/p4/score/" + f)); cores = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); say(f"Paper 4, H7: new pieces in NOVA, blind IGT data, {time.strftime('%Y-%m-%d %H:%M')}")
    if what == "rehearse":
        if not os.path.exists(os.path.join(DRAWS, "igt", "replication438", "momentum+route_1.pkl")): sys.exit("Run script 104 igt first (job 18).")
        ok = rehearse(say, cores, int(os.environ.get("P4_WORLDS", 30))); write("h7_rehearsal.txt"); sys.exit(not ok)
    if what != "score": sys.exit("Say rehearse or score.")
    url = next((a for a in sys.argv[2:] if re.search(r"osf\.io/[a-z0-9]{5}", a.lower())), None); path = os.path.join(ROOT, "data-raw", "p4_blind.csv")
    if "--registered" not in sys.argv or not url: sys.exit("The blind data are read only after the registration: add --registered https://osf.io/XXXXX")
    if os.path.exists(os.path.join(RES, "4_h7.txt")): sys.exit("output/p4/score/4_h7.txt exists. Every step is scored once.")
    missing = [f for f in ("1_test_people.txt", "1b_check_task.txt", "2_igt.txt", "3_h8.txt") if not os.path.exists(os.path.join(RES, f))]
    if missing: sys.exit("The blind data come last. Still to do: " + ", ".join(missing))
    import p4_guard; p4_guard.check()          # the scripts are the registered ones
    ch, net, on, note = blind(path); say(f"Registered: {url}\n{note}"); cards = [net[(on > 0) & (ch == k)] for k in range(4)]; R = fit_all(ch, net, on, CHAIN + BESIDE, cores); z = report(ch, net, on, R, say, cards, "The blind sample"); ok = steps_hold(z); say("\nH7: " + "; ".join(f"{NAMES[m].strip(' +')} {'holds' if ok[m] else 'does not hold' if z[m] <= Z95 else 'does not count, because a step before it failed'} (z = {z[m]:.2f})" for m, _ in STEPS)); write("4_h7.txt")
if __name__ == "__main__": main()
