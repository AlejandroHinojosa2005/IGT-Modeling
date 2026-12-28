#!/usr/bin/env python3
"""Paper 4, exploration: what does NOVA still miss? One last search for parts, with Minitaur as the map. Written December 27, 2026, before it was run.

Minitaur predicts IGT players far better than NOVA, and it does not remember the players it was trained on (script 89). So where it is right and NOVA + momentum + routes is wrong, people do something
that NOVA cannot do. The blind IGT data can be used once, so this is the time to look. On the 600 disclosed players only (transcripts with new letters; the original ones for the 40 players that are not
in Psych-101):
  map     where Minitaur is better, per choice: staying and leaving, after a loss and after a gain, by quarter of the session, by the length of the run
  search  about 45 simple facts about the past, each a number for every deck (below). A choice rule = NOVA's own chances + weights x facts, fitted to MINITAUR'S four chances (not to people), so that
          the luck of a single choice does not matter. Facts are added one at a time, the best first, judged on people left out of the fit (five folds)
  test    the best three facts become parts of NOVA with one weight for each person, fitted to people's choices as in script 99: held out and forward, in both samples. Minitaur is not used here
The stop rule, set before the run: a fact becomes a third candidate for H7 only if it beats NOVA + momentum + routes in both samples, held out and forward, with z > 1.645 four times. If none does, the
search for parts is over.

  ~/.venvs/p4/bin/python scripts/105_p4_minitaur_map.py check      # do the facts say what they should? (made-up choices)
  ~/.venvs/p4/bin/python scripts/105_p4_minitaur_map.py            # everything. Needs the result of script 104 igt
Reads centaur/minitaur8b_*.csv and the result files of paper 3 (not data-raw). Writes output/p4/minitaur_map/. P4_MAP_OUT and P4_ROUTE_OUT set other folders.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import csv, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.environ.get("P4_MAP_OUT", os.path.join(ROOT, "output", "p4", "minitaur_map")); BASE = "momentum+route"; SETS = ("replication438", "horstmann")
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
R = load("p4routes", "104_p4_routes.py"); N = R.N; jax, jnp = R.jax, R.jnp; TRACE = .3

# ------------------------------------------------------------------ facts about the past: people x trials x 4 decks
FACTS = {
    "2 ago": "the deck chosen two choices ago", "3 ago": "three choices ago", "4 ago": "four choices ago", "never": "never tried", "gap": "log of the choices since it was last tried", "count": "share of all past choices", "count 10": "share of the last ten choices",
    "last sign": "was its last card a net gain (1) or loss (-1)?", "last size": "size of its last card, square root", "last two": "its last two cards together, square root", "mean": "mean of all its cards", "sum": "sum of all its cards", "worst": "its worst card, square root", "best": "its best card, square root",
    "loss share": "share of its cards that were losses", "since loss": "log of the cards since its last loss", "loss due": "cards since its last loss against its usual distance between losses: is a loss due?", "big loss now": "its last card lost 1,000 or more", "big loss ever": "it once lost 1,000 or more", "big loss fades": "the same, fading over ten choices",
    "last deck": "the deck just chosen", "last deck lost": "the deck just chosen, if it lost", "last deck lost big": "the deck just chosen, if it lost 1,000 or more", "run": "the deck just chosen, x log of the run", "win streak": "the deck just chosen, x log of the wins in a row there", "after losses I stay": "the deck just chosen, after a loss, x how often the person stayed after losses lately", "after wins I stay": "the same after gains",
    "route after a loss": "where the person went the last times from this deck after a loss there (counts only after a loss)", "route after a gain": "the same after a gain", "two-step route": "what followed the last times after these two decks in this order", "longest match": "what followed the last time that the latest choices (three or more) came in this order",
    "right": "the deck to the right of the last one", "left": "the deck to the left", "same step": "the same step as at the last switch", "opposite step": "back over the step of the last switch",
    "deck left last": "the deck that was left last", "deck left after a loss": "the same, if it was left after a loss", "late x mean": "mean of its cards, x time", "late x count": "share of past choices, x time", "late x last deck": "the deck just chosen, x time", "late x loss share": "share of losses, x time", "rank": "is it the best deck so far by mean?", "worst rank": "is it the worst deck so far by mean?", "losing overall": "the deck just chosen, if the total so far is below zero", "tired": "the deck just chosen, x its share of the last ten choices"}
def facts(ch, net):
    n, T = ch.shape; r = np.arange(n); X = {k: np.zeros((n, T, 4)) for k in FACTS}; one = np.eye(4); x = net / 100; rt = lambda v: np.sign(v) * np.sqrt(np.abs(v)); Z = lambda *s: np.zeros((n, *s))
    cnt, tot, last_at, sign, prev_card, card, worst, best, losses, since, big, bigf, run, wins, lt, wt, order, left_, left_loss, total = Z(4), Z(4), Z(4), Z(4), Z(4), Z(4), Z(4), Z(4), Z(4), Z(4), Z(4), Z(4), Z(), Z(), Z() + .5, Z() + .5, Z(4, 4), Z(4), Z(4), Z(); ml, mg, m2 = Z(4, 4), Z(4, 4), Z(4, 4, 4); step = np.zeros(n, int)
    for t in range(T):
        if t:
            j = ch[:, t - 1]; L = one[j]; lost = x[:, t - 1] < 0; late = t / 100; c = np.maximum(cnt, 1); mean = tot / c; seen = cnt > 0; a = lambda k, v: X[k].__setitem__((slice(None), t), v)
            for k, b in (("2 ago", 2), ("3 ago", 3), ("4 ago", 4)):
                if t >= b: a(k, one[ch[:, t - b]])
            ten = one[ch[:, max(0, t - 10):t]].mean(1); a("never", ~seen); a("gap", np.where(seen, np.log1p(t - last_at), np.log1p(t))); a("count", cnt / t); a("count 10", ten); a("last sign", sign); a("last size", rt(card)); a("last two", rt(card + prev_card)); a("mean", mean); a("sum", tot / 10); a("worst", rt(worst)); a("best", rt(best)); a("loss share", losses / c)
            a("since loss", np.where(losses > 0, np.log1p(since), 0)); a("loss due", np.where(losses > 0, np.log((since + 1) / (c / np.maximum(losses, 1))), 0)); a("big loss now", card <= -9.99); a("big loss ever", big); a("big loss fades", bigf); a("last deck", L); a("last deck lost", L * lost[:, None]); a("last deck lost big", L * (x[:, t - 1] <= -9.99)[:, None]); a("run", L * np.log(run)[:, None]); a("win streak", L * np.log1p(wins)[:, None])
            a("after losses I stay", L * (lost * (lt - .5))[:, None]); a("after wins I stay", L * (~lost * (wt - .5))[:, None]); a("route after a loss", ml[r, j] * lost[:, None]); a("route after a gain", mg[r, j] * ~lost[:, None])
            if t > 1: a("two-step route", m2[r, ch[:, t - 2], j])
            if t > 3:
                for i in range(n):
                    h = ch[i, :t]; bl, bk = 2, -1
                    for e in range(t - 2, 1, -1):          # e: last place of an earlier copy of the latest choices
                        k = 0
                        while k < 12 and e - k >= 0 and h[e - k] == h[t - 1 - k]: k += 1
                        if k > bl: bl, bk = k, h[e + 1]
                    if bk >= 0: X["longest match"][i, t, bk] = 1
            a("right", np.where(j[:, None] < 3, one[np.minimum(j + 1, 3)], 0)); a("left", np.where(j[:, None] > 0, one[np.maximum(j - 1, 0)], 0)); s = step != 0; a("same step", one[(j + step) % 4] * s[:, None]); a("opposite step", one[(j - step) % 4] * s[:, None]); a("deck left last", left_); a("deck left after a loss", left_loss)
            a("late x mean", mean * late); a("late x count", cnt / t * late); a("late x last deck", L * late); a("late x loss share", losses / c * late); m_ = np.where(seen, mean, -np.inf); a("rank", (m_ == m_.max(1, keepdims=True)) & seen); m_ = np.where(seen, mean, np.inf); a("worst rank", (m_ == m_.min(1, keepdims=True)) & seen & (seen.sum(1, keepdims=True) > 1)); a("losing overall", L * (total < 0)[:, None]); a("tired", L * ten)
        k = ch[:, t]; v = x[:, t]; me = one[k]; neg = v < 0
        if t:
            j = ch[:, t - 1]; stay = k == j; lost = x[:, t - 1] < 0; lt = np.where(lost, lt + TRACE * (stay - lt), lt); wt = np.where(~lost, wt + TRACE * (stay - wt), wt)
            for M, w in ((ml, lost), (mg, ~lost)): M[r[w], j[w]] += TRACE * (me[w] - M[r[w], j[w]])
            if t > 1: M = m2; i = ch[:, t - 2]; M[r, i, j] += TRACE * (me - M[r, i, j])
            left_ = np.where(stay[:, None], left_, one[j]); left_loss = np.where(stay[:, None], left_loss, one[j] * lost[:, None]); step = np.where(stay, step, (k - j) % 4); run = np.where(stay, run + 1, 1)
        else: run[:] = 1
        wins = np.where(neg, 0, np.where(t and (ch[:, t - 1] == k), wins + 1, 1)); cnt = cnt + me; tot = tot + me * v[:, None]; total = total + v; prev_card = np.where(me > 0, card, prev_card); card = np.where(me > 0, v[:, None], card); sign = np.where(me > 0, np.sign(v)[:, None], sign); worst = np.where(me > 0, np.minimum(worst, v[:, None]), worst); best = np.where(me > 0, np.maximum(best, v[:, None]), best); losses = losses + me * neg[:, None]; since = np.where(me > 0, np.where(neg[:, None], 0, since + 1), since); last_at = np.where(me > 0, t, last_at); big = np.maximum(big, me * (v <= -9.99)[:, None]); bigf = np.where(me * (v <= -9.99)[:, None] > 0, 1, bigf * np.exp(-.1))
    return X
def check():
    ch = np.array([[0, 1, 2, 0, 1, 2, 0, 0]]); net = np.array([[100., -150, 50, 100, 100, -200, -1150, 100]]); X = facts(ch, net); g = lambda k, t: X[k][0, t].round(3).tolist(); ok = True
    for k, t, want in (("2 ago", 3, [0, 1, 0, 0]), ("never", 2, [0, 0, 1, 1]), ("last sign", 3, [1, -1, 1, 0]), ("last deck lost", 2, [0, 1, 0, 0]), ("same step", 4, [0, 0, 1, 0]), ("opposite step", 2, [1, 0, 0, 0]), ("two-step route", 5, [0, 0, TRACE, 0]), ("longest match", 6, [1, 0, 0, 0]), ("deck left last", 3, [0, 1, 0, 0]), ("big loss now", 7, [1, 0, 0, 0]), ("loss share", 5, [0, .5, 0, 0]), ("right", 2, [0, 0, 1, 0]), ("left", 1, [0, 0, 0, 0]), ("route after a loss", 5, [0, 0, 0, 0]), ("route after a gain", 3, [0, 0, 0, 0]), ("worst", 3, [0, -1.225, 0, 0]), ("run", 7, [0, 0, 0, 0]), ("since loss", 4, [0, 0, 0, 0]), ("since loss", 5, [0, .693, 0, 0])):
        got = g(k, t); good = np.allclose(got, want, atol=2e-3); ok &= good; print(f"{'PASS' if good else 'FAIL'}  {k}, before choice {t + 1}: {got}" + ("" if good else f", expected {want}"))
    v = facts(np.array([[1, 2, 1, 0]]), np.array([[-100., 50, -100, 0]])); good = np.allclose(v["route after a loss"][0, 3], [0, 0, TRACE, 0]) and not v["route after a gain"][0, 3].any(); ok &= good; print(f"{'PASS' if good else 'FAIL'}  route after a loss: from deck B after a loss the player went to C the last time")
    a = facts(ch, net); b = facts(np.c_[ch[:, :5], [[3, 3, 3]]], np.c_[net[:, :5], [[-9., 9, 9]]]); same = all(np.array_equal(a[k][:, :6], b[k][:, :6]) for k in FACTS); ok &= same; print(f"{'PASS' if same else 'FAIL'}  no fact knows anything about the choice it is used for, or later ones"); print("ALL CHECKS PASSED" if ok else "SOMETHING FAILED"); return ok

# ------------------------------------------------------------------ Minitaur beside NOVA
def together():
    """All disclosed players: choices, net outcomes, known, NOVA's held-out chances, Minitaur's chances, Minitaur's log-probability of the choice."""
    H = load("p4h8", "102_p4_h8.py"); A = H.minitaur(os.path.join(ROOT, "centaur", "minitaur8b_memory.csv"), "new letters"); B = H.minitaur(os.path.join(ROOT, "centaur", "minitaur8b_scores.csv")); T = {**B, **A}; parts = []
    for d in SETS:
        N.lp_of = R.lp_of; ch, net, known, P = R.chances(d, BASE); at = {}
        for k, v in sorted(T.items()): at.setdefault(tuple(v[0][:99]), []).append(v[1])
        have = [i for i in range(len(ch)) if at.get(tuple(ch[i, :99]))]; parts.append((ch[have], net[have], known[have], P[have], np.array([at[tuple(ch[i, :99])].pop(0) for i in have]), np.full(len(have), d)))
    return [np.concatenate([p[i] for p in parts]) for i in range(6)]
def the_map(D, say):
    ch, net, known, P, Q, who = D; w = known.copy(); w[:, 0] = 0; g = lambda A: np.log(np.maximum(np.take_along_axis(A, ch[..., None], -1)[..., 0], 1e-6)); a, b = g(P), g(Q); n, T = ch.shape; prev = np.c_[np.full(n, -1), ch[:, :-1]]; stay = ch == prev; lost = np.c_[np.zeros(n, bool), net[:, :-1] < 0]; run = np.ones((n, T), int)
    for t in range(1, T): run[:, t] = np.where(stay[:, t], run[:, t - 1] + 1, 1)
    before = np.c_[np.ones(n, int), run[:, :-1]]; q = np.broadcast_to(np.arange(T) // 25, (n, T)); say(f"{n} players. Log-probability per choice: NOVA + {BASE.replace('+', ' + ')} {(a * w).sum() / w.sum():.4f} (held out), Minitaur {(b * w).sum() / w.sum():.4f}\n\nWhere is Minitaur better? Gain per choice, and the share of its whole gain")
    all_ = ((b - a) * w).sum(); row = lambda name, m: say(f"  {name:32s}{(m * w).sum() / w.sum():8.0%} of choices{((b - a) * w * m).sum() / (w * m).sum():+9.3f}{((b - a) * w * m).sum() / all_:9.0%}")
    for name, m in (("stays after a gain", stay & ~lost), ("stays after a loss", stay & lost), ("leaves after a gain", ~stay & ~lost), ("leaves after a loss", ~stay & lost), *[(f"quarter {k + 1} of the session", q == k) for k in range(4)], *[(f"after a run of {x} to {y}", (before >= x) & (before <= y)) for x, y in ((1, 1), (2, 3), (4, 9), (10, 99))]): row(name, m * 1.)
    pst = lambda A: np.take_along_axis(A, np.maximum(prev, 0)[..., None], -1)[..., 0]; sw = w * ~stay; c = lambda A: (np.log(np.maximum(np.take_along_axis(A, ch[..., None], -1)[..., 0] / np.maximum(1 - pst(A), 1e-6), 1e-6)) * sw).sum() / sw.sum(); s = lambda A: ((np.where(stay, np.log(np.maximum(pst(A), 1e-6)), np.log(np.maximum(1 - pst(A), 1e-6)))) * w).sum() / w.sum(); say(f"  Stay or leave? NOVA {s(P):.4f}, Minitaur {s(Q):.4f} per choice.  Where to, when leaving? NOVA {c(P):.4f}, Minitaur {c(Q):.4f} per switch")

# ------------------------------------------------------------------ the search
def fit_soft(O, X, Q, w, ridge=1e-3, steps=25):
    """Weights of the choice rule: log chances O x first weight + facts X (cases x 4 x k), fitted to the chances Q. Newton; the problem has one best answer."""
    A = np.concatenate([O[..., None], X], -1); b = np.zeros(A.shape[-1]); b[0] = 1; n = w.sum()
    for _ in range(steps):
        z = A @ b; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); m = np.einsum("ij,ijk->ik", p, A); g = np.einsum("i,ij,ijk->k", w, Q - p, A) / n - ridge * (b - np.eye(len(b))[0]); H = np.einsum("i,ij,ijk,ijl->kl", w, p, A, A, optimize=True) / n - np.einsum("i,ik,il->kl", w, m, m) / n + ridge * np.eye(len(b)); d = np.linalg.solve(H, g); b = b + d * min(1, 5 / np.abs(d).max())
        if np.abs(d).max() < 1e-6: break
    return b
def logp(O, X, b): z = np.concatenate([O[..., None], X], -1) @ b; return z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)
_G = {}
def set_g(g): _G.update(g)
def one_set(names):
    """Judged on people left out: how close to Minitaur (minus cross-entropy), and the log-probability of people's choices; per choice."""
    g = _G; X = np.stack([g["X"][k] for k in names], -1) if names else np.zeros((*g["O"].shape, 0)); a = b = 0.
    for f in range(5): tr, te = g["fold"] != f, g["fold"] == f; w = fit_soft(g["O"][tr], X[tr], g["Q"][tr], g["w"][tr]); l = logp(g["O"][te], X[te], w); a += (g["w"][te][:, None] * g["Q"][te] * l).sum(); b += (g["w"][te] * l[np.arange(te.sum()), g["ch"][te]]).sum()
    return names, a / g["w"].sum(), b / g["w"].sum()
def search(D, say, most=10):
    ch, net, known, P, Q, who = D; n, T = ch.shape; X = facts(ch, net); keep = np.zeros((n, T), bool); keep[:, 1:] = True; k = lambda A: A[keep]; sd = {f: max(k(v).std(), 1e-9) for f, v in X.items()}; g = dict(O=np.log(np.maximum(k(P), 1e-9)), Q=k(Q), w=k(known).astype(float), ch=k(ch), X={f: (k(v) / sd[f]).astype(np.float32) for f, v in X.items()}, fold=k(np.broadcast_to(np.random.default_rng(105).permutation(n)[:, None] % 5, (n, T)))); w = g["w"]; q = np.maximum(g["Q"], 1e-9)
    ent = (w[:, None] * g["Q"] * np.log(q)).sum() / w.sum(); itself = (w * np.log(np.maximum(q[np.arange(len(q)), g["ch"]], 1e-6))).sum() / w.sum(); set_g(g); say(f"\nThe search: {len(FACTS)} facts, added one at a time, fitted to Minitaur's chances. Closeness to Minitaur: 0% = NOVA (with one weight on its chances), 100% = Minitaur itself"); have = []; path = []
    with mp.get_context("spawn").Pool(min(R.CORES, 12), initializer=set_g, initargs=(g,)) as pool:
        _, a0, b0 = one_set([]); say(f"  {'':26s}{'close to Minitaur':>18s}{'predicts people':>17s}   NOVA {b0:.4f}, Minitaur {itself:.4f}"); alone = {r[0][0]: r for r in pool.map(one_set, [[f] for f in FACTS], 1)}; say("  Each fact alone, the best ten: " + "; ".join(f"{f} {(r[1] - a0) / (ent - a0):.1%}" for f, r in sorted(alone.items(), key=lambda z: -z[1][1])[:10])); last = a0
        while len(have) < most:
            r = max(pool.map(one_set, [have + [f] for f in FACTS if f not in have], 1), key=lambda z: z[1])
            if (r[1] - last) / (ent - a0) < .003: break
            have, last = r[0], r[1]; b = fit_soft(g["O"], np.stack([g["X"][f] for f in have], -1), g["Q"], w); path.append(have[-1]); say(f"  + {have[-1]:24s}{(r[1] - a0) / (ent - a0):18.1%}{(r[2] - b0) / (itself - b0):17.1%}   weight {b[-1]:+.2f} per standard deviation: {FACTS[have[-1]]}")
        everything = one_set(list(FACTS)); say(f"  {'all facts together':26s}{(everything[1] - a0) / (ent - a0):18.1%}{(everything[2] - b0) / (itself - b0):17.1%}\n  What no fact reaches stays with Minitaur: either people differ in ways that NOVA's numbers do not hold, or it is something that is not on the list"); return path, sd

# ------------------------------------------------------------------ the test: facts as parts of NOVA
def lp_fact(parts, names, lo, hi):
    """Script 104's model; net is a pair: the net outcomes, and the facts (trials x 4 x facts). A part 'x0' adds a weight for fact 0."""
    ks = [int(p[1:]) for p in parts if p[0] == "x"]; rest = [p for p in parts if p[0] != "x"]; ix = {n: i for i, n in enumerate(names)}; lo_, hi_ = jnp.array(lo), jnp.array(hi); old = R.lp_of(rest, names, lo, hi); one = jnp.eye(4)
    if not ks: return lambda x, ch, net: old(x, ch, net[0])
    def f(x, ch, net):
        y, X = net; p = lo_ + (hi_ - lo_) * jax.nn.sigmoid(x); add = sum(p[ix[f"w{k}"]] * X[..., k] for k in ks); g = lambda n, d=0.: p[ix[n]] if n in ix else d; Ar, Ap, K, D = g("Arew"), g("Apun"), 3 ** g("Kprime") - 1, g("D")
        def step(s, a):
            Ev, EF, PS, last, S, M = s; j, v, ad = a; V = Ev + EF * g("betaF") + PS * g("betaP") + g("bm") * S * last + g("bT") * (last @ M) + ad; l = jax.nn.log_softmax(V)[j]; me = one[j]; xx = v / 100; sgn = jnp.sign(xx); size = jnp.where(xx == 0, 1., jnp.abs(xx)); u = sgn * size ** g("alpha"); lost = xx < 0; A, A2 = jnp.where(lost, Ap, Ar), jnp.where(lost, Ar, Ap); Ev = jnp.where(me > 0, Ev + A * (u - Ev), D * Ev); EF = jnp.where(me > 0, EF + A * (sgn - EF), EF + A2 * (-sgn / 3 - EF)); PS = jnp.where(me > 0, 1., PS) / (1 + K); left = (last.sum() > 0) & (last[j] < .5); M = jnp.where(left, M + g("tT") * last[:, None] * (me - M), M); return (Ev, EF, PS, me, S + g("tau") * (last[j] - S), M), l
        z = jnp.zeros(4); return jax.lax.scan(step, (g("Q0") + z, z, z, z, jnp.array(0.), jnp.zeros((4, 4))), (ch, y, add))[1]
    return f
def fact_job(a):
    data, names, k, f, sd = a; o = os.path.join(OUT, data, f"{'none' if k is None else names[k].replace(' ', '-')}_{f}.pkl")
    if os.path.exists(o): return
    N.PARTS.update({f"x{i}": ([f"w{i}"], [-6], [6], [0]) for i in range(len(names))}); N.lp_of = lp_fact; ch, net, known = N.people(data); X = facts(ch, net); F = np.stack([X[n] / sd[n] for n in names], -1); test = N.folds()[f - 1]; s = pickle.load(open(N.path(data, BASE, f), "rb")); start = (s["X"], s["mu"], s["sd"])
    Y, mu, sig, lp, _ = N.eb(BASE + (f"+x{k}" if k is not None else ""), ch, (net, F), known * ~test, start); os.makedirs(os.path.dirname(o), exist_ok=True); pickle.dump(dict(held=(lp * known * test).sum(1), mu=mu), open(o + ".tmp", "wb")); os.replace(o + ".tmp", o)
def test(path, sd, say):
    names = path[:3]; jobs = [(d, names, k, f, {n: sd[n] for n in names}) for d in SETS for k in range(len(names)) for f in range(1, 12)]; say(f"\nThe test: the best {len(names)} facts as parts of NOVA + momentum + routes, one weight for each person, fitted to people's choices. z must pass 1.645 four times")
    with mp.get_context("spawn").Pool(min(R.CORES, len(jobs))) as P: list(P.imap_unordered(fact_job, jobs))
    say(f"  {'':26s}" + "".join(f"{d + ', held out':>28s}{'forward':>18s}" for d in SETS)); won = []
    for k, n in enumerate(names):
        zs, txt = [], ""
        for d in SETS: q = [pickle.load(open(os.path.join(OUT, d, f"{n.replace(' ', '-')}_{f}.pkl"), "rb")) for f in range(1, 12)]; h = sum(x["held"] for x in q[:10]) - N.held(d, BASE); w = q[10]["held"] - N.forward(d, BASE); zs += [N.z_of(h), N.z_of(w)]; txt += f"{f'{h.sum():+.1f} (z {zs[-2]:.1f})':>28s}{f'{w.sum():+.1f} (z {zs[-1]:.1f})':>18s}"
        ok = min(zs) > 1.645; won += [n] * ok; say(f"  {n:26s}{txt}   {'WINS' if ok else 'no'}")
    say("\n" + (f"By the rule: {', '.join(won)} may join H7" if won else "By the rule: no fact wins four times. The search for parts is over")); return won
def main():
    if "check" in sys.argv: sys.exit(not check())
    os.makedirs(OUT, exist_ok=True); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4, exploration: what NOVA + momentum + routes still misses, with Minitaur as the map, {time.strftime('%Y-%m-%d %H:%M')}\n")
    if any(not os.path.exists(N.path(d, BASE, f)) for d in SETS for f in range(1, 12)): sys.exit("Run script 104 igt first.")
    keep = os.path.join(OUT, "search.pkl")          # a finished search is kept, so that a stopped run goes on with the test
    if os.path.exists(keep): path, sd, old = pickle.load(open(keep, "rb")); S[:] = old; print("\n".join(old), flush=True)
    else: D = together(); the_map(D, say); path, sd = search(D, say); pickle.dump((path, sd, list(S)), open(keep, "wb"))
    test(path, sd, say); open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(S) + "\n"); print("-> summary.txt in", os.path.relpath(OUT, ROOT))
if __name__ == "__main__": main()
