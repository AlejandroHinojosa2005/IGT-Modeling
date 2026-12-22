#!/usr/bin/env python3
"""New games (exploratory; simulated players only): do short games, each built to read one thing, tell us more about a
person than 200 trials of one gambling task? Written December 22, 2026, after scripts 72 and 74.

The games (every session is 200 picks among four decks)
  IGT, Soochow        the two benchmarks: one long game
  Fresh Decks         eight rounds of 25 picks, new decks each round (Soochow payoffs, deck order shuffled). Learning tells
                      most at its start, so this gives eight starts. Also with stakes that change: a round's money is
                      multiplied by 0.1, 0.3, 1 or 3
  Big or Small        eight rounds of 25 picks; in a round every deck is worth the same in the long run ($50 a card, or
                      -$50), but one pays a little every time and another a lot, rarely
  Autopilot           no money is shown. First the game says which deck to pick, and names one deck 7 times in 10; then the
                      person picks freely. The decks are equal, so a pull toward the named deck is habit. Two rounds of
                      50 + 50, or one of 100 + 100
  mixed sessions      Autopilot (50 + 50) and 100 picks of another game; and all three games

The method is script 74's: players from the group prior of NOVA + habit play; Bayes' rule by importance sampling reads each one
back; r and bits as there. New: kappa, from 0 to 1, is how much a pick made on instruction counts toward habit, next to a
free pick. Nobody knows it, so players have any value and the reader has to infer it with the rest.
Steps: explore (rank) -> confirm (new players) -> again (the same person plays twice: how alike are the two readings, if the
person has not changed?) -> kernel (players whose repetition comes from a choice kernel; the reader does not know)
-> class (how many students show the pull toward the named deck?).

What it cannot show: whether one person has the same habit, or the same alpha, in different games. That needs people.

Usage, from the project folder:
  ~/.venvs/datacheck/bin/python scripts/76_newgames.py quick     # about a minute; a test, saved apart
  ~/.venvs/datacheck/bin/python scripts/76_newgames.py           # the full run
Writes output/newgames/: summary.txt, games.csv, class.csv, players_<step>.csv.gz, run.json. A finished step is skipped when
the script is started again.
"""
import csv, ctypes, gzip, hashlib, json, multiprocessing as mp, os, platform, subprocess, sys, tempfile, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
T = 200; CP = [100, 200]; BINS = 20; EPS = 0.02
NAMES = ["Arew", "Apun", "Kprime", "betaF", "betaP", "alpha", "Q0", "D", "betaH", "kappa"]
# Group priors on the logit scale: mean over the ten folds of mu and sigma in output/pooled/cv/replication438/<file>_foldXX.rds
# (as in script 74). kappa: logistic(1.7 z), close to evenly spread from 0 to 1.
MODELS = {
 "NOVA + habit": dict(file="nova_habit", kernel=0, par=NAMES, lo=[.01, .01, 0, -10, -10, .01, -5, 0, -10, 0], hi=[1, 1, 5, 10, 10, 2, 5, 1, 10, 1],
    mu=[.0339, -.9369, -2.3461, .2298, -.0482, -1.2099, .9902, 3.326, .2717, 0], sd=[1.784, .9155, .7282, .287, .7424, .5367, 1.2379, 2.0329, .5005, 1.7]),
 "NOVA + habit, choice kernel": dict(file="nova_kernel", kernel=1, par=["Arew", "Apun", "betaF", "alpha", "Q0", "D", "betaH", "rho", "betaT", "kappa"],
    lo=[.01, .01, -10, .01, -5, 0, -10, 0, -10, 0], hi=[1, 1, 10, 2, 5, 1, 10, 1, 10, 1],
    mu=[.1215, -.6722, .1355, -1.283, 1.0384, 3.4713, .2758, .4365, .0081, 0], sd=[1.6967, .8327, .2572, .2703, 1.0431, 1.8173, .3783, 1.1902, .5274, 1.7])}
for m in MODELS.values():
    for k in ("lo", "hi", "mu", "sd"): m[k] = np.array(m[k], float)
MN = list(MODELS); MAIN = MN[0]
PAY = {  # net outcome of ten cards of each deck, in dollars / 100
    "igt":     [[-.5, -1, -1.5, -2, -2.5] + [1]*5, [-11.5] + [1]*9, [.25, -.25, .25, -.25, 0] + [.5]*5, [-2] + [.5]*9],
    "soochow": [[2]*8 + [-10.5]*2, [1]*8 + [-6.5]*2, [-2]*8 + [10.5]*2, [-1]*8 + [6.5]*2],
    "gains":   [[.5]*10, [1]*5 + [0]*5, [2.5]*2 + [0]*8, [5] + [0]*9]}
PAY["losses"] = [[-c for c in d] for d in PAY["gains"]]
learn = lambda n, pay, scale=1.0: dict(kind="learn", n=n, pay=pay, scale=scale)
cue = lambda told, free: dict(kind="cue", told=told, free=free)
def session(name, rng):
    """The rounds of one session, in the order this player gets them."""
    mix = lambda L: [L[i] for i in rng.permutation(len(L))]
    stakes = lambda k: [learn(25, "soochow", s) for s in mix([.1, .3, 1, 3] * (k // 4))]
    sizes = lambda k: [learn(25, p) for p in mix(["gains", "losses"] * (k // 2))]
    return {"IGT": lambda: [learn(T, "igt")], "Soochow": lambda: [learn(T, "soochow")],
        "Fresh Decks": lambda: [learn(25, "soochow") for _ in range(8)], "Fresh Decks, stakes change": lambda: stakes(8),
        "Big or Small": lambda: sizes(8), "Autopilot, two rounds": lambda: [cue(50, 50)] * 2, "Autopilot, one round": lambda: [cue(100, 100)],
        "Autopilot + Soochow": lambda: [cue(50, 50), learn(100, "soochow")], "Autopilot + Fresh Decks": lambda: [cue(50, 50)] + stakes(4),
        "Autopilot + Big or Small": lambda: [cue(50, 50)] + sizes(4),
        "all three": lambda: [cue(50, 50)] + mix([learn(25, "soochow", .3), learn(25, "soochow", 3), learn(25, "gains"), learn(25, "losses")])}[name]()
GN = ["IGT", "Soochow", "Fresh Decks", "Fresh Decks, stakes change", "Big or Small", "Autopilot, two rounds", "Autopilot, one round",
      "Autopilot + Soochow", "Autopilot + Fresh Decks", "Autopilot + Big or Small", "all three"]
BASE = GN.index("Soochow"); AGAIN = [0, 1, 6, 7, 8, 9, 10]; PILOT = GN.index("Autopilot + Soochow")

def natural(m, z): return m["lo"] + (m["hi"] - m["lo"]) / (1 + np.exp(-(m["mu"] + m["sd"] * z)))
def canon(m, p):
    g = dict(zip(m["par"], p.T))
    if m["kernel"]: rows = [g["Arew"], g["Apun"], 1 - g["rho"], g["betaF"], g["betaT"], g["alpha"], g["Q0"], g["D"], g["betaH"], g["kappa"]]
    else: rows = [g["Arew"], g["Apun"], 3.0 ** -g["Kprime"]] + [g[k] for k in NAMES[3:]]
    return np.stack(rows)

# ------------------------------------------------------------------ the C library
def build():
    src = os.path.join(HERE, "76_newgames.c"); tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
    lib = os.path.join(tempfile.gettempdir(), f"newgames_{tag}_{platform.machine()}.so")
    if not os.path.exists(lib):
        tmp = lib + f".{os.getpid()}"
        for extra in (["-march=native"], ["-mcpu=native"], []):
            r = subprocess.run(["cc", "-O3", "-ffast-math", "-shared", "-fPIC", *extra, src, "-o", tmp, "-lm"], capture_output=True, text=True)
            if r.returncode == 0: break
        else: sys.exit("The C part did not compile:\n" + r.stderr + "\nOn a Mac, run: xcode-select --install")
        os.replace(tmp, lib)
    return lib
_L = None
def loglik(c10, game, kernel, cp=CP):
    global _L
    if _L is None: _L = ctypes.CDLL(build())
    x, ch, told, show, reset = game; K = c10.shape[1]; out = np.empty((len(cp), K), np.float32)
    A = [np.ascontiguousarray(c10, np.float32), np.ascontiguousarray(x, np.float32)] + [np.ascontiguousarray(a, np.int32) for a in (ch, told, show, reset, cp)]
    f = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    _L.newgames_ll(f(A[0]), ctypes.c_long(K), f(A[1]), f(A[2]), f(A[3]), f(A[4]), f(A[5]), len(ch), int(kernel), f(A[6]), len(cp), f(out))
    return out.astype(np.float64)

# ------------------------------------------------------------------ the players
def play(rng, rounds, c10, kernel):
    Arew, Apun, keep, bF, bP, al, Q0, D, bH, ka = c10; x = np.zeros((T, 4)); ch, told, show, reset = (np.zeros(T, int) for _ in range(4)); lp = np.zeros(T); t = 0; named = []
    for r in rounds:
        n = r["n"] if r["kind"] == "learn" else r["told"] + r["free"]; reset[t] = 1
        Ev = np.full(4, Q0); EF = np.zeros(4); PS = np.zeros(4); H = np.zeros(4); drawn = np.zeros(4, int); order = rng.permutation(4)
        if r["kind"] == "learn":
            P = np.array(PAY[r["pay"]], float)[order] * r["scale"]; show[t:t+n] = 1
            cards = np.stack([np.concatenate([rng.permutation(P[d]) for _ in range(-(-n // 10))]) for d in range(4)])
        else:
            told[t:t+r["told"]] = 1; k = r["told"]; seq = rng.permutation(np.repeat(order, [round(.7 * k)] + [round(.1 * k)] * 3)); named.append((t + k, t + n, int(order[0])))
        for i in range(n):
            if told[t]: j = int(seq[i])
            else:
                V = Ev + EF * bF + PS * bP + H * bH; p = np.exp(V - V.max()); p /= p.sum(); j = min(int(np.searchsorted(np.cumsum(p), rng.random())), 3); lp[t] = np.log(p[j])
            if show[t]:
                x[t] = cards[np.arange(4), drawn]; v = round(x[t, j], 6); s = np.sign(v); a, un = (Arew, Apun) if s >= 0 else (Apun, Arew)
                for d in range(4):
                    if d != j: Ev[d] *= D; EF[d] += un * (-s / 3 - EF[d])
                Ev[j] += a * (s * abs(v) ** al - Ev[j]); EF[j] += a * (s - EF[j]); drawn[j] += 1
            w = ka if told[t] else 1.0; PS *= keep; PS[j] += w * (1 - keep) if kernel else w * (keep - PS[j]); H[j] += .01 * w; ch[t] = j; t += 1
    assert t == T; return (x, ch, told, show, reset), lp, named

# ------------------------------------------------------------------ reading one player back (as in script 74)
W = {}
def init(seed, K1, K2):
    rng = np.random.default_rng([seed, 999]); W.update(seed=seed, K1=K1, K2=K2, m={}); W["e"] = rng.standard_normal((3, K2, 10))
    W["edges"] = np.array([NormalDist().inv_cdf(i / BINS) for i in range(1, BINS)])
    m = MODELS[MAIN]; z = rng.standard_normal((K1, 10)); p = natural(m, z); W["m"][MAIN] = (z, p, canon(m, p).astype(np.float32), -.5 * (z ** 2).sum(1))
def ess(lw): w = np.exp(lw - lw.max()); return w.sum() ** 2 / (w ** 2).sum()
def near(lw, z):
    b = 1.0
    while b > .02 and ess(b * lw) < 150: b *= .8
    w = np.exp(b * (lw - lw.max())); w /= w.sum(); mean = w @ z; d = z - mean; S = (d * w[:, None]).T @ d
    return mean, np.linalg.cholesky(1.8 * S + 1e-3 * np.eye(z.shape[1]))
def read_back(game):
    m = MODELS[MAIN]; z, p, c10, lprior = W["m"][MAIN]; Z, P, LP, L, comps = [z], [p], [lprior], [loglik(c10, game, 0)], []
    def weights():
        zz, lp = np.concatenate(Z), np.concatenate(LP); q = np.exp(lp) * len(Z[0]) / len(zz)
        for mu, C in comps: r = np.linalg.solve(C, (zz - mu).T); q = q + np.exp(-.5 * (r ** 2).sum(0)) / np.prod(np.diag(C)) * W["K2"] / len(zz)
        return zz, np.concatenate(L, 1) + lp - np.log(q)
    for i, at in enumerate((0, 1, 1)):
        zz, lw = weights(); mu, C = near(lw[at], zz); comps.append((mu, C)); z2 = mu + W["e"][i] @ C.T; p2 = natural(m, z2)
        Z.append(z2); P.append(p2); LP.append(-.5 * (z2 ** 2).sum(1)); L.append(loglik(canon(m, p2), game, 0))
    zz, lw = weights(); mx = lw.max(1); return zz, np.concatenate(P), lw, mx + np.log(np.exp(lw - mx[:, None]).mean(1))
def one(job):
    step, i, gi, turn = job; true = MN[1] if step == "kernel" else MAIN; m = MODELS[true]; h = MODELS[MAIN]
    p = natural(m, np.random.default_rng([W["seed"], i]).standard_normal((1, 10))); rng = np.random.default_rng([W["seed"], i, gi, turn])
    game, lp, _ = play(rng, session(GN[gi], rng), canon(m, p)[:, 0], m["kernel"]); own = dict(zip(m["par"], p[0])); zz, pp, lw, lml = read_back(game); rows = []
    for c, n in enumerate(CP):
        w = np.exp(lw[c] - lw[c].max()); q = w / w.sum(); est = q @ pp; row = dict(i=i, game=gi, turn=turn, trial=n, ess=1 / (q ** 2).sum())
        for a, b in enumerate(NAMES):
            v = own.get(b, np.nan); row["est_" + b] = est[a]; row["true_" + b] = v; row["bits_" + b] = row["below_" + b] = np.nan
            if v == v:
                zt = (np.log((v - h["lo"][a]) / (h["hi"][a] - v)) - h["mu"][a]) / h["sd"][a]; row["below_" + b] = q[pp[:, a] < v].sum()
                k = int(np.searchsorted(W["edges"], zt)); lo = W["edges"][k-1] if k else -np.inf; hi = W["edges"][k] if k < BINS - 1 else np.inf
                row["bits_" + b] = np.log2(BINS * ((1 - EPS) * q[(zz[:, a] > lo) & (zz[:, a] <= hi)].sum() + EPS / BINS))
        row["total"] = (lp[:n].sum() - lml[c]) / np.log(2) if step != "kernel" else np.nan; rows.append(row)
    return rows
def pull(job):
    """One student in Autopilot (50 told, 50 free): the share of free picks on the named deck, minus one in four."""
    i, true, ka = job; m = MODELS[true]; p = natural(m, np.random.default_rng([7605, i]).standard_normal((1, 10))); p[0, m["par"].index("kappa")] = ka
    rng = np.random.default_rng([7605, i, 1]); game, _, named = play(rng, [cue(50, 50), learn(100, "soochow")], canon(m, p)[:, 0], m["kernel"]); a, b, d = named[0]
    return true, ka, float((game[1][a:b] == d).mean() - .25), float((game[1][b-25:b] == d).mean() - .25)

def read(f):
    with gzip.open(f, "rt") as h: d = list(csv.reader(h))
    return {k: np.array(v, float) for k, v in zip(d[0], zip(*d[1:]))}
def run_step(step, seed, jobs, cores, out, K):
    f = os.path.join(out, f"players_{step}.csv.gz")
    if os.path.exists(f): print(f"{step}: already done, reading {f}"); return read(f)
    t0 = time.time(); rows = []; every = max(1, len(jobs) // 20)
    with mp.get_context("spawn").Pool(cores, init, (seed, *K)) as pool:
        for n, r in enumerate(pool.imap_unordered(one, jobs, chunksize=2), 1):
            rows += r
            if n % every == 0: el = time.time() - t0; print(f"  {step}: {n}/{len(jobs)} ({el/60:.1f} min, about {el/n*(len(jobs)-n)/60:.0f} left)", flush=True)
    rows.sort(key=lambda r: (r["game"], r["i"], r["turn"], r["trial"]))
    with gzip.open(f + ".tmp", "wt", newline="") as h:
        w = csv.DictWriter(h, list(rows[0])); w.writeheader(); [w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()}) for r in rows]
    os.replace(f + ".tmp", f); return read(f)

# ------------------------------------------------------------------ checks
def checks():
    rng = np.random.default_rng(76); worst = 0
    for g in GN:
        for m in MODELS.values():
            for _ in range(3):
                c10 = canon(m, natural(m, rng.standard_normal((1, 10)))); game, lp, _ = play(rng, session(g, rng), c10[:, 0], m["kernel"])
                worst = max(worst, np.abs(loglik(c10, game, m["kernel"])[:, 0] - np.cumsum(lp)[np.array(CP) - 1]).max())
    assert worst < .05, worst
    for k, P in PAY.items(): assert all(len(d) == 10 for d in P); assert k in ("igt", "soochow") or len({round(sum(d), 6) for d in P}) == 1
    assert [round(sum(d), 6) for d in PAY["soochow"]] == [-5, -5, 5, 5] and [round(sum(d), 6) for d in PAY["igt"]] == [-2.5, -2.5, 2.5, 2.5]
    return f"checks passed: the reader gives the simulator's log-probability in all {len(GN)} sessions (largest difference {worst:.4f})"

corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
def write(path, rows):
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0])); w.writeheader(); [w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}) for r in rows]
def table(d, step):
    out = []
    for gi, g in enumerate(GN):
        for n in CP:
            c = lambda j: (d["game"] == j) & (d["trial"] == n) & (d["turn"] == 0); m, b = c(gi), c(BASE); r = dict(step=step, game=g, trials=n, n=int(m.sum()), ess_below_50=float((d["ess"][m] < 50).mean()))
            for p in NAMES:
                ok = not np.isnan(d["true_" + p][m]).any(); v, w = d["bits_" + p][m], d["bits_" + p][m] - d["bits_" + p][b]
                r.update({"r_" + p: corr(d["true_" + p][m], d["est_" + p][m]) if ok else np.nan, "bits_" + p: float(v.mean()), "gain_" + p: float(w.mean()), "se_" + p: float(w.std(ddof=1) / len(w) ** .5)})
            w = d["total"][m] - d["total"][b]; r.update(total=float(d["total"][m].mean()), gain_total=float(w.mean()), se_total=float(w.std(ddof=1) / len(w) ** .5)); out.append(r)
    return out

def main():
    quick = "quick" in sys.argv[1:]; out = os.path.join(ROOT, "output", "newgames" + ("_quick" if quick else "")); os.makedirs(out, exist_ok=True)
    N, NA, NK, NP, K = (24, 24, 24, 200, (30_000, 10_000)) if quick else (2000, 1000, 1000, 4000, (60_000, 15_000))
    cores = max(1, (os.cpu_count() or 2) - 2); build(); t0 = time.time(); msg = checks(); print(msg, flush=True)
    sha = lambda f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
    conf = dict(N=N, N_again=NA, N_kernel=NK, N_class=NP, K=list(K), seeds=dict(explore=7601, confirm=7602, again=7603, kernel=7604, pull=7605), games=GN, script=sha("76_newgames.py"), c=sha("76_newgames.c"))
    rf = os.path.join(out, "run.json")
    if os.path.exists(rf) and {k: json.load(open(rf)).get(k) for k in conf} != conf: sys.exit(f"{out} holds a run of a different version of this script. Rename that folder, then start again.")
    json.dump({**conf, "started": time.strftime("%Y-%m-%d %H:%M"), "cores": cores}, open(rf, "w"), indent=1); G = range(len(GN))
    J = lambda s, n, gs, turns=(0,): [(s, i, g, u) for i in range(n) for g in gs for u in turns]
    A = run_step("explore", 7601, J("explore", N, G), cores, out, K); B = run_step("confirm", 7602, J("confirm", N, G), cores, out, K)
    D = run_step("again", 7603, J("again", NA, AGAIN, (0, 1)), cores, out, K); E = run_step("kernel", 7604, J("kernel", NK, G), cores, out, K)
    with mp.get_context("spawn").Pool(cores) as pool: Q = pool.map(pull, [(i, t, k) for t in MN for k in (1., .5, .25, 0.) for i in range(NP)], chunksize=20)
    ta, tb, tk = table(A, "explore"), table(B, "confirm"), table(E, "kernel"); write(os.path.join(out, "games.csv"), ta + tb + tk); get = lambda tab, g, n: next(r for r in tab if r["game"] == g and r["trials"] == n)
    S = []; say = S.append; say(f"THE NEW GAMES ({'QUICK TEST: too few players to trust' if quick else 'full run'}) {time.strftime('%Y-%m-%d %H:%M')}"); say(msg)
    say(f"{len(GN)} sessions of 200 picks; {N} simulated players explore, {N} new ones confirm; {NA} play twice; {NK} have a choice kernel; {NP} students of each kind for the class")
    say("\n1. What 200 picks tell us (new players: r, then bits gained over Soochow, with SE)")
    say(f"  {'session':28s} {'habit':>5s} {'gain (SE)':>15s}  {'alpha':>5s} {'gain (SE)':>15s}  {'Arew':>5s} {'gain (SE)':>15s}  {'Apun':>5s} {'gain (SE)':>15s}  {'all ten':>7s} {'gain (SE)':>13s}  kappa")
    for g in GN:
        r = get(tb, g, 200); say(f"  {g:28s} " + "  ".join(f"{r['r_' + p]:5.2f} {r['gain_' + p]:+7.3f} ({r['se_' + p]:.3f})" for p in ("betaH", "alpha", "Arew", "Apun")) + f"  {r['total']:7.2f} {r['gain_total']:+6.2f} ({r['se_total']:.2f})  " + (f"{r['r_kappa']:.2f}" if "Auto" in g or g == "all three" else "-"))
    cov = [np.mean([((B["below_" + p][B["trial"] == n] > .05) & (B["below_" + p][B["trial"] == n] < .95)).mean() for p in NAMES]) for n in CP]
    say(f"  Honesty check: the 90% ranges held the true value {100*cov[0]:.1f}% of the time after 100 picks and {100*cov[1]:.1f}% after 200 (should be 90). Fewer than 50 effective draws: at most {100*max(r['ess_below_50'] for r in tb):.0f}% of players.")
    say("\n2. Winners, chosen on the first set of players, scored on the new ones (200 picks, bits over Soochow)")
    for lab, p in (("habit", "betaH"), ("alpha", "alpha"), ("learning from wins", "Arew"), ("learning from losses", "Apun"), ("all ten", "total")):
        w = max((r for r in ta if r["trials"] == 200), key=lambda r: r["gain_" + p])["game"]; r = get(tb, w, 200); say(f"  {lab}: {w} ({r['gain_' + p]:+.3f}, SE {r['se_' + p]:.3f})")
    say("\n3. The same person twice: how alike are the two readings, if the person has not changed? (the most a retest could show)")
    say(f"  {'session':28s} {'habit':>6s} {'alpha':>6s} {'Arew':>6s} {'Apun':>6s}")
    for gi in AGAIN:
        c = lambda u: (D["game"] == gi) & (D["trial"] == 200) & (D["turn"] == u); say(f"  {GN[gi]:28s} " + " ".join(f"{corr(D['est_' + p][c(0)], D['est_' + p][c(1)]):6.2f}" for p in ("betaH", "alpha", "Arew", "Apun")))
    say("\n4. When repetition comes from a choice kernel and the reader does not know (r at 200 picks)")
    for g in GN: r = get(tk, g, 200); say(f"  {g:28s} habit {r['r_betaH']:.2f} (bits {r['bits_betaH']:+.2f})   alpha {r['r_alpha']:.2f} (bits {r['bits_alpha']:+.2f})")
    say("\n5. A class plays Autopilot once (50 told picks, 7 in 10 on the named deck; then 50 free picks). Share of free picks on the named deck, minus 25%")
    say("   Chance that a one-sided t test (.05) finds the pull, with 30, 40, 50 or 60 students"); rng = np.random.default_rng(7606); cl = []
    from math import sqrt
    crit = {30: 1.699, 40: 1.685, 50: 1.677, 60: 1.671}
    for t in MN:
        for ka in (1., .5, .25, 0.):
            v = np.array([q[2] for q in Q if q[0] == t and q[1] == ka]); late = np.array([q[3] for q in Q if q[0] == t and q[1] == ka]); pw = {}
            for n in crit: s = rng.choice(v, (20000, n)); pw[n] = float((s.mean(1) / (s.std(1, ddof=1) / sqrt(n)) > crit[n]).mean())
            cl.append({"players": t, "told picks count": ka, "pull": float(v.mean()), "sd": float(v.std(ddof=1)), "pull, last 25": float(late.mean()), **{f"power_{n}": p for n, p in pw.items()}})
            say(f"   {t:28s} a told pick counts {ka:4.2f}: {100*v.mean():+5.1f} points (sd {100*v.std(ddof=1):.0f}; last 25 picks {100*late.mean():+5.1f})   " + " / ".join(f"{100*p:.0f}%" for p in pw.values()))
    write(os.path.join(out, "class.csv"), cl)
    say("\nSimulated players only. A gain here is a prediction for people, not a finding about them.")
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n"); print("\n".join(S)); print(f"\nDone in {(time.time()-t0)/60:.1f} min -> {out}/summary.txt")

if __name__ == "__main__": main()
