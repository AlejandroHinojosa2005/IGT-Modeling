#!/usr/bin/env python3
"""The second Carnival (exploratory; simulated players only). Follows script 72. Written December 22, 2026, after its
results were seen; what changed and why:
  - Script 72 forced each deck equally often. Habit works through differences between decks, so that taught little. Here
    the game forces ONE deck, chosen for the player; forcing all four evenly is kept only as the control.
  - Script 72 swapped the decks at trial 50 for everyone. Here the player's own favorite gets worse.
  - Every game has 200 trials and is read after 50, 100, 150 and 200, so length and design can be told apart.
  - Games are scored on habit (betaH), on outcome curvature (alpha) and on all nine parameters.
  - Model recovery: can a game tell NOVA + habit from ORL + alpha, NOVA, and NOVA + habit with a choice kernel?

The twelve games
  standard and Soochow payoffs, each with: no change / all outcomes shown / one rare deck forced / the favorite forced /
  the favorite made worse. Plus: standard with all four decks forced evenly (the control), and equal payoffs with all
  outcomes shown (script 72's best 100-trial game).
  forced:  trials 31-40, 81-90, 131-140, 181-190: the game picks and shows no outcome. "Rare" is the deck picked least in
           trials 1-30, "favorite" the one picked most; the same deck in all four blocks.
  worse:   trials 31-50, 81-100, 131-150, 181-200: every card of the deck picked most so far pays $100 less.

The method
  Players are drawn from each model's group prior (fitted to the replication sample) and play. A game is read back with
  Bayes' rule by importance sampling: 60,000 parameter sets from the prior, plus three rounds of 15,000 near the values
  that explain the player's choices best, all weighted by prior x likelihood / sampling density. It is checked against
  2,000,000 draws from the prior alone, and by how often its 90% ranges hold the true value (section 1).
  r       correlation, across players, of the true value and the one read (parameter recovery)
  bits    log2 of (probability of the true range after the game / 5%), for 20 equally likely ranges
  total   bits about all nine parameters together: log2 of (probability of the choices under the true values / their
          average probability under the prior)
  models  each model's average probability of the choices under its own prior (the marginal likelihood); equal odds before
  Steps: explore (rank) -> confirm (new players) -> models (four kinds of player, four readers) -> nohabit (forced picks
  leave no habit; the reader does not know).

What it cannot show: a simulated player has only the mechanisms we gave it, never gets tired and never notices a trick.

Usage, from the project folder:
  ~/.venvs/datacheck/bin/python scripts/74_carnival2.py quick     # about a minute; a test, saved apart
  ~/.venvs/datacheck/bin/python scripts/74_carnival2.py           # the full run
Writes output/carnival2/: summary.txt, games.csv, models.csv, players_<step>.csv.gz, run.json. A finished step is skipped
when the script is started again.
"""
import csv, ctypes, gzip, hashlib, json, multiprocessing as mp, os, platform, subprocess, sys, tempfile, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
T = 200; CP = [50, 100, 150, 200]; BINS = 20; EPS = 0.02
NAMES = ["Arew", "Apun", "Kprime", "betaF", "betaP", "alpha", "Q0", "D", "betaH"]
# Group priors on the logit scale: mean over the ten folds of mu and sigma in output/pooled/cv/replication438/<file>_foldXX.rds
MODELS = {
 "ORL + alpha": dict(file="orl_alpha", kernel=0, par=NAMES[:6], lo=[.01, .01, 0, -10, -10, .01], hi=[1, 1, 5, 10, 10, 2],
    mu=[-.7234, -1.4364, -2.8773, .3368, -.0928, -1.0358], sd=[1.8332, .9098, 1.5155, .3499, .8223, .6521]),
 "NOVA": dict(file="nova", kernel=0, par=NAMES[:8], lo=[.01, .01, 0, -10, -10, .01, -5, 0], hi=[1, 1, 5, 10, 10, 2, 5, 1],
    mu=[-.3174, -1.1512, -2.4419, .3022, -.0621, -1.1529, .9505, 3.3308], sd=[1.8129, 1.0242, .8605, .3485, .7656, .7879, 1.4447, 2.295]),
 "NOVA + habit": dict(file="nova_habit", kernel=0, par=NAMES, lo=[.01, .01, 0, -10, -10, .01, -5, 0, -10], hi=[1, 1, 5, 10, 10, 2, 5, 1, 10],
    mu=[.0339, -.9369, -2.3461, .2298, -.0482, -1.2099, .9902, 3.326, .2717], sd=[1.784, .9155, .7282, .287, .7424, .5367, 1.2379, 2.0329, .5005]),
 "NOVA + habit, choice kernel": dict(file="nova_kernel", kernel=1, par=["Arew", "Apun", "betaF", "alpha", "Q0", "D", "betaH", "rho", "betaT"],
    lo=[.01, .01, -10, .01, -5, 0, -10, 0, -10], hi=[1, 1, 10, 2, 5, 1, 10, 1, 10],
    mu=[.1215, -.6722, .1355, -1.283, 1.0384, 3.4713, .2758, .4365, .0081], sd=[1.6967, .8327, .2572, .2703, 1.0431, 1.8173, .3783, 1.1902, .5274])}
for m in MODELS.values():
    for k in ("lo", "hi", "mu", "sd"): m[k] = np.array(m[k], float)
MN = list(MODELS); MAIN = "NOVA + habit"
PAY = {  # net outcome of ten cards of each deck, in dollars (as in script 72)
    "standard": [[100-150, 100-200, 100-250, 100-300, 100-350] + [100]*5, [100-1250] + [100]*9,
                 [50-25, 50-75, 50-25, 50-75, 50-50] + [50]*5, [50-250] + [50]*9],
    "equal":    [[100-100, 100-150, 100-200, 100-250, 100-300] + [100]*5, [100-1000] + [100]*9,
                 [50-50, 50-75, 50-100, 50-125, 50-150] + [50]*5, [50-500] + [50]*9],
    "soochow":  [[200]*8 + [-1050]*2, [100]*8 + [-650]*2, [-200]*8 + [1050]*2, [-100]*8 + [650]*2]}
CH = ["", "all outcomes shown", "force a rare deck", "force the favorite", "make the favorite worse"]
GAMES = [("standard", c) for c in CH] + [("standard", "force all four evenly")] + [("soochow", c) for c in CH] + [("equal", "all outcomes shown")]
def name(g): return g[0] + (" + " + g[1] if g[1] else "")
GN = [name(g) for g in GAMES]; STD = 0
BLOCK_F = np.zeros(T, bool); BLOCK_W = np.zeros(T, bool)
for s in (30, 80, 130, 180): BLOCK_F[s:s+10] = True; BLOCK_W[s:s+20] = True

def natural(m, z): return m["lo"] + (m["hi"] - m["lo"]) / (1 + np.exp(-(m["mu"] + m["sd"] * z)))
def canon(m, p):
    """The nine rows the C function reads, from a model's own parameters (n x d)."""
    n = len(p); g = dict(zip(m["par"], p.T)); zero = np.zeros(n)
    if m["kernel"]: rows = [g["Arew"], g["Apun"], 1 - g["rho"], g["betaF"], g["betaT"], g["alpha"], g["Q0"], g["D"], g["betaH"]]
    else: rows = [g["Arew"], g["Apun"], 3.0 ** -g["Kprime"], g["betaF"], g["betaP"], g["alpha"], g.get("Q0", zero), g.get("D", zero + 1), g.get("betaH", zero)]
    return np.stack(rows)

# ------------------------------------------------------------------ the C library
def build():
    src = os.path.join(HERE, "74_carnival2.c"); tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
    lib = os.path.join(tempfile.gettempdir(), f"carnival2_{tag}_{platform.machine()}.so")
    if not os.path.exists(lib):
        tmp = lib + f".{os.getpid()}"
        for extra in (["-march=native"], ["-mcpu=native"], []):
            r = subprocess.run(["cc", "-O3", "-ffast-math", "-shared", "-fPIC", *extra, src, "-o", tmp, "-lm"], capture_output=True, text=True)
            if r.returncode == 0: break
        else: sys.exit("The C part did not compile:\n" + r.stderr + "\nOn a Mac, run: xcode-select --install")
        os.replace(tmp, lib)
    return lib
_L = None
def loglik(c9, game, kernel, cp=CP):
    """c9: 9 x K (canon). game: (x, choice, forced, full). Returns checkpoints x K."""
    global _L
    if _L is None: _L = ctypes.CDLL(build())
    x, ch, fo, full = game; K = c9.shape[1]; out = np.empty((len(cp), K), np.float32)
    A = [np.ascontiguousarray(c9, np.float32), np.ascontiguousarray(x, np.float32), np.ascontiguousarray(ch, np.int32),
         np.ascontiguousarray(fo, np.int32), np.array(cp, np.int32)]
    f = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    _L.carnival2_ll(f(A[0]), ctypes.c_long(K), f(A[1]), f(A[2]), f(A[3]), len(ch), int(full), int(kernel), f(A[4]), len(cp), f(out))
    return out.astype(np.float64)

# ------------------------------------------------------------------ the players
def play(rng, g, c9, kernel, nohabit=False):
    """One player, one game of 200 trials. nohabit: forced picks leave no trace in perseverance or habit."""
    pay, change = g; full = change == "all outcomes shown"; P = np.array(PAY[pay], float) / 100
    cards = np.stack([np.concatenate([rng.permutation(P[d]) for _ in range(T // 10)]) for d in range(4)])
    unif = rng.random(T); even = np.concatenate([rng.permutation(np.repeat(np.arange(4), 5)) for _ in range(2)]); tie = rng.random((T, 4)) * .5
    Arew, Apun, keep, bF, bP, al, Q0, D, bH = c9
    Ev = np.full(4, Q0); EF = np.zeros(4); PS = np.zeros(4); H = np.zeros(4); drawn = np.zeros(4, int); n = np.zeros(4)
    x = np.zeros((T, 4)); ch = np.zeros(T, int); fo = np.zeros(T, int); lp = np.zeros(T); deck = worse = -1; ne = 0
    for t in range(T):
        if t == 30 and change.startswith("force"): deck = int(np.argmin(n + tie[t])) if "rare" in change else int(np.argmax(n + tie[t]))
        if change == "make the favorite worse":
            if not BLOCK_W[t]: worse = -1
            elif not BLOCK_W[t-1]: worse = int(np.argmax(n + tie[t]))
        x[t] = cards[np.arange(4), drawn]
        if worse >= 0: x[t, worse] -= 1.0
        if change.startswith("force") and BLOCK_F[t]:
            fo[t] = 1; j = deck
            if change == "force all four evenly": j = int(even[ne]); ne += 1
        else:
            V = Ev + EF * bF + PS * bP + H * bH; p = np.exp(V - V.max()); p /= p.sum()
            j = min(int(np.searchsorted(np.cumsum(p), unif[t])), 3); lp[t] = np.log(p[j])
            if not full:
                s = np.sign(round(x[t, j], 6)); un = Apun if s >= 0 else Arew
                for d in range(4):
                    if d != j: Ev[d] *= D; EF[d] += un * (-s / 3 - EF[d])
            shown = range(4) if full else [j]
            for d in shown:
                v = round(x[t, d], 6); s = np.sign(v); a = Arew if s >= 0 else Apun
                Ev[d] += a * (s * abs(v) ** al - Ev[d]); EF[d] += a * (s - EF[d])
            drawn[list(shown)] += 1
        ch[t] = j; n[j] += 1
        if not (fo[t] and nohabit):
            PS *= keep
            if kernel: PS[j] += 1 - keep
            else: PS[j] = keep
            H[j] += 0.01
    return (x, ch, fo, full), lp

# ------------------------------------------------------------------ reading one player back
W = {}
def init(seed, K1, K2):
    rng = np.random.default_rng([seed, 999]); W.update(seed=seed, K1=K1, K2=K2, m={})
    W["e"] = rng.standard_normal((3, K2, 9)); W["edges"] = np.array([NormalDist().inv_cdf(i / BINS) for i in range(1, BINS)])
    for k, m in MODELS.items():
        z = rng.standard_normal((K1, len(m["mu"]))); p = natural(m, z)
        W["m"][k] = (z, p, canon(m, p).astype(np.float32), -.5 * (z ** 2).sum(1))
def ess(lw):
    w = np.exp(lw - lw.max()); return w.sum() ** 2 / (w ** 2).sum()
def near(lw, z):
    """Mean and spread of the weighted draws; if few draws carry the weight, the weights are flattened first."""
    b = 1.0
    while b > .02 and ess(b * lw) < 150: b *= .8
    w = np.exp(b * (lw - lw.max())); w /= w.sum(); mean = w @ z; d = z - mean
    S = (d * w[:, None]).T @ d; S = 1.8 * S + 1e-3 * np.eye(z.shape[1]); return mean, np.linalg.cholesky(S)
def read_back(game, model):
    """Weighted draws from the posterior after each checkpoint: z, natural parameters, log-weights, log marginal likelihood."""
    m = MODELS[model]; z, p, c9, lprior = W["m"][model]; d = z.shape[1]
    Z, P, LP, L, comps = [z], [p], [lprior], [loglik(c9, game, m["kernel"])], []
    def weights():
        zz, lp = np.concatenate(Z), np.concatenate(LP); q = np.exp(lp) * len(Z[0]) / len(zz)     # density of the mixture we sampled from
        for mu, C in comps:
            r = np.linalg.solve(C, (zz - mu).T); q = q + np.exp(-.5 * (r ** 2).sum(0)) / np.prod(np.diag(C)) * W["K2"] / len(zz)
        return zz, np.concatenate(L, 1) + lp - np.log(q)
    for i, at in enumerate((1, 3, 3)):                                                            # rounds aimed at trials 100, 200, 200
        zz, lw = weights(); mu, C = near(lw[at], zz); comps.append((mu, C))
        z2 = mu + W["e"][i][:, :d] @ C.T; p2 = natural(m, z2); Z.append(z2); P.append(p2); LP.append(-.5 * (z2 ** 2).sum(1))
        L.append(loglik(canon(m, p2), game, m["kernel"]))
    zz, lw = weights(); mx = lw.max(1); return zz, np.concatenate(P), lw, mx + np.log(np.exp(lw - mx[:, None]).mean(1))

def one(job):
    step, i, gi, true = job; g = GAMES[gi]; m = MODELS[true]; code = MN.index(true)
    z = np.random.default_rng([W["seed"], i, code]).standard_normal(len(m["mu"]))                 # the same person in every game
    p = natural(m, z[None]); rng = np.random.default_rng([W["seed"], i, code, gi])
    game, lp = play(rng, g, canon(m, p)[:, 0], m["kernel"], nohabit=step == "nohabit"); own = dict(zip(m["par"], p[0])); rows = []
    zz, pp, lw, lml = read_back(game, MAIN); marg = {MAIN: lml}
    if step == "models":
        for k in MN:
            if k != MAIN: marg[k] = read_back(game, k)[3]
    h = MODELS[MAIN]
    for c, n in enumerate(CP):
        w = np.exp(lw[c] - lw[c].max()); q = w / w.sum(); est = q @ pp
        row = dict(i=i, game=gi, true=code, trial=n, ess=1 / (q ** 2).sum())
        for a, b in enumerate(NAMES):
            v = own.get(b, np.nan); row["est_" + b] = est[a]; row["true_" + b] = v; row["below_" + b] = q[pp[:, a] < v].sum() if v == v else np.nan
            zt = (np.log((v - h["lo"][a]) / (h["hi"][a] - v)) - h["mu"][a]) / h["sd"][a] if v == v else np.nan
            if zt == zt:
                k = int(np.searchsorted(W["edges"], zt)); lo = W["edges"][k-1] if k else -np.inf; hi = W["edges"][k] if k < BINS - 1 else np.inf
                row["bits_" + b] = np.log2(BINS * ((1 - EPS) * q[(zz[:, a] > lo) & (zz[:, a] <= hi)].sum() + EPS / BINS))
            else: row["bits_" + b] = np.nan
        row["total"] = (lp[:n].sum() - lml[c]) / np.log(2) if step in ("explore", "confirm") else np.nan
        for k, b in enumerate(MN): row[f"lml{k}"] = marg[b][c] if b in marg else np.nan
        rows.append(row)
    return rows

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
    rows.sort(key=lambda r: (r["true"], r["game"], r["i"], r["trial"]))
    with gzip.open(f + ".tmp", "wt", newline="") as h:
        w = csv.DictWriter(h, list(rows[0])); w.writeheader()
        for r in rows: w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    os.replace(f + ".tmp", f); return read(f)

# ------------------------------------------------------------------ checks
def checks():
    """The reader gives the simulator's own log-probability, and the short reading agrees with a brute-force one."""
    rng = np.random.default_rng(74); worst = 0
    for g in GAMES:
        for k, m in MODELS.items():
            for _ in range(3):
                c9 = canon(m, natural(m, rng.standard_normal((1, len(m["mu"]))))); game, lp = play(rng, g, c9[:, 0], m["kernel"])
                worst = max(worst, np.abs(loglik(c9, game, m["kernel"])[:, 0] - np.cumsum(lp)[np.array(CP) - 1]).max())
    assert worst < .05, worst
    init(74, 60_000, 15_000); m = MODELS[MAIN]; dl, dh, es = [], [], []
    for s in range(6):
        g = GAMES[(0, 2, 4, 6, 8, 11)[s]]; c9 = canon(m, natural(m, rng.standard_normal((1, 9)))); game, _ = play(rng, g, c9[:, 0], 0)
        zz, pp, lw, lml = read_back(game, MAIN); q = np.exp(lw[1] - lw[1].max()); q /= q.sum()
        num = den = 0.; top = -1e9; acc = []
        for _ in range(8):
            p = natural(m, rng.standard_normal((250_000, 9))); acc.append((loglik(canon(m, p), game, 0)[1], p[:, 8]))
        L = np.concatenate([a for a, _ in acc]); b = np.concatenate([b for _, b in acc]); w = np.exp(L - L.max())
        dl.append(abs(lml[1] - (L.max() + np.log(w.mean())))); dh.append(abs(q @ pp[:, 8] - w @ b / w.sum())); es.append(ess(L))
    return (f"checks passed: the reader gives the simulator's log-probability in all {len(GAMES)} games and 4 models (largest difference {worst:.4f});\n"
            f"  against 2,000,000 draws from the prior (6 players, 100 trials): log marginal likelihood within {max(dl):.3f}, betaH within {max(dh):.3f}"), max(dl), max(dh)

# ------------------------------------------------------------------ summaries
def cell(d, gi, n, true=MAIN): return (d["game"] == gi) & (d["trial"] == n) & (d["true"] == MN.index(true))
def corr(a, b): return float(np.corrcoef(a, b)[0, 1])
def table(d, step, games=range(len(GAMES)), true=MAIN):
    out = []
    for gi in games:
        for n in CP:
            m, b = cell(d, gi, n, true), cell(d, STD, n, true); r = dict(step=step, players=true, game=GN[gi], trials=n, n=int(m.sum()), ess_below_50=(d["ess"][m] < 50).mean())
            for p in ("betaH", "alpha"):
                v = d["bits_" + p][m]; diff = v - d["bits_" + p][b]; k = len(v) ** .5
                r.update({"r_" + p: corr(d["true_" + p][m], d["est_" + p][m]), "bits_" + p: v.mean(), "se_" + p: v.std(ddof=1) / k, "gain_" + p: diff.mean(), "se_gain_" + p: diff.std(ddof=1) / k})
            v = d["total"][m]; diff = v - d["total"][b]; r.update(total=v.mean(), gain_total=diff.mean(), se_gain_total=diff.std(ddof=1) / len(v) ** .5)
            for p in NAMES: r["r_" + p] = corr(d["true_" + p][m], d["est_" + p][m]) if not np.isnan(d["true_" + p][m]).any() else np.nan
            out.append(r)
    return out
def worth(tab, col, value):
    """How many trials of the standard game give this many bits (straight lines between the four readings)?"""
    y = [0] + [r[col] for r in tab if r["game"] == GN[STD]]; x = [0] + CP
    return f"{np.interp(value, y, x):.0f}" if value <= y[-1] else "over 200"
def write(path, rows):
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0])); w.writeheader(); [w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}) for r in rows]

def main():
    quick = "quick" in sys.argv[1:]; out = os.path.join(ROOT, "output", "carnival2" + ("_quick" if quick else "")); os.makedirs(out, exist_ok=True)
    N, NM, NH, K = (24, 8, 24, (30_000, 10_000)) if quick else (2000, 500, 1000, (60_000, 15_000))
    cores = max(1, (os.cpu_count() or 2) - 2); build(); t0 = time.time(); msg, _, _ = checks(); print(msg, flush=True)
    sha = lambda f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
    conf = dict(N=N, N_models=NM, N_nohabit=NH, K=list(K), seeds=dict(explore=7401, confirm=7402, models=7403, nohabit=7404), games=GN, script=sha("74_carnival2.py"), c=sha("74_carnival2.c"))
    rf = os.path.join(out, "run.json")
    if os.path.exists(rf) and {k: json.load(open(rf)).get(k) for k in conf} != conf:
        sys.exit(f"{out} holds a run of a different version of this script. Rename that folder, then start again.")
    json.dump({**conf, "started": time.strftime("%Y-%m-%d %H:%M"), "cores": cores}, open(rf, "w"), indent=1)
    G = range(len(GAMES)); jobs = lambda s, n, gs, ms: [(s, i, gi, k) for i in range(n) for gi in gs for k in ms]
    A = run_step("explore", 7401, jobs("explore", N, G, [MAIN]), cores, out, K); B = run_step("confirm", 7402, jobs("confirm", N, G, [MAIN]), cores, out, K)
    M = run_step("models", 7403, jobs("models", NM, G, MN), cores, out, K)
    FG = [i for i in G if GAMES[i][1].startswith("force")]; H = run_step("nohabit", 7404, jobs("nohabit", NH, [STD] + FG, [MAIN]), cores, out, K)
    ta, tb = table(A, "explore"), table(B, "confirm"); th = table(H, "nohabit", [STD] + FG); tk = table(M, "models", G, "NOVA + habit, choice kernel")
    write(os.path.join(out, "games.csv"), ta + tb + th + tk)
    mr = []                                                                                       # model recovery
    for gi in G:
        for n in CP:
            r = dict(game=GN[gi], trials=n); right = []
            for k, true in enumerate(MN):
                L = np.stack([M[f"lml{j}"][cell(M, gi, n, true)] for j in range(4)]); ok = L.argmax(0) == k; right.append(ok.mean()); r["right_" + true] = float(ok.mean())
                if true == MAIN:                                                                  # NOVA + habit against NOVA, one person at a time and as a group
                    e = L[2] - L[1]; r.update(evidence_per_person=float(e.mean()), sd=float(e.std(ddof=1)), people_80=float(np.ceil((2.486 * e.std(ddof=1) / e.mean()) ** 2)) if e.mean() > 0 else np.nan)
                if true == "NOVA": r["habit_wrongly_favored"] = float((L[2] > L[1]).mean())
            r["right_all"] = float(np.mean(right)); mr.append(r)
    write(os.path.join(out, "models.csv"), mr)
    S = []; say = S.append; get = lambda tab, g, n: next(r for r in tab if r["game"] == g and r["trials"] == n)
    say(f"THE SECOND CARNIVAL ({'QUICK TEST: too few players to trust' if quick else 'full run'}) {time.strftime('%Y-%m-%d %H:%M')}"); say(msg)
    say(f"{len(GAMES)} games of 200 trials; {N} simulated players explore, {N} new ones confirm; {NM} players of each of 4 kinds for the models; {NH} for the forced-pick check")
    for n in (100, 200):
        say(f"\n1. What {n} trials tell us (new players; r = recovery, then bits, then gain over the standard game of the same length)")
        say(f"  {'game':36s} {'habit r':>7s} {'bits':>6s} {'gain (SE)':>15s}   {'alpha r':>7s} {'bits':>6s} {'gain (SE)':>15s}   {'all nine':>8s} {'gain (SE)':>14s} {'low ESS':>7s}")
        for g in GN:
            r = get(tb, g, n); say(f"  {g:36s} {r['r_betaH']:7.2f} {r['bits_betaH']:6.3f} {r['gain_betaH']:+7.3f} ({r['se_gain_betaH']:.3f})   {r['r_alpha']:7.2f} {r['bits_alpha']:6.3f} {r['gain_alpha']:+7.3f} ({r['se_gain_alpha']:.3f})   {r['total']:8.2f} {r['gain_total']:+6.2f} ({r['se_gain_total']:.2f}) {100*r['ess_below_50']:6.0f}%")
    cov = [np.mean([((B["below_" + p][B["trial"] == n] > .05) & (B["below_" + p][B["trial"] == n] < .95)).mean() for p in NAMES]) for n in (100, 200)]
    say(f"  Honesty check: the 90% ranges held the true value {100*cov[0]:.1f}% of the time after 100 trials and {100*cov[1]:.1f}% after 200 (should be 90).")
    say("\n2. What 100 trials of each game are worth, in trials of the standard game")
    for g in GN: r = get(tb, g, 100); say(f"  {g:36s} habit: {worth(tb, 'bits_betaH', r['bits_betaH']):>8s}   alpha: {worth(tb, 'bits_alpha', r['bits_alpha']):>8s}   all nine: {worth(tb, 'total', r['total']):>8s}")
    say("\n3. Winners, chosen on the first set of players, scored on the new ones")
    for lab, col in (("habit", "bits_betaH"), ("alpha", "bits_alpha"), ("all nine", "total")):
        for n in (100, 200):
            w = max((r for r in ta if r["trials"] == n), key=lambda r: r[col])["game"]; r = get(tb, w, n); gc = col.replace("bits_", "gain_") if "bits" in col else "gain_total"
            say(f"  {lab}, {n} trials: {w}: {r[col]:.3f} bits, {r[gc]:+.3f} (SE {r['se_' + gc]:.3f}) over the standard game")
    say("\n4. Can the game tell the models apart? (share of players whose own model gets the most support; guessing = 25%)")
    say(f"  {'game':36s} {'100 trials':>10s} {'200 trials':>10s}   at 200: " + " / ".join(MN) + "   people needed to show habit (80% power, 100 / 200 trials)   habit wrongly favored in NOVA players (200)")
    for g in GN:
        a, b = [next(r for r in mr if r["game"] == g and r["trials"] == n) for n in (100, 200)]; f = lambda v: "never" if v != v else f"{v:.0f}"
        say(f"  {g:36s} {100*a['right_all']:9.0f}% {100*b['right_all']:9.0f}%   " + " / ".join(f"{100*b['right_' + k]:.0f}%" for k in MN) + f"   {f(a['people_80'])} / {f(b['people_80'])}   {100*b['habit_wrongly_favored']:.0f}%")
    say("\n5. When the players break the reader's assumptions (habit; 200 trials)")
    for lab, tab in (("forced picks leave no habit", th), ("players have a choice kernel, not perseverance", tk)):
        say(f"  {lab}:")
        for g in dict.fromkeys(r["game"] for r in tab): r = get(tab, g, 200); say(f"    {g:36s} r {r['r_betaH']:.2f}   bits {r['bits_betaH']:+.3f}   gain over standard {r['gain_betaH']:+.3f} ({r['se_gain_betaH']:.3f})")
    say("\nlow ESS: share of players read with fewer than 50 effective draws; above about 10%, treat that game's numbers as rough.")
    say("Simulated players only. A game's gain here is a prediction for people, not a finding about them.")
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n"); print("\n".join(S)); print(f"\nDone in {(time.time()-t0)/60:.1f} min -> {out}/summary.txt")

if __name__ == "__main__": main()
