#!/usr/bin/env python3
"""The third Carnival (exploratory; simulated players only): which game tells the most about how a person judges the decks?

Written December 22, 2026, after scripts 72, 74 and 76. In those, nearly every player judged the decks in the same way, with
different settings, and the games were ranked mostly on habit. Here twelve kinds of player take part, and the reader has to
find out both the kind (the learning style) and the settings. No style is favored: before play each has a chance of 1 in 12.

The styles (settings with * are fitted to the 438 people of the replication sample; the others are my guesses, set so that the
players stay with a deck about as often as people do: section 6)
  averager        keeps a running average of each deck; losses can weigh more than wins (delta rule, prospect theory)
  win counter     cares how often a deck wins, not how much
  NOVA *          both: how much and how often; wins and losses teach at different speeds; decks left alone fade
  NOVA + habit *  the same, and is drawn to decks picked often before
  loss reactor *  ORL + alpha that stays or leaves differently after a win and after a loss
  explorer *      value, and a pull toward decks not tried lately (VSE)
  forgetter *     value and exploration that fade at one speed (EEF)
  reactor         looks only at the last card: win-stay, lose-shift
  scientist       tracks how sure it is about each deck (a Kalman filter) and explores what it is unsure about
  rememberer      judges by single past cards, the recent ones most (instance-based learning)
  extremes        an average, pulled by the best and the worst card seen
  no learning     likes some places on the table and repeats or alternates

The games (200 picks each, four decks)
  IGT, Soochow             one long game
  Drifting bandit          payoffs of all four drift slowly, no losses (as in Daw et al., 2006)
  Fresh Decks              eight rounds of 25 picks, new decks each round (Soochow payoffs); a round's money is x0.1, 0.3, 1 or 3.
                           The best game for the appraisal traits in script 76
  Mixed Decks              eight rounds; each round's decks are drawn at random from a large bank of decks
  Tuned Decks              eight rounds from the same bank, chosen before anyone plays to tell the most; the same for everyone

The scores
  whole     bits learned about the player, style and settings together: log2 of (probability of the choices under the true style
            and settings / their average probability before anything was known)
  style     the part about the style; 3.58 bits would be certainty. settings = whole - style
  right     how often the most likely style is the true one (guessing: 8.3%)
  new game  a check that needs no true style: after the game, how much better do we predict the same player's 100 picks in
            another game (the IGT; a drifting bandit)? In bits. Also when the reader has never heard of the player's style
Steps: tune (choose the Tuned Decks) -> explore (rank) -> confirm (new players).
Changed after a preview with 240 + 240 players (other machine, nothing kept): the Tuned Decks could only be chosen among random rounds
and did no better than Fresh Decks; now the rounds of Fresh Decks are among the candidates. A game that adapts to the player was
in the preview and was taken out: it is a project of its own.

What it cannot show: which styles people really have. A simulated player never gets bored, starts every round with a clean slate (people may carry lessons over), and takes no time to think.

Usage, from the project folder:
  ~/.venvs/datacheck/bin/python scripts/78_carnival3.py quick     # a few minutes; a test, saved apart
  ~/.venvs/datacheck/bin/python scripts/78_carnival3.py           # the full run
Writes output/carnival3/: summary.txt, games.csv, tuned.json, players_<step>.csv.gz, run.json. A finished step is skipped.
"""
import csv, ctypes, gzip, hashlib, json, multiprocessing as mp, os, platform, subprocess, sys, tempfile, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
T = 200; CP = [100, 200]; NR, RN = 8, 25; DR = 13                       # rounds, picks per round, rows of settings
# ------------------------------------------------------------------ the styles: bounds, and the group's mean and sd on the logit scale
A_ = ("A", 0, 1, -1.4, 1.5); AL = ("alpha", .01, 2, -1.0358, .6521); CC = ("c", 0, 5, -1.6, .8); Q_ = ("Q0", -5, 5, .3, .8)
NOVA = [("Arew", .01, 1, -.3174, 1.8129), ("Apun", .01, 1, -1.1512, 1.0242), ("Kprime", 0, 5, -2.4419, .8605), ("betaF", -10, 10, .3022, .3485),
        ("betaP", -10, 10, -.0621, .7656), ("alpha", .01, 2, -1.1529, .7879), ("Q0", -5, 5, .9505, 1.4447), ("D", 0, 1, 3.3308, 2.295)]
HABIT = [("Arew", .01, 1, .0339, 1.784), ("Apun", .01, 1, -.9369, .9155), ("Kprime", 0, 5, -2.3461, .7282), ("betaF", -10, 10, .2298, .287),
         ("betaP", -10, 10, -.0482, .7424), ("alpha", .01, 2, -1.2099, .5367), ("Q0", -5, 5, .9902, 1.2379), ("D", 0, 1, 3.326, 2.0329), ("betaH", -10, 10, .2717, .5005)]
REACT = [("Arew", .01, 1, -1.0538, 1.6925), ("Apun", .01, 1, -1.6816, 1.2316), ("Kprime", 0, 5, -2.5357, .7557), ("betaF", -10, 10, .2915, .4114),
         ("betaPw", -10, 10, -.0058, .7389), ("betaPl", -10, 10, -.1213, .5951), ("alpha", .01, 2, -.9461, .6948)]
VSE = [("theta", 0, 1, -1.2808, 1.5633), ("Delta", 0, 1, .3243, 1.4192), ("aE", 0, 1, -.8654, 2.2213), ("phi", -10, 10, .1109, .3255), ("beta", 0, 5, -1.6311, .8931)]
EEF = [("theta", 0, 1, -1.2353, 1.2819), ("lambda", 0, 1, -.0629, 1.2077), ("phi", -5, 5, .1196, .4966), ("beta", 0, 5, -1.6303, .4313)]
o, l = lambda g: np.ones_like(g[0]), lambda g: 0 * g[0]
C3 = lambda b: 3.0 ** b - 1
STYLES = [
 ("averager", 3, [A_, AL, ("lambda", 0, 5, -1.39, .8), CC], lambda g: [g[0], g[1], g[2], C3(g[3]), l(g), l(g), l(g)]),
 ("win counter", 6, NOVA[:3] + [("betaF", -10, 10, .5, .35)] + NOVA[4:5], lambda g: [g[0], g[1], 3.0 ** -g[2], g[3], g[4], g[4], o(g), l(g), o(g)]),
 ("NOVA", 0, NOVA, lambda g: [g[0], g[1], 3.0 ** -g[2], g[3], g[4], g[4], g[5], g[6], g[7]]),
 ("NOVA + habit", 0, HABIT, lambda g: [g[0], g[1], 3.0 ** -g[2], g[3], g[4], g[4], g[5], g[6], g[7], g[8]]),
 ("loss reactor", 0, REACT, lambda g: [g[0], g[1], 3.0 ** -g[2], g[3], g[4], g[5], g[6], l(g), o(g)]),
 ("explorer", 1, VSE, lambda g: [g[0], g[1], g[2], g[3], C3(g[4]), g[3]]),
 ("forgetter", 1, EEF, lambda g: [g[0], 1 - g[1], 1 - g[1], g[2], C3(g[3]), l(g)]),
 ("reactor", 2, [("stay_win", .01, .99, .4, 1.3), ("leave_loss", .01, .99, .4, 1.1)], lambda g: [g[0], g[1]]),
 ("scientist", 4, [AL, ("s2", .05, 20, -2.2, 1.1), ("q", 0, 1, -3.4, 1.3), Q_, CC, ("bU", -10, 10, .16, .25), ("bT", 0, 5, -2.2, 1.0)], lambda g: [g[0], g[1], g[2], g[3], C3(g[4]), g[5], g[6]]),
 ("rememberer", 5, [AL, ("d", 0, 4, -1.1, .8), Q_, CC, ("lambda", 0, 5, -1.39, .8)], lambda g: [g[0], g[1], g[2], C3(g[3]), g[4]]),
 ("extremes", 3, [A_, AL, ("wWorst", 0, 2, -.8, 1.0), ("wBest", 0, 2, -.8, 1.0), ("fade", 0, 1, 2.5, 1.5), ("c", 0, 5, -2.3, .8)], lambda g: [g[0], g[1], o(g), C3(g[5]), g[2], g[3], g[4]]),
 ("no learning", 6, NOVA[2:3] + [("betaP", -10, 10, .05, .77), ("b2", -5, 5, 0, .35), ("b3", -5, 5, 0, .35), ("b4", -5, 5, 0, .35)],
  lambda g: [o(g), o(g), 3.0 ** -g[0], l(g), g[1], g[1], o(g), l(g), o(g), l(g), g[2], g[3], g[4]])]
SN = [s[0] for s in STYLES]; NS = len(STYLES); KIND = [s[1] for s in STYLES]; LOG2S = np.log2(NS)
LO, HI, MU, SD = ([np.array([p[k] for p in s[2]], float) for s in STYLES] for k in (1, 2, 3, 4))
def natural(r, z): return LO[r] + (HI[r] - LO[r]) / (1 + np.exp(-(MU[r] + SD[r] * z)))
def canon(r, p): c = np.zeros((DR, len(p)), np.float32); q = np.stack(STYLES[r][3](p.T)); c[:len(q)] = q; return c

# ------------------------------------------------------------------ the C library
def build():
    src = os.path.join(HERE, "78_carnival3.c"); tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
    lib = os.path.join(tempfile.gettempdir(), f"carnival3_{tag}_{platform.machine()}.so")
    if not os.path.exists(lib):
        tmp = lib + f".{os.getpid()}"
        for extra in (["-march=native"], ["-mcpu=native"], []):
            r = subprocess.run(["cc", "-O3", "-ffast-math", "-shared", "-fPIC", *extra, src, "-o", tmp, "-lm"], capture_output=True, text=True)
            if r.returncode == 0: break
        else: sys.exit("The C part did not compile:\n" + r.stderr + "\nOn a Mac, run: xcode-select --install")
        os.replace(tmp, lib)
    return lib
_L = None
def lib():
    global _L
    if _L is None: _L = ctypes.CDLL(build()); _L.sim_round.restype = ctypes.c_double
    return _L
P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p); I32 = lambda a: np.ascontiguousarray(a, np.int32); F32 = lambda a: np.ascontiguousarray(a, np.float32); LG = ctypes.c_long
def loglik(r, c, x, ch, reset, cp):
    K = c.shape[1]; out = np.empty((len(cp), K), np.float32); c, x, ch, reset, cp = F32(c), F32(x), I32(ch), I32(reset), I32(cp)
    lib().ll_session(KIND[r], P_(c), LG(K), LG(K), P_(x), P_(ch), P_(reset), len(ch), P_(cp), len(cp), P_(out)); return out.astype(np.float64)
def play_round(r, c1, rnd, rng):
    n = rnd["n"]; cards, un, ch, xo = F32(rnd["cards"]), F32(rng.random(n)), np.empty(n, np.int32), np.empty(n, np.float32)
    lp = lib().sim_round(KIND[r], P_(F32(c1)), LG(1), P_(cards), int(rnd["drift"]), P_(un), n, P_(ch), P_(xo)); return ch, xo, lp

# ------------------------------------------------------------------ the games. A round: n picks and the cards (n x 4, net outcome in dollars / 100)
IGT = [[-.5, -1, -1.5, -2, -2.5] + [1]*5, [-11.5] + [1]*9, [.25, -.25, .25, -.25, 0] + [.5]*5, [-2] + [.5]*9]
SOO = [[2]*8 + [-10.5]*2, [1]*8 + [-6.5]*2, [-2]*8 + [10.5]*2, [-1]*8 + [6.5]*2]
def decks(P, n, rng, shuffle=True):
    P = np.array(P, float)[rng.permutation(4) if shuffle else slice(None)]
    return dict(n=n, drift=0, cards=np.stack([np.concatenate([rng.permutation(P[d]) for _ in range(-(-n // 10))])[:n] for d in range(4)], 1))
def drifting(n, rng):
    m = rng.uniform(20, 80, 4); out = np.empty((n, 4))
    for t in range(n): out[t] = np.clip(m + rng.normal(0, 4, 4), 1, 99); m = .9836 * m + (1 - .9836) * 50 + rng.normal(0, 2.8, 4)
    return dict(n=n, drift=1, cards=out / 50)
def bank_round(rng):
    """Four decks from the bank, ten cards each: a usual card, a rare one, and a value in the long run; the round has one stake."""
    D = []
    while len(D) < 4:
        usual = rng.choice([.25, .5, 1, 2]) * rng.choice([-1, 1]); k = int(rng.choice([1, 2, 3, 5])); value = rng.choice([-.5, -.25, 0, .25, .5]); rare = (10 * value - (10 - k) * usual) / k
        if abs(rare) <= 13 and abs(rare) > .01: D.append([usual] * (10 - k) + [rare] * k)
    return np.array(D) * rng.choice([.1, .3, 1, 3])
def candidates(rng, n): return [np.array(SOO, float) * s for s in (.1, .3, 1, 3)] + [bank_round(rng) for _ in range(n - 4)]     # Fresh Decks' rounds are always on offer
GN = ["IGT", "Soochow", "Drifting bandit", "Fresh Decks", "Mixed Decks", "Tuned Decks"]
def rounds_of(g, rng, tuned):
    if g == "IGT": return [decks(IGT, T, rng)]
    if g == "Soochow": return [decks(SOO, T, rng)]
    if g == "Drifting bandit": return [drifting(T, rng)]
    if g == "Fresh Decks": return [decks(np.array(SOO) * s, RN, rng) for s in rng.permutation([.1, .3, 1, 3] * 2)]
    if g == "Mixed Decks": return [decks(bank_round(rng), RN, rng) for _ in range(NR)]
    return [decks(P, RN, rng) for P in tuned]

# ------------------------------------------------------------------ reading one player back
W = {}
def init(seed, K1, K2, tuned):
    rng = np.random.default_rng([seed, 999]); W.update(seed=seed, K1=K1, K2=K2, tuned=tuned, base=[], e=[])
    for r in range(NS):
        z = rng.standard_normal((K1, len(MU[r]))); W["base"].append((z, canon(r, natural(r, z)), -.5 * (z ** 2).sum(1))); W["e"].append(rng.standard_normal((3, K2, len(MU[r]))))
def ess(lw): w = np.exp(lw - lw.max()); return w.sum() ** 2 / (w ** 2).sum()
def near(lw, z):
    b = 1.0
    while b > .02 and ess(b * lw) < 100: b *= .8
    w = np.exp(b * (lw - lw.max())); w /= w.sum(); mean = w @ z; d = z - mean; S = (d * w[:, None]).T @ d
    return mean, np.linalg.cholesky(1.8 * S + 1e-3 * np.eye(z.shape[1]))
def read_style(r, x, ch, reset, cp=CP):
    """Importance sampling, as in script 74, for one style: draws, their log-weights at each checkpoint, log of the average probability."""
    z, c, lpr = W["base"][r]; Z, C, LP, comps = [z], [c], [lpr], []; L = [loglik(r, c, x, ch, reset, cp)]
    def weights():
        zz, lp = np.concatenate(Z), np.concatenate(LP); q = np.exp(lp) * len(z) / len(zz)
        for mu, S in comps: u = np.linalg.solve(S, (zz - mu).T); q = q + np.exp(-.5 * (u ** 2).sum(0)) / np.prod(np.diag(S)) * W["K2"] / len(zz)
        return zz, np.concatenate(L, 1) + lp - np.log(q)
    for i, at in enumerate((0, -1, -1)):
        zz, lw = weights(); mu, S = near(lw[at], zz); comps.append((mu, S)); z2 = mu + W["e"][r][i] @ S.T
        Z.append(z2); C.append(canon(r, natural(r, z2))); LP.append(-.5 * (z2 ** 2).sum(1)); L.append(loglik(r, C[-1], x, ch, reset, cp))
    zz, lw = weights(); m = lw.max(1); return zz, np.concatenate(C, 1), lw, m + np.log(np.exp(lw - m[:, None]).mean(1))

# ------------------------------------------------------------------ one player
def one(i):
    """One player plays every game; what can the reader tell?"""
    r = i % NS; c1 = canon(r, natural(r, np.random.default_rng([W["seed"], i]).standard_normal((1, len(MU[r]))))); ztrue = np.random.default_rng([W["seed"], i]).standard_normal((1, len(MU[r])))[0]
    rng = np.random.default_rng([W["seed"], i, 900]); later = [play_round(r, c1, g, rng) for g in (decks(IGT, 100, rng), drifting(100, rng))]; z0 = np.zeros(100, int); rows = []
    lme = lambda v: v.max() + np.log(np.exp(v - v.max()).mean())
    before = [lme(np.array([lme(loglik(s, W["base"][s][1], x, ch, z0, [100])[0]) for s in range(NS)])) for ch, x, _ in later]
    for gi, g in enumerate(GN):
        rng = np.random.default_rng([W["seed"], i, gi]); ch, x, reset = [], [], []
        for rd in rounds_of(g, rng, W["tuned"]): a, b, _ = play_round(r, c1, rd, rng); ch.append(a); x.append(b); reset += [1] + [0] * (rd["n"] - 1)
        ch, x = np.concatenate(ch), np.concatenate(x); own = loglik(r, c1, x, ch, reset, CP)[:, 0]
        S = [read_style(s, x, ch, reset) for s in range(NS)]
        for a, n in enumerate(CP):
            lml = np.array([s[3][a] for s in S]); post = np.exp(lml - lml.max()); post /= post.sum(); whole = own[a] - lme(lml); lw = S[r][2][a]; q = np.exp(lw - lw.max()); q /= q.sum()
            below = np.array([q[S[r][0][:, k] < ztrue[k]].sum() for k in range(len(ztrue))])
            row = dict(i=i, style=r, game=gi, trial=n, whole=whole / np.log(2), style_bits=np.log2(max(post[r], 1e-12)) + LOG2S, right=int(post.argmax() == r), top=int(post.argmax()), p_top=post.max(),
                       ess=1 / (q ** 2).sum(), inside=int(((below > .05) & (below < .95)).sum()), settings_n=len(ztrue))
            for known, keep in (("", np.ones(NS, bool)), ("_unheard", np.arange(NS) != r)):          # predict the same player in two other games
                pr = post * keep; pr = pr / pr.sum(); parts = [[], []]
                for s in np.flatnonzero(pr > 1e-4):
                    w = np.exp(S[s][2][a] - S[s][2][a].max()); at = np.random.default_rng([W["seed"], i, gi, n, s]).choice(len(w), 300, p=w / w.sum())
                    for t, (c2, x2, _) in enumerate(later): parts[t].append(lme(loglik(s, S[s][1][:, at], x2, c2, z0, [100])[0]) + np.log(pr[s]))
                for t, b in enumerate(("igt", "drift")): v = np.array(parts[t]); row["new_" + b + known] = (v.max() + np.log(np.exp(v - v.max()).sum()) - before[t]) / np.log(2)
            if n == T: row["stay"] = float((ch[1:100] == ch[:99]).mean()); row["most"] = float(np.bincount(ch[:100], minlength=4).max() / 100); row["p_chosen"] = float(np.exp(loglik(r, c1, x, ch, reset, [100])[0, 0] / 100))
            else: row["stay"] = row["most"] = row["p_chosen"] = np.nan
            rows.append(row)
    return rows

# ------------------------------------------------------------------ Tuned Decks: the best eight rounds for everyone, chosen before anyone plays
def tune_one(job):
    k, bank, S, R = job; rng = np.random.default_rng([7800, k]); parts = [W["base"][r][1][:, :R] for r in range(NS)]; out = np.empty((S, NS * R), np.float32); reset = np.zeros(RN, int)
    for s in range(S):
        r = s % NS; ch, x, _ = play_round(r, parts[r][:, s:s+1], decks(bank, RN, rng), rng)
        for q in range(NS): out[s, q * R:(q + 1) * R] = loglik(q, parts[q], x, ch, reset, [RN])[0]
    return k, out
def tune(cores, ncand, S, R):
    rng = np.random.default_rng(7801); bank = candidates(rng, ncand - 4) + candidates(rng, 4); LL = [None] * ncand
    with mp.get_context("spawn").Pool(cores, init, (7802, max(R, S), 10, None)) as pool:
        for k, m in pool.imap_unordered(tune_one, [(k, bank[k], S, R) for k in range(ncand)]): LL[k] = m
    me = (np.arange(S) % NS) * R + np.arange(S); have = np.zeros_like(LL[0]); picked, bits = [], []
    for _ in range(NR):
        v = []
        for k in range(ncand): L = have + LL[k]; mx = L.max(1, keepdims=True); v.append(np.mean(L[np.arange(S), me] - mx[:, 0] - np.log(np.exp(L - mx).mean(1))) / np.log(2) if k not in picked else -1)
        b = int(np.argmax(v)); picked.append(b); bits.append(float(v[b])); have = have + LL[b]
    return dict(rounds=[bank[k].tolist() for k in picked], bits=bits, candidates=ncand, players=S, settings=NS * R)

# ------------------------------------------------------------------ checks
def check(seed):
    """The reader (vector C) must give the player's own log-probability (scalar C, written apart), and a plain Python version too."""
    init(seed, 400, 100, None); worst = [0.0, 0.0]
    for r in range(NS):
        for i in range(12):
            rng = np.random.default_rng([seed, r, i]); p = natural(r, rng.standard_normal((1, len(MU[r])))); c = canon(r, p); rd = [decks(IGT, 50, rng), decks(bank_round(rng), 25, rng), drifting(25, rng)][i % 3]; ch, x, lp = play_round(r, c, rd, rng)
            v = loglik(r, c, x, ch, np.zeros(rd["n"], int), [rd["n"]])[0, 0]; worst[0] = max(worst[0], abs(v - lp)); worst[1] = max(worst[1], abs(v - slow(STYLES[r][0], dict(zip([q[0] for q in STYLES[r][2]], p[0])), ch, x)))
    return worst
def slow(name, g, ch, x):
    """Every style once more, in plain Python, straight from its description."""
    ll = 0.0; sg = lambda v: 1.0 if v > 1e-6 else -1.0 if v < -1e-6 else 0.0; bend = lambda v, a: sg(v) * abs(v) ** a if abs(v) > 1e-6 else 0.0; C = 3 ** g.get("c", g.get("beta", 0)) - 1; Z = np.zeros
    Ev, EF, PS, PW, PL, N = Z(4) + (g["Q0"] if name.startswith("NOVA") else 0), Z(4), Z(4), Z(4), Z(4), Z(4); Ex = Z(4) + (g["phi"] if name == "explorer" else 0); Q, m, v = Z(4), Z(4) + g.get("Q0", 0), np.ones(4); worst, best = Z(4), Z(4); past = [[] for _ in range(4)]
    for t, (j, o) in enumerate(zip(ch, x.astype(float))):
        if name == "averager": V = C * Q
        elif name == "extremes": V = C * (Q + g["wWorst"] * worst + g["wBest"] * best)
        elif name == "win counter": V = EF * g["betaF"] + PS * g["betaP"]
        elif name in ("NOVA", "NOVA + habit"): V = Ev + EF * g["betaF"] + PS * g["betaP"] + N * g.get("betaH", 0) / 100
        elif name == "loss reactor": V = Ev + EF * g["betaF"] + PW * g["betaPw"] + PL * g["betaPl"]
        elif name in ("explorer", "forgetter"): V = C * (Q + Ex)
        elif name == "scientist": V = C * m + g["bU"] * np.sqrt(v) + g["bT"] * m / np.sqrt(v.sum())
        elif name == "rememberer":
            V = Z(4)
            for d in range(4): w = [(t + 1) ** -g["d"]] + [(t - s) ** -g["d"] for s, _ in past[d]]; V[d] = C * np.dot(w, [g["Q0"]] + [u for _, u in past[d]]) / sum(w)
        elif name == "no learning": V = np.array([0, g["b2"], g["b3"], g["b4"]]) + PS * g["betaP"]
        if name == "reactor":
            stay = None if t == 0 else (g["stay_win"] if x[t-1] >= -1e-6 else 1 - g["leave_loss"]); ll += np.log(.25 if t == 0 else stay if j == ch[t-1] else (1 - stay) / 3)
        else: p = np.exp(V - V.max()); ll += np.log(p[j] / p.sum())
        s, win = sg(o), sg(o) >= 0; keep = 3 ** -g.get("Kprime", 0); others = [d for d in range(4) if d != j]; past[j].append((t, bend(o, g["alpha"]) * (g.get("lambda", 1) if s < 0 else 1) if "alpha" in g else 0))
        if "Arew" in g:
            a, b = (g["Arew"], g["Apun"]) if win else (g["Apun"], g["Arew"]); EF[others] += b * (-s / 3 - EF[others]); EF[j] += a * (s - EF[j])
            if "alpha" in g: Ev[others] *= g.get("D", 1); Ev[j] += a * (bend(o, g["alpha"]) - Ev[j])
        PS *= keep; PS[j] = keep; PW *= keep; PL *= keep; PW[j], PL[j] = (keep, 0) if win else (0, keep); N[j] += 1
        if name in ("explorer", "forgetter"):
            dl, ae = (g["Delta"], g["aE"]) if name == "explorer" else (1 - g["lambda"], 1 - g["lambda"]); Q *= dl; Q[j] += bend(o, g["theta"]); Ex += ae * (g["phi"] - Ex); Ex[j] = 0
        if name in ("averager", "extremes"): u = past[j][-1][1]; worst *= g.get("fade", 0); best *= g.get("fade", 0); Q[j] += g["A"] * (u - Q[j]); worst[j] = min(worst[j], u); best[j] = max(best[j], u)
        if name == "scientist": k = v[j] / (v[j] + g["s2"]); m[j] += k * (bend(o, g["alpha"]) - m[j]); v[j] *= 1 - k; v += g["q"]
    return ll

# ------------------------------------------------------------------ running and reporting
def read(f):
    with gzip.open(f, "rt") as h: d = list(csv.reader(h))
    return {k: np.array(v, float) for k, v in zip(d[0], zip(*d[1:]))}
def run_step(step, seed, N, cores, out, K, tuned):
    f = os.path.join(out, f"players_{step}.csv.gz")
    if os.path.exists(f): print(f"{step}: already done, reading {f}", flush=True); return read(f)
    t0 = time.time(); rows = []; every = max(1, N // 20)
    with mp.get_context("spawn").Pool(cores, init, (seed, *K, tuned)) as pool:
        for n, r in enumerate(pool.imap_unordered(one, range(N)), 1):
            rows += r
            if n % every == 0 or n == N: el = (time.time() - t0) / 60; print(f"  {step}: {n}/{N} players ({el:.1f} min, about {el / n * (N - n):.0f} left)", flush=True)
    rows.sort(key=lambda r: (r["trial"], r["game"], r["i"])); tmp = f + ".part"
    with gzip.open(tmp, "wt", newline="") as h: w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    os.replace(tmp, f); return read(f)
ms = lambda v: (v.mean(), v.std(ddof=1) / np.sqrt(len(v)))
SC = ["whole", "style_bits", "right", "new_igt", "new_drift", "new_igt_unheard", "new_drift_unheard"]
def table(d, n): return {g: {k: d[k][(d["game"] == gi) & (d["trial"] == n)] for k in SC + ["style", "top", "i"]} for gi, g in enumerate(GN)}

def main():
    quick = "quick" in sys.argv; out = os.path.join(ROOT, "output", "carnival3" + ("_quick" if quick else "")); os.makedirs(out, exist_ok=True); cores = max(1, (os.cpu_count() or 2) - 2); t0 = time.time(); build()
    N, K, TU = (48, (3000, 1000), (16, 60, 60)) if quick else (2400, (12000, 4000), (160, 300, 500)); s1, s2 = 7811, 7812
    code = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest() for f in ("78_carnival3.py", "78_carnival3.c")}
    info = dict(players=N, draws=K, tune=TU, seeds=dict(explore=s1, confirm=s2, tune=[7800, 7801, 7802], check=7803), games=GN, styles=SN, code=code)
    f = os.path.join(out, "run.json")
    if os.path.exists(f):
        old = json.load(open(f))
        if old["code"] != code: sys.exit(f"{out} holds results of another version of this script. Move that folder away first.")
    else: json.dump(dict(info, started=time.strftime("%Y-%m-%d %H:%M"), cores=cores), open(f, "w"), indent=1)
    w = check(7803); print(f"checks: reader against player {w[0]:.5f}, against plain Python {w[1]:.5f} (largest differences in log-probability)", flush=True)
    if max(w) > .01: sys.exit("The checks failed. Nothing was run.")
    f = os.path.join(out, "tuned.json")
    if not os.path.exists(f): td = tune(cores, *TU); json.dump(td, open(f, "w")); print(f"tuned decks chosen ({(time.time()-t0)/60:.1f} min)", flush=True)
    td = json.load(open(f)); tuned = [np.array(r) for r in td["rounds"]]
    A, D = run_step("explore", s1, N, cores, out, K, tuned), run_step("confirm", s2, N, cores, out, K, tuned)
    S = []; say = lambda s="": (S.append(s), print(s, flush=True)); rowsG = []
    say(f"THE THIRD CARNIVAL ({'a quick test: ignore the numbers' if quick else 'full run'}) {time.strftime('%Y-%m-%d %H:%M')}")
    say(f"{NS} learning styles, {N} simulated players to explore ({N // NS} of each style) and {N} new ones to confirm; every player plays every game")
    say(f"checks passed: the reader gives the player's own log-probability (largest difference {w[0]:.5f}) and that of a plain Python version ({w[1]:.5f})")
    for n in (200, 100):
        t = table(D, n); say(f"\n{'1' if n == 200 else '2'}. What {n} picks tell us (new players). Bits; SE of the difference with Fresh Decks in brackets")
        say(f"  {'game':22s} {'whole player':>22s} {'style (max 3.58)':>20s} {'settings':>9s} {'right style':>12s} {'then predicts IGT':>19s} {'drifting bandit':>17s}")
        for g in sorted(GN, key=lambda g: -t[g]["whole"].mean()):
            v = t[g]; df = lambda k: ms(v[k] - t["Fresh Decks"][k]); a, b, c, e = df("whole"), df("style_bits"), df("new_igt"), df("new_drift")
            say(f"  {g:22s} {v['whole'].mean():6.2f} {a[0]:+6.2f} ({a[1]:.2f}) {v['style_bits'].mean():6.2f} {b[0]:+5.2f} ({b[1]:.2f}) {(v['whole']-v['style_bits']).mean():8.2f} {100*v['right'].mean():11.0f}% {v['new_igt'].mean():9.2f} ({c[1]:.2f}) {v['new_drift'].mean():11.2f} ({e[1]:.2f})")
            rowsG.append(dict(step="confirm", trials=n, game=g, **{k: v[k].mean() for k in SC}, **{"gain_" + k: ms(v[k] - t["Fresh Decks"][k])[0] for k in SC}, **{"se_gain_" + k: ms(v[k] - t["Fresh Decks"][k])[1] for k in SC}))
    say("\n3. Winners, chosen on the first players, scored on the new ones (200 picks)")
    a, b = table(A, 200), table(D, 200)
    for k, lab in (("whole", "whole player"), ("style_bits", "style"), ("new_igt", "predicting the IGT"), ("new_drift", "predicting a drifting bandit")):
        g = max(GN, key=lambda g: a[g][k].mean()); m, s = ms(b[g][k] - b["Fresh Decks"][k]); say(f"  {lab:30s} {g:16s} {b[g][k].mean():6.2f} bits ({m:+.2f} on Fresh Decks, SE {s:.2f})")
    say("\n4. Which styles can be told apart? Right after 200 picks, and what they are mistaken for most (in the game best at styles)")
    bestS = max(GN, key=lambda g: b[g]["style_bits"].mean()); say(f"  {'style':14s} {'IGT':>5s} {'Soochow':>8s} {'Fresh':>6s} {'Tuned':>6s} {'Mixed':>6s}   mistaken for (in {bestS})")
    for r, s in enumerate(SN):
        q = lambda g: 100 * b[g]["right"][b[g]["style"] == r].mean(); top = b[bestS]["top"][b[bestS]["style"] == r].astype(int); c = np.bincount(top, minlength=NS) / len(top); c[r] = 0; m = np.argsort(-c)[:2]
        say(f"  {s:14s} {q('IGT'):4.0f}% {q('Soochow'):7.0f}% {q('Fresh Decks'):5.0f}% {q('Tuned Decks'):5.0f}% {q('Mixed Decks'):5.0f}%   " + ", ".join(f"{SN[k]} {100*c[k]:.0f}%" for k in m if c[k] > 0))
    say("\n5. If the reader has never heard of the player's style: bits gained in predicting the same player elsewhere (200 picks)")
    for g in GN: say(f"  {g:22s} IGT {b[g]['new_igt_unheard'].mean():6.2f} (heard of it: {b[g]['new_igt'].mean():.2f})   drifting bandit {b[g]['new_drift_unheard'].mean():6.2f} ({b[g]['new_drift'].mean():.2f})")
    say("\n6. Do the players look like people? The first 100 picks of the IGT: share of picks that stay with the last deck (sd across players), share on the favorite deck, average chance of the pick")
    for r, s in enumerate(SN):
        m = (D["game"] == 0) & (D["trial"] == 200) & (D["style"] == r); say(f"  {s:14s} stays {100*D['stay'][m].mean():3.0f}% (sd {100*D['stay'][m].std():2.0f})   favorite {100*D['most'][m].mean():3.0f}%   chance {np.exp(np.log(D['p_chosen'][m]).mean()):.2f}")
    m = (D["game"] == 0) & (D["trial"] == 200); say(f"  {'all players':14s} stays {100*D['stay'][m].mean():3.0f}% (sd {100*D['stay'][m].std():2.0f})   favorite {100*D['most'][m].mean():3.0f}%   chance {np.exp(np.log(D['p_chosen'][m]).mean()):.2f}")
    f = os.path.join(ROOT, "centaur", "centaur70b_scores.csv")
    if os.path.exists(f):
        P = {}
        for r in csv.DictReader(open(f)): P.setdefault((r["sample"], r["subj"]), {})[int(r["trial"])] = int(r["deck"])
        X = np.array([[p[t] for t in range(1, 101)] for p in P.values()]); st = (X[:, 1:] == X[:, :-1]).mean(1); fv = np.stack([(X == d).mean(1) for d in range(1, 5)]).max(0); say(f"  {'real people':14s} stays {100*st.mean():3.0f}% (sd {100*st.std():2.0f})   favorite {100*fv.mean():3.0f}%   ({len(X)} people, the ones Centaur never saw)")
    say("\n7. Honesty checks"); d = D; m = d["trial"] == 200
    say(f"  the 90% ranges held the true setting {100*d['inside'].sum()/d['settings_n'].sum():.1f}% of the time (should be 90)")
    for lo, hi in ((.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
        k = (d["p_top"] >= lo) & (d["p_top"] < hi)
        if k.sum() > 20: say(f"  when the reader was {100*lo:.0f} to {min(100*hi,100):.0f}% sure of a style (on average {100*d['p_top'][k].mean():.0f}%), it was right {100*d['right'][k].mean():.0f}% of the time ({int(k.sum())} readings)")
    say(f"  fewer than 50 effective draws: at most {100*max((d['ess'][m & (d['game'] == g)] < 50).mean() for g in range(len(GN))):.1f}% of players in a game (above about 10%, treat it as rough)")
    say(f"  tuned decks: bits expected after each round, when they were chosen: " + ", ".join(f"{v:.1f}" for v in td["bits"]))
    say("\nSimulated players only. A gain here is a prediction for people, not a finding about them.")
    with open(os.path.join(out, "games.csv"), "w", newline="") as h: w_ = csv.DictWriter(h, fieldnames=list(rowsG[0])); w_.writeheader(); w_.writerows(rowsG)
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n"); print(f"\nDone in {(time.time()-t0)/60:.1f} min -> {out}/summary.txt")

if __name__ == "__main__": main()
