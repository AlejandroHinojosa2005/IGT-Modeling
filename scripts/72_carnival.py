#!/usr/bin/env python3
"""The Carnival (exploratory; uses no participant data): which version of the Iowa Gambling Task tells us the most
about the person playing it, and above all about habit (betaH)?

Every game is one change, or a mix of changes, to the standard task (plan: "Variant design: one change at a time"):
  payoffs   standard (Bechara), equal value (every deck nets 0), Soochow (good decks lose often, bad decks rarely)
  reversal  after trial 50, decks A and C trade payoffs, and so do B and D
  forced    on 20 of the 100 trials the game picks the deck (5 times each) and shows no outcome
  feedback  the outcomes of all four decks are shown on every trial
All 3 x 2 x 2 x 2 = 24 mixes are played, 100 trials each, plus the standard task with 200 trials.

How a game is scored. Players are simulated from NOVA + habit (script 66), with parameters drawn from the group prior
fitted to the replication sample. The game is then "read back": the same prior, K draws, each weighted by how well it
explains the player's choices (exact Bayesian reading, by importance sampling). For each game:
  r_betaH      correlation, across players, of the true betaH and the one read from the choices (1 = perfect)
  bits_betaH   information the choices give about one person's betaH, in bits (a lower bound; 20 equal bins)
  bits_total   information about all nine parameters together (lower and upper bound; the truth lies between)
The same people play every game, so games are compared person by person.
Steps: checks -> explore (rank the games) -> confirm (the same scores on NEW players: no winner's curse) -> robust
(players who break the reader's assumptions; the reader does not know).

What this cannot show: a simulator gains only through mechanisms it contains. The rules for forced trials and for the
outcomes of decks not chosen are assumptions, not findings (see the .c file); "robust" tests two of them.

Usage, from the project folder:
  ~/.venvs/datacheck/bin/python scripts/72_carnival.py quick     # a few minutes; a test, saved apart
  ~/.venvs/datacheck/bin/python scripts/72_carnival.py           # the full run
Writes output/carnival/: summary.txt, games.csv, effects.csv, players_<step>.csv, run.json. A finished step is
skipped when the script is started again.
"""
import csv, ctypes, hashlib, itertools, json, multiprocessing as mp, os, platform, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
NAMES = ["Arew", "Apun", "Kprime", "betaF", "betaP", "alpha", "Q0", "D", "betaH"]
LO = np.array([.01, .01, 0, -10, -10, .01, -5, 0, -10]); HI = np.array([1, 1, 5, 10, 10, 2, 5, 1, 10.])
# Group prior on the logit scale: mean over the ten folds of mu and sigma in
# output/pooled/cv/replication438/nova_habit_foldXX.rds (script 66b)
MU = np.array([0.0339, -0.9369, -2.3461, 0.2298, -0.0482, -1.2099, 0.9902, 3.326, 0.2717])
SD = np.array([1.784, 0.9155, 0.7282, 0.287, 0.7424, 0.5367, 1.2379, 2.0329, 0.5005])
# The second kind of player (robust): NOVA with a choice kernel (script 68), nova_kernel_foldXX.rds, same source
KLO = np.array([.01, .01, -10, .01, -5, 0, -10, 0, -10]); KHI = np.array([1, 1, 10, 2, 5, 1, 10, 1, 10.])
KMU = np.array([0.1215, -0.6722, 0.1355, -1.283, 1.0384, 3.4713, 0.2758, 0.4365, 0.0081])
KSD = np.array([1.6967, 0.8327, 0.2572, 0.2703, 1.0431, 1.8173, 0.3783, 1.1902, 0.5274])

PAY = {  # net outcome of ten cards of each deck, in dollars (Soochow: Chiu et al., 2008, five cards, twice)
    "standard": [[100-150, 100-200, 100-250, 100-300, 100-350] + [100]*5, [100-1250] + [100]*9,
                 [50-25, 50-75, 50-25, 50-75, 50-50] + [50]*5, [50-250] + [50]*9],
    "equal":    [[100-100, 100-150, 100-200, 100-250, 100-300] + [100]*5, [100-1000] + [100]*9,
                 [50-50, 50-75, 50-100, 50-125, 50-150] + [50]*5, [50-500] + [50]*9],
    "soochow":  [[200]*8 + [-1050]*2, [100]*8 + [-650]*2, [-200]*8 + [1050]*2, [-100]*8 + [650]*2]}
FACTORS = ["reversal", "forced", "feedback"]
GAMES = [dict(pay=p, reversal=a, forced=b, feedback=c, T=100) for p in PAY for a in (0, 1) for b in (0, 1) for c in (0, 1)]
GAMES.append(dict(pay="standard", reversal=0, forced=0, feedback=0, T=200))
def name(g):
    parts = [g["pay"]] + [f for f in FACTORS if g[f]] + (["200 trials"] if g["T"] == 200 else [])
    return " + ".join(parts)
SINGLE = ["standard", "equal", "soochow", "standard + reversal", "standard + forced", "standard + feedback", "standard + 200 trials"]
BINS = 20; EPS = 0.02

def to_par(z, lo=LO, hi=HI): return lo + (hi - lo) / (1 + np.exp(-z))

# ------------------------------------------------------------------ the C library
def build():
    src = os.path.join(HERE, "72_carnival.c")
    tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
    lib = os.path.join(tempfile.gettempdir(), f"carnival_{tag}_{platform.machine()}.so")
    if not os.path.exists(lib):
        tmp = lib + f".{os.getpid()}"
        for extra in (["-march=native"], ["-mcpu=native"], []):
            r = subprocess.run(["cc", "-O3", "-ffast-math", "-shared", "-fPIC", *extra, src, "-o", tmp, "-lm"], capture_output=True, text=True)
            if r.returncode == 0: break
        else: sys.exit("The C part did not compile:\n" + r.stderr + "\nOn a Mac, run: xcode-select --install")
        os.replace(tmp, lib)
    return lib
_L = None
def ll_many(par, x, choice, forced, full, cp):
    """par: K x 9. Returns checkpoints x K log-likelihoods."""
    p = np.ascontiguousarray(par.T, dtype=np.float32); return ll_raw(p, x, choice, forced, full, cp)
def ll_raw(p, x, choice, forced, full, cp):
    global _L
    if _L is None: _L = ctypes.CDLL(build())
    K = p.shape[1]; out = np.empty((len(cp), K), np.float32)
    f = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
    x = np.ascontiguousarray(x, np.float32); c = np.ascontiguousarray(choice, np.int32); fo = np.ascontiguousarray(forced, np.int32); cpa = np.array(cp, np.int32)
    _L.carnival_ll(f(p, ctypes.c_float), ctypes.c_long(K), f(x, ctypes.c_float), f(c, ctypes.c_int), f(fo, ctypes.c_int),
                   len(c), int(full), f(cpa, ctypes.c_int), len(cp), f(out, ctypes.c_float))
    return out

# ------------------------------------------------------------------ the players
def play(rng, g, par, kind="nova"):
    """One player, one game. kind: nova; kernel (choice kernel in place of perseverance); nocount (forced trials
    leave no trace in habit or perseverance); halffb (outcomes of decks not chosen are learned at half the rate)."""
    T = g["T"]; pay = np.array(PAY[g["pay"]], float) / 100
    cards = np.stack([np.concatenate([rng.permutation(pay[d]) for _ in range(T // 10)]) for d in range(4)])
    forced = np.zeros(T, int); fdeck = np.zeros(T, int)
    if g["forced"]:
        where = rng.choice(np.arange(10, T), 20, replace=False); forced[where] = 1; fdeck[where] = rng.permutation(np.repeat(np.arange(4), 5))
    unif = rng.random(T)
    if kind == "kernel": Arew, Apun, bF, al, Q0, D, bH, rho, bT = par; keep = 1 - rho; bP = bT
    else: Arew, Apun, Kp, bF, bP, al, Q0, D, bH = par; keep = 3.0 ** -Kp
    Ev = np.full(4, Q0); EF = np.zeros(4); PS = np.zeros(4); H = np.zeros(4); drawn = np.zeros(4, int)
    x = np.zeros((T, 4)); ch = np.zeros(T, int); lp = np.zeros(T)
    for t in range(T):
        src = np.array([2, 3, 0, 1]) if g["reversal"] and t >= 50 else np.arange(4)   # whose cards each deck deals now
        x[t] = cards[src, drawn]
        if forced[t]: j = fdeck[t]
        else:
            V = Ev + EF * bF + PS * bP + H * bH; p = np.exp(V - V.max()); p /= p.sum()
            j = min(int(np.searchsorted(np.cumsum(p), unif[t])), 3); lp[t] = np.log(p[j])
            shown = range(4) if g["feedback"] else [j]
            if not g["feedback"]:
                s = np.sign(x[t, j]); un = Apun if x[t, j] >= 0 else Arew
                for d in range(4):
                    if d != j: Ev[d] *= D; EF[d] += un * (-s / 3 - EF[d])
            for d in shown:
                v = x[t, d]; s = np.sign(v); a = Arew if v >= 0 else Apun
                if kind == "halffb" and d != j: a = a / 2
                Ev[d] += a * (s * abs(v) ** al - Ev[d]); EF[d] += a * (s - EF[d])
            drawn[list(shown)] += 1
        ch[t] = j
        if not (forced[t] and kind == "nocount"):
            PS *= keep
            if kind == "kernel": PS[j] += rho
            else: PS[j] = keep
            H[j] += 0.01
    return x, ch, forced, lp

# ------------------------------------------------------------------ reading one player back
W = {}
def init(K, seed, step):
    rng = np.random.default_rng([seed, 999]); z = rng.standard_normal((K, 9))
    W.update(par=np.ascontiguousarray(to_par(MU + SD * z).T, np.float32), z=z.astype(np.float32), seed=seed, step=step, K=K)
    from statistics import NormalDist
    W["edges"] = np.array([NormalDist().inv_cdf(i / BINS) for i in range(1, BINS)])
    W["bin"] = np.stack([np.searchsorted(W["edges"], z[:, i]) for i in range(9)]).astype(np.int8)

def one(job):
    i, gi, kind = job; g = GAMES[gi]; cp = [25, 50, 75, 100] + ([150, 200] if g["T"] == 200 else [])
    r1 = np.random.default_rng([W["seed"], i]); z = r1.standard_normal(9)            # the same person in every game
    rng = np.random.default_rng([W["seed"], i, gi])
    if kind == "kernel": par = to_par(KMU + KSD * z, KLO, KHI); truth = par[6]; ztrue = None
    else: par = to_par(MU + SD * z); truth = par[8]; ztrue = z
    x, ch, fo, lp = play(rng, g, par, kind)
    L = ll_raw(W["par"], x, ch, fo, g["feedback"], cp).astype(np.float64)
    rows = []
    for c, n in enumerate(cp):
        m = L[c].max(); w = np.exp(L[c] - m); s = w.sum(); q = w / s
        row = dict(i=i, game=gi, kind=kind, trial=n, ess=1 / (q ** 2).sum(), true_betaH=truth)
        mean = q @ W["par"].T.astype(np.float64)
        for a, b in enumerate(NAMES): row["est_" + b] = mean[a]
        zb = (np.log((truth + 10) / (10 - truth)) - MU[8]) / SD[8]                    # true betaH on the prior's scale
        zz = ztrue if ztrue is not None else np.r_[np.full(8, np.nan), zb]
        for a, b in enumerate(NAMES):
            if np.isnan(zz[a]): row["bits_" + b] = np.nan; row["true_" + b] = np.nan; continue
            k = int(np.searchsorted(W["edges"], zz[a])); post = q[W["bin"][a] == k].sum()
            row["bits_" + b] = np.log2(BINS * ((1 - EPS) * post + EPS / BINS)); row["true_" + b] = truth if b == "betaH" else par[a]
        if kind == "nova":
            lt = lp[:n].sum()
            row["total_lo"] = (lt - np.log((s + np.exp(lt - m)) / (W["K"] + 1)) - m) / np.log(2)
            row["total_hi"] = (lt - np.log(s / W["K"]) - m) / np.log(2)
        else: row["total_lo"] = row["total_hi"] = np.nan
        rows.append(row)
    return rows

def run_step(step, N, K, seed, jobs, cores, out):
    f = os.path.join(out, f"players_{step}.csv")
    if os.path.exists(f): print(f"{step}: already done, reading {f}"); return read(f)
    t0 = time.time(); rows = []; every = max(1, len(jobs) // 20)
    with mp.get_context("spawn").Pool(cores, init, (K, seed, step)) as pool:
        for n, r in enumerate(pool.imap_unordered(one, jobs, chunksize=4), 1):
            rows += r
            if n % every == 0:
                el = time.time() - t0; print(f"  {step}: {n}/{len(jobs)} games played ({el/60:.1f} min, about {el/n*(len(jobs)-n)/60:.0f} left)", flush=True)
    rows.sort(key=lambda r: (r["kind"], r["game"], r["i"], r["trial"]))
    with open(f + ".tmp", "w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0])); w.writeheader()
        for r in rows: w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    os.replace(f + ".tmp", f); return read(f)
def read(f):
    d = list(csv.reader(open(f))); h = d[0]; c = list(zip(*d[1:]))
    return {k: (np.array(v) if k == "kind" else np.array(v, float)) for k, v in zip(h, c)}

# ------------------------------------------------------------------ checks
def checks():
    rng = np.random.default_rng(72); worst = 0
    for gi, g in enumerate(GAMES):
        for _ in range(4):
            par = to_par(MU + SD * rng.standard_normal(9)); x, ch, fo, lp = play(rng, g, par)
            worst = max(worst, abs(ll_many(par[None], x, ch, fo, g["feedback"], [g["T"]])[0, 0] - lp.sum()))
    assert worst < 0.02, worst
    for p, want in (("standard", [-250, -250, 250, 250]), ("equal", [0]*4), ("soochow", [-500, -500, 500, 500])):
        assert [sum(d) for d in PAY[p]] == want and all(len(d) == 10 for d in PAY[p])
    return f"checks passed: the reader gives the simulator's log-probability in all {len(GAMES)} games (largest difference {worst:.4f})"

# ------------------------------------------------------------------ summaries
def pick(d, gi, kind="nova", trial=None):
    trial = trial or GAMES[gi]["T"]; return (d["game"] == gi) & (d["kind"] == kind) & (d["trial"] == trial)
def table(d, step, kind="nova", games=None):
    base = pick(d, 0, kind); out = []
    for gi in (games if games is not None else range(len(GAMES))):
        m = pick(d, gi, kind); b = d["bits_betaH"][m]; diff = b - d["bits_betaH"][base]
        out.append(dict(step=step, kind=kind, game=name(GAMES[gi]), n=int(m.sum()), r_betaH=np.corrcoef(d["true_betaH"][m], d["est_betaH"][m])[0, 1],
            bits_betaH=b.mean(), se_betaH=b.std(ddof=1) / len(b)**.5, gain_vs_standard=diff.mean(), se_gain=diff.std(ddof=1) / len(b)**.5,
            total_lo=d["total_lo"][m].mean(), total_hi=d["total_hi"][m].mean(), ess_median=np.median(d["ess"][m]), ess_below_50=(d["ess"][m] < 50).mean(),
            **{"r_" + p: (np.corrcoef(d["true_" + p][m], d["est_" + p][m])[0, 1] if kind == "nova" else np.nan) for p in NAMES[:8]}))
    return out
def effects(d, step):
    """Do changes add up? Interaction of two changes = both - first - second + neither, person by person."""
    out = []; idx = {(g["pay"], g["reversal"], g["forced"], g["feedback"]): i for i, g in enumerate(GAMES) if g["T"] == 100}
    rng = np.random.default_rng(720)
    for col in ("bits_betaH", "total_lo"):
        v = {k: d[col][pick(d, i)] for k, i in idx.items()}; n = len(v[("standard", 0, 0, 0)])
        boot = rng.integers(0, n, (500, n))
        def add(label, both, a, b, none):
            z = both - a - b + none; e = z.mean(); se = z.std(ddof=1) / n**.5
            lg = lambda ix: (np.log2(both[ix].mean()) - np.log2(a[ix].mean()) - np.log2(b[ix].mean()) + np.log2(none[ix].mean()))
            with np.errstate(invalid="ignore", divide="ignore"): L = lg(slice(None)); Ls = np.nanstd([lg(ix) for ix in boot])
            out.append(dict(step=step, measure=col, effect=label, extra_bits=e, se=se, z=e / se if se else np.nan, log2_ratio=L, se_log2=Ls,
                verdict=("more than the sum" if e > 1.96*se else "less than the sum" if e < -1.96*se else "no clear departure from adding up")))
        for p in PAY:
            for a, b in itertools.combinations(range(3), 2):
                k = lambda s, t: (p, *[s if q == a else t if q == b else 0 for q in range(3)])
                add(f"{p}: {FACTORS[a]} x {FACTORS[b]}", v[k(1, 1)], v[k(1, 0)], v[k(0, 1)], v[k(0, 0)])
        for p in ("equal", "soochow"):
            for a in range(3):
                e = tuple(int(q == a) for q in range(3)); o = (0, 0, 0)
                add(f"{p} payoffs x {FACTORS[a]}", v[(p, *e)], v[(p, *o)], v[("standard", *e)], v[("standard", *o)])
    return out

def main():
    quick = "quick" in sys.argv[1:]; out = os.path.join(ROOT, "output", "carnival" + ("_quick" if quick else "")); os.makedirs(out, exist_ok=True)
    N, NR, K = (40, 40, 50_000) if quick else (2000, 1000, 1_000_000)
    cores = max(1, (os.cpu_count() or 2) - 2); build(); t0 = time.time(); msg = checks(); print(msg, flush=True)
    conf = dict(N=N, N_robust=NR, K=K, seeds=dict(explore=7201, confirm=7202, robust=7203), games=[name(g) for g in GAMES],
                script=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), c=hashlib.sha256(open(os.path.join(HERE, "72_carnival.c"), "rb").read()).hexdigest())
    rf = os.path.join(out, "run.json")
    if os.path.exists(rf) and {k: json.load(open(rf)).get(k) for k in conf} != conf:
        sys.exit(f"{out} holds a run of a different version of this script. Rename that folder, then start again.")
    json.dump({**conf, "started": time.strftime("%Y-%m-%d %H:%M"), "cores": cores}, open(rf, "w"), indent=1)
    allg = range(len(GAMES)); jobs = [(i, gi, "nova") for i in range(N) for gi in allg]
    A = run_step("explore", N, K, 7201, jobs, cores, out); B = run_step("confirm", N, K, 7202, jobs, cores, out)
    fg = [i for i in allg if GAMES[i]["forced"]]; cf = [i for i in allg if GAMES[i]["feedback"]]
    RB = [("kernel", list(allg)), ("nocount", [0] + fg), ("halffb", [0] + cf)]
    R = run_step("robust", NR, K, 7203, [(i, gi, k) for k, gs in RB for i in range(NR) for gi in gs], cores, out)
    ta, tb = table(A, "explore"), table(B, "confirm"); tr = [r for k, gs in RB for r in table(R, "robust", k, gs)]
    with open(os.path.join(out, "games.csv"), "w", newline="") as h:
        w = csv.DictWriter(h, list(ta[0])); w.writeheader(); [w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}) for r in ta + tb + tr]
    ea, eb = effects(A, "explore"), effects(B, "confirm")
    with open(os.path.join(out, "effects.csv"), "w", newline="") as h:
        w = csv.DictWriter(h, list(ea[0])); w.writeheader(); [w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}) for r in ea + eb]
    S = []; say = S.append; conf_of = {r["game"]: r for r in tb}
    say(f"THE CARNIVAL ({'QUICK TEST: too few players to trust' if quick else 'full run'}) {time.strftime('%Y-%m-%d %H:%M')}")
    say(msg); say(f"{len(GAMES)} games; {N} simulated players explore, {N} new ones confirm, {NR} per robustness check; {K:,} prior draws")
    def show(rows):
        say(f"  {'game':42s} {'r betaH':>7s} {'bits betaH':>16s} {'gain (SE)':>16s} {'bits, all nine':>16s} {'low-ESS':>8s}")
        for r in rows: say(f"  {r['game']:42s} {r['r_betaH']:7.2f} {r['bits_betaH']:8.3f} ({r['se_betaH']:.3f}) {r['gain_vs_standard']:+8.3f} ({r['se_gain']:.3f}) {r['total_lo']:7.2f} - {r['total_hi']:5.2f} {100*r['ess_below_50']:7.0f}%")
    say("\n1. One change at a time (new players)"); show([conf_of[g] for g in SINGLE])
    win = max((r for r in ta if "200" not in r["game"]), key=lambda r: r["bits_betaH"])["game"]
    say("\n2. Every game, ranked by information about habit in the first set of players, scored on new players")
    show([conf_of[r["game"]] for r in sorted(ta, key=lambda r: -r["bits_betaH"])])
    say(f"\n   Best 100-trial game in the first set: {win}. On new players: {conf_of[win]['bits_betaH']:.3f} bits, r = {conf_of[win]['r_betaH']:.2f}; "
        f"the standard task: {conf_of['standard']['bits_betaH']:.3f} bits, r = {conf_of['standard']['r_betaH']:.2f}; 200 trials: {conf_of['standard + 200 trials']['bits_betaH']:.3f}, r = {conf_of['standard + 200 trials']['r_betaH']:.2f}")
    say("\n3. Do changes add up? (habit, new players; extra bits beyond the sum of the two changes; 15 comparisons, so about one can look clear by chance)")
    for r in eb:
        if r["measure"] == "bits_betaH": say(f"  {r['effect']:38s} {r['extra_bits']:+.3f} (SE {r['se']:.3f})  {r['verdict']}")
    say("\n4. Habit across the session (bits about betaH after each trial, new players)")
    for g in SINGLE + ([win] if win not in SINGLE else []):
        gi = [name(x) for x in GAMES].index(g); say(f"  {g:42s} " + "  ".join(f"{t}: {B['bits_betaH'][pick(B, gi, trial=t)].mean():.3f}" for t in ([25, 50, 75, 100] + ([150, 200] if GAMES[gi]["T"] == 200 else []))))
    lab = dict(kernel="players use a choice kernel, not NOVA's perseverance", nocount="forced choices leave no habit", halffb="foregone outcomes learned at half rate")
    say("\n5. When the players break the reader's assumptions (r betaH; bits below 0 = the reading misleads)")
    for k, gs in RB:
        say(f"  {lab[k]}:")
        for r in sorted((r for r in tr if r["kind"] == k), key=lambda r: -r["bits_betaH"])[:6] + [r for r in tr if r["kind"] == k and r["game"] == "standard"]:
            say(f"    {r['game']:42s} r {r['r_betaH']:.2f}  bits {r['bits_betaH']:+.3f} ({r['se_betaH']:.3f})")
    say("\nlow-ESS: share of players read with fewer than 50 effective draws; above about 10%, treat that game's bits as rough.")
    say("Simulated players only. A game's gain here is a prediction for people, not a finding about them.")
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n"); print("\n".join(S)); print(f"\nDone in {(time.time()-t0)/60:.1f} min -> {out}/summary.txt")

if __name__ == "__main__": main()
