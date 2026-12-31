#!/usr/bin/env python3
"""Has Seldon become one model? The mix of paper 2 against the repaired NOVA (exploration, written December 31, 2026)

WHAT THIS IS. A record, not a test: a quick look at the same files on December 31 showed about the numbers of part 1 before this script was written. Momentum, the route and the two-step route were FOUND IN THESE SAME 600 PEOPLE. That
helps the repaired NOVA against the older models of paper 2, by an amount that only new people can show. No model is fitted here, only the shares of the mixes. No file of data-raw is read. The files:
  output/forward/horstmann_prior-replication438 and output/forward/replication   script 57: every model of paper 2, each choice predicted from the ones before it, under a group prior from the other sample
  output/nova_rematch/fits_*                                                     script 149: NOVA, the repaired NOVA (momentum, route, two-step route), "everything" (+ habit), each also in its group version (nobody fitted), and the
                                                                                 network of six other games; the same people, the same rule
THE MIXES. Every mix has one set of shares for everybody, learned in the OTHER sample. Three kinds:
  fixed         the shares never move
  one model     the mix watches the person: after every choice the models that predicted it well gain weight. Nothing goes back, as if every person were one of the models for good (h = 0 below)
  learning      the same, but before each choice a part h of the weight goes back to the shares, so a person may change from model to model. h = 1 is the fixed mix. This is the nearest thing to paper 2's Seldon (own weights, switching) that never sees a later choice. Shares and h: the largest likelihood in the other sample
HOW TO READ A GAIN OF THE LEARNING MIX. From "fixed" to "one model": people who differ in the model that fits them. From "one model" to "learning": more than that, but it does not say what. People may change during the session, NOVA may follow
a person too slowly (its fit weighs all earlier choices alike), early and late choices may need different models, or a softer mix may just be safer. It is NOT shown here that people switch from one model to another
THE QUESTIONS
  1  SELDON, the eight models of paper 2 without NOVA, and Seldon with the old NOVA, against the repaired NOVA
  2  WHAT DO THE EIGHT STILL ADD? Both sides hold NOVA, its group version and chance (a mix makes predictions softer, and that alone can help); one side also holds the eight. The gain per choice with its 95% interval
  3  WHAT DOES THE NETWORK STILL ADD? The same with the network in place of the eight, and where in the session it helps
z = the sum over people of the difference, over its standard error; intervals = 1.96 standard errors. The samples lend each other priors and shares, so both are approximate.

  ~/.venvs/p4/bin/python scripts/150_seldon_one_model.py      # some minutes; needs R (it turns R's files into plain ones)
Writes output/nova_rematch/seldon.txt
"""
import csv, glob, os, pickle, shutil, subprocess, sys, tempfile, time
import numpy as np
from scipy.optimize import minimize
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "output", "nova_rematch", "seldon.txt")
FOLDER = {"horstmann": "horstmann_prior-replication438", "replication": "replication"}; S = list(FOLDER); EIGHT = ["orl", "variant", "orl_alpha", "variant_alpha", "vse", "vse_split", "eef", "wsls"]; O, N, A, NET = "the old NOVA", "repaired NOVA", "everything", "network"
KEY = {O: "nova", N: "nova-momentum-route-two", A: "nova-momentum-route-two-habit"}; KINDS = ("fixed", "one model", "learning"); soft = lambda n: [n, n + ", group", "chance"]
get = lambda f: pickle.load(open(f, "rb"))
R_CODE = 'a <- commandArgs(TRUE); for (i in seq(1, length(a), 2)) { x <- readRDS(a[i])$lp; stopifnot(!is.null(rownames(x)), ncol(x) == 99); write.table(data.frame(rownames(x), x), a[i + 1], sep = ",", row.names = FALSE, col.names = FALSE) }'

def paper2(sample, want):
    """Log chances of paper 2's models, people x choices 2 to 100, in the order of the people in script 149."""
    out, R = {}, next((r for r in (shutil.which("Rscript"), "/usr/local/bin/Rscript", "/opt/homebrew/bin/Rscript", "/Library/Frameworks/R.framework/Resources/bin/Rscript") if r and os.path.exists(r)), None); assert R, "Rscript was not found"
    with tempfile.TemporaryDirectory() as tmp:
        files = {m: sorted(glob.glob(os.path.join(ROOT, "output", "forward", FOLDER[sample], f"{m}_part[0-9]*.rds"))) for m in EIGHT + ["nova"]}; pairs = [(f, os.path.join(tmp, f"{m}_{i}.csv")) for m in files for i, f in enumerate(files[m])]
        with open(os.path.join(tmp, "r.R"), "w") as h: h.write(R_CODE)
        subprocess.run([R, os.path.join(tmp, "r.R")] + [x for p in pairs for x in p], check=True)
        for m in files:
            rows = {}
            for i, _ in enumerate(files[m]):
                for r in csv.reader(open(os.path.join(tmp, f"{m}_{i}.csv"), newline="")): assert r[0] not in rows, f"{m}: {r[0]} twice"; rows[r[0]] = [float(v) for v in r[1:]]
            miss = [k for k in want if k not in rows]; assert not miss, f"{sample}, {m}: {len(miss)} people are missing"; out[m] = np.array([rows[k] for k in want])
    return out

def watch(p, w, h):
    """The chance that a learning mix gives to every choice. p: people x choices x models (chances), w: shares, h: the part of the weight that goes back to the shares before each choice."""
    out = np.empty(p.shape[:2]); now = np.broadcast_to(w, (len(p), len(w)))
    for t in range(p.shape[1]): each = now * p[:, t]; out[:, t] = each.sum(1); now = (1 - h) * each / out[:, t, None] + h * w
    return out
def fixed_shares(p):
    a = p.reshape(-1, p.shape[-1]); w = np.full(a.shape[1], 1 / a.shape[1])
    for _ in range(50000):
        r = a * w; new = (r / r.sum(1, keepdims=True)).mean(0)
        if np.abs(new - w).max() < 1e-8: return new
        w = new
    assert np.abs(new - w).max() < 1e-6, "the shares of a mix did not settle"; return new
def learning_shares(p, w0, back=True):
    """Shares and h with the largest likelihood; back=False: h stays 0."""
    open_ = lambda x: ((lambda e: e / e.sum())(np.exp(x[:-1] - x[:-1].max())), 1 / (1 + np.exp(-x[-1])) if back else 0.); loss = lambda x: -np.log(watch(p, *open_(x))).mean() + 1e-7 * (x ** 2).sum()
    best = min((minimize(loss, np.r_[np.log(np.maximum(w0, .02)), np.log(h / (1 - h))], method="L-BFGS-B", bounds=[(-12, 12)] * len(w0) + [(-9, 9)], options=dict(maxiter=300, maxfun=20000)) for h in ((.02, .3, .95) if back else (.5,))), key=lambda r: r.fun)
    assert not back or best.fun < -np.log(p @ w0).mean() + 1e-4, "a learning mix is worse than the fixed one where it was fitted"; return open_(best.x)
other = lambda s: S[1 - S.index(s)]
def mix(L, ms):
    """The three kinds of mix, for each sample with the shares of the other one."""
    p = {s: np.exp(np.stack([L[s][m] for m in ms], -1)) for s in S}; w = {s: fixed_shares(p[other(s)]) for s in S}; v = {s: learning_shares(p[other(s)], w[s]) for s in S}; u = {s: learning_shares(p[other(s)], w[s], False) for s in S}
    return {"fixed": {s: np.log(p[s] @ w[s]) for s in S}, "one model": {s: np.log(watch(p[s], *u[s])) for s in S}, "learning": {s: np.log(watch(p[s], *v[s])) for s in S}}, w, v

def main():
    if os.path.exists(OUT): sys.exit(f"{OUT} exists.")
    W = glob.glob(os.path.join(ROOT, "output", "nova_rematch", "fits_*")); assert len(W) == 1, f"one folder of fits is needed, found {len(W)}"; W = W[0]; t0 = time.time()
    d = get(os.path.join(W, "people_real.pkl")); who = np.array(d["sample"]); net = get(os.path.join(W, "network_real.pkl")); L = {}; assert (d["loss"] >= 0).all() and (d["win"] >= 0).all() and set(np.unique(d["ch"])) == {0, 1, 2, 3}, "wins, losses or decks have another form"
    for s in S:
        L[s] = paper2(s, [str(i[1]) for i in d["ids"] if i[0] == s]); assert [i[0] for i in d["ids"]] == list(who)
        for n, k in KEY.items(): q = get(os.path.join(W, f"roll_real_{s}_{k}.pkl")); L[s][n] = q["lp"][:, 1:]; L[s][n + ", group"] = q["same"][:, 1:]
        L[s][NET] = net[who == s, 1:]; L[s]["chance"] = np.full(L[s][NET].shape, np.log(.25)); assert len({v.shape for v in L[s].values()}) == 1 and L[s][NET].shape[1] == 99, "not the same people and choices"
        for m, v in L[s].items(): assert np.isfinite(v).all() and (v < 1e-6).all() and (v > -500).all(), f"{s}, {m}: not the log of a chance"
    text = []; say = lambda x="": (text.append(x), print(x, flush=True)); one = lambda m: {s: L[s][m] for s in S}; per = lambda a: np.concatenate([a[s] for s in S]).mean()
    r = {(s, m): np.corrcoef(L[s]["nova"].sum(1), L[s][m].sum(1))[0, 1] for s in S for m in (O, N, A, NET)}; assert min(r[s, O] for s in S) > .95 and min(r.values()) > .6, f"the people of the files do not match: {r}"
    def show(a, b):
        out = []
        for s in ["both"] + S: q = np.concatenate([(a[t] - b[t]).mean(1) for t in (S if s == "both" else [s])]); m, e = q.mean(), q.std(ddof=1) / np.sqrt(len(q)); out.append(f"{s} {m:+.4f} per choice (95%: {m - 1.96 * e:+.4f} to {m + 1.96 * e:+.4f}; z {m / e:.2f}; better for {(q > 0).mean():.0%})")
        return "; ".join(out)
    P, w = {n: one(n) for n in ("variant", O, NET, N, A)}, {}; E, EO = "Seldon, the eight models", "Seldon with the old NOVA"
    for n, ms in {E: EIGHT, EO: EIGHT + [O], **{f"{n}, softened": soft(n) for n in (N, A)}, **{f"{n}, softened + the eight": soft(n) + EIGHT for n in (N, A)}, **{f"{n}, softened + network": soft(n) + [NET] for n in (N, A)}, f"{A}, softened + network + the eight": soft(A) + [NET] + EIGHT}.items():
        q, a, b = mix(L, ms); w[n] = (ms, a, b); P.update({f"{n}, {k}": v for k, v in q.items()}); print(f"  {n}: {(time.time() - t0) / 60:.1f} minutes", flush=True)
    n_ = sum(len(L[s][NET]) for s in S); say(f"Has Seldon become one model? {time.strftime('%Y-%m-%d %H:%M')}. A record, not a test. The repairs of NOVA were found in these same people, and that helps it here\n{n_} people (" + ", ".join(f"{len(L[s][NET])} {s}" for s in S) + "), choices 2 to 100, each predicted from the ones before it; priors and shares from the other sample")
    say("The files hold the same people in the same order (correlation with paper 2's NOVA over people: " + "; ".join(f"{s}: NOVA of script 149 {r[s, O]:.3f}, network {r[s, NET]:.3f}" for s in S) + ")\n")
    say(f"{'':58s}{'per choice':>11s}{'geometric mean chance':>23s}"); [say(f"  {n:56s}{per(P[n]):>11.4f}{np.exp(per(P[n])):>23.4f}") for n in sorted(P, key=lambda n: per(P[n]))]
    say("\n1 SELDON AGAINST ONE MODEL")
    for k in KINDS: say(f"  {k} shares\n    before: Seldon with the old NOVA, against the old NOVA: {show(P[f'{EO}, {k}'], P[O])}\n    now: the {N}, against Seldon, the eight: {show(P[N], P[f'{E}, {k}'])}\n    now: the {N}, against Seldon with the old NOVA: {show(P[N], P[f'{EO}, {k}'])}")
    say("\n2 WHAT DO THE EIGHT STILL ADD? Both sides hold NOVA, its group version and chance")
    for n in (N, A): [say(f"  to {n}, {k}: {show(P[f'{n}, softened + the eight, {k}'], P[f'{n}, softened, {k}'])}") for k in KINDS]
    say("\n3 WHAT DOES THE NETWORK STILL ADD? Both sides hold NOVA, its group version and chance")
    for n in (N, A): [say(f"  to {n}, {k}: {show(P[f'{n}, softened + network, {k}'], P[f'{n}, softened, {k}'])}") for k in KINDS]
    [say(f"  the eight on top of {A} and the network, {k}: {show(P[f'{A}, softened + network + the eight, {k}'], P[f'{A}, softened + network, {k}'])}") for k in KINDS]
    say(f"\n  Where? The gain that the network adds to {A}, fixed shares, by what stood before the choice")
    ch = np.concatenate([d["ch"][who == s] for s in S]); pay = np.concatenate([(d["win"] - d["loss"])[who == s] for s in S]); G = np.concatenate([P[f"{A}, softened + network, fixed"][s] - P[f"{A}, softened, fixed"][s] for s in S]); run = np.ones(ch.shape, int); tried = np.zeros(ch.shape, int); seen = np.zeros((len(ch), 4), bool)
    for t in range(100):
        tried[:, t] = seen.sum(1); seen[np.arange(len(ch)), ch[:, t]] = True
        if t: run[:, t] = np.where(ch[:, t] == ch[:, t - 1], run[:, t - 1] + 1, 1)
    r, lost, tr, t = run[:, :-1], pay[:, :-1] < 0, tried[:, 1:], np.broadcast_to(np.arange(2, 101), G.shape)
    for n, m in (("the card before cost more than it gave", lost), ("it did not", ~lost), ("the first choice on this deck in a row", r == 1), ("2 or 3 choices in a row there", (r > 1) & (r < 4)), ("4 to 9 in a row", (r > 3) & (r < 10)), ("10 or more in a row", r > 9), ("choices 2 to 10", t < 11), ("choices 11 to 33", (t > 10) & (t < 34)), ("choices 34 to 66", (t > 33) & (t < 67)), ("choices 67 to 100", t > 66), ("not every deck tried yet", tr < 4)):
        say(f"    {n:42s}{m.mean():>5.0%} of the choices, {G[m].sum() / G.sum() if G.sum() > 0 else np.nan:>4.0%} of the gain, {G[m].mean():+.4f} per choice")
    say("\nThe shares (used for this sample, learned in the other one; those of 1% and more), and h of the learning mix"); tell = lambda ms, v: ", ".join(f"{m} {x:.0%}" for m, x in sorted(zip(ms, v), key=lambda q: -q[1]) if x >= .01)
    for n, (ms, a, b) in w.items(): [say(f"  {n}, {s}: fixed: {tell(ms, a[s])} | learning: {tell(ms, b[s][0])}; h {b[s][1]:.3f}") for s in S]
    say(f"\n{(time.time() - t0) / 60:.0f} minutes.")
    with open(OUT + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(OUT + ".part", OUT); print("->", OUT)
if __name__ == "__main__": main()
