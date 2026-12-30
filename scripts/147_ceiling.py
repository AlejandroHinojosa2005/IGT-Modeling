#!/usr/bin/env python3
"""How far is the law from the best network? Exploration on DeepMind's game (Eckstein et al., 2026; exam 1 of paper 4), written December 30, 2026, after Test 1 was scored and before this run. The law and all its rivals stay as they are.

Why: Test 1 says that the law keeps 95% of what "a network" predicts. That network is ours: small, one rule for all options, a price on every bit that it carries. DeepMind's networks may do anything and carry anything. In their paper the best
hand-written rule reaches 60.6% and the best networks 68.3% (exponential of the mean log chance, over blocks, on 86 test people). If a full network beats ours by much, then 95% is too kind, and the paper has to say so.

  new networks     blocks   GRU with 16 (the size of Kasenberg et al., 2026), 64 and 128 units; a plain RNN with 64. They forget everything between blocks
                   person   GRU with 64 and 128 units that carry something of the person from one block to the next: the highest ceiling here
                   Input: the choice and its points. Output: one linear layer. Adam, learning rate 0.002 that falls to 0 over all steps; the best moment on the validation people is kept; three starts. "drop": while the network is trained,
                   a part of its units is switched off, others for every row; that holds it back from learning single people by heart
  people           the five groups of Test 1: every network is trained on three groups, chosen on the fourth and judged on the fifth, like the law's rivals. The network (size, drop and start) that is best on the validation people is taken, in every group, as for the law's rivals
  beside them      from the saved models of Test 1, played again and checked against the saved sums: the law with nothing fitted, the small law, the law fitted there, Eckstein et al.'s rule, the Kalman filter, our small network
  three measures   nats per choice (ours); exp(-loss of a block / 150), mean over blocks (Eckstein et al.); exp(-mean loss of a person), mean over people (Kasenberg et al.)

RULES, set before the run
  1  OUR NETWORK IS TOO WEAK A YARDSTICK if the best block network beats it with z > 1.645 and the law's share of what is predicted above chance falls by more than 2 points against the new one. Then the paper gives both shares
  2  THE PERSON MATTERS if the best person network beats the best block network with z > 1.645
  3  The distance: how much of the way from DeepMind's best hand-written rule to the best network does each model go? Described, with 95% limits over people
  4  DeepMind's AI wrote programs for this game. Script 148 plays them. Here only the numbers that their paper prints stand beside the table (Kasenberg et al., 2026, Table A1, over their 431 test people): hand-written rule 56.1%, network with
     16 units 62.7%, AI-written programs up to 62.1%. Their programs are fitted to every person's other blocks; the networks and the law here never see a person before the game. Not the same people and not the same rules of play: no verdict
  5  Where the best block network beats the fitted law: gain per choice in each kind of situation. Described; it says what a next part of the law would have to do. A part found this way must be tested in other data

  ~/.venvs/p4/bin/python scripts/147_ceiling.py          # if it stops, run it again: finished networks are kept, those of another version of this script are not used
Writes output/ceiling/summary.txt; output/ceiling/losses.npz (never committed: loss of every choice). Reads data-raw/p4_exam1.csv, so Alejandro runs it. Needs script 132 and output/p4/exam/exam1. CEILING_TEST=folder: a test of the script on made-up people.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, hashlib, importlib.util, multiprocessing as mp, pickle, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
s_ = importlib.util.spec_from_file_location("p4exam", os.path.join(HERE, "132_p4_exam.py")); X = importlib.util.module_from_spec(s_); sys.modules["p4exam"] = X; s_.loader.exec_module(X); jax, jnp = X.jax, X.jnp
TEST = os.environ.get("CEILING_TEST"); RAW = os.path.join(TEST, "people.csv") if TEST else os.path.join(ROOT, "data-raw", "p4_exam1.csv"); MODELS = os.path.join(TEST, "models") if TEST else os.path.join(ROOT, "output", "p4", "exam", "exam1", "models"); OUT = os.path.join(TEST, "ceiling") if TEST else os.path.join(ROOT, "output", "ceiling")
NETS = [("blocks", "GRU", 16, 0.), ("blocks", "GRU", 64, 0.), ("blocks", "GRU", 64, .3), ("blocks", "GRU", 128, .3), ("blocks", "RNN", 64, 0.), ("person", "GRU", 64, 0.), ("person", "GRU", 64, .3), ("person", "GRU", 128, .3)]; STARTS = 3; STEPS, EVERY, LR = (150, 50, 5e-3) if TEST else (8000, 80, 2e-3); TAG = lambda n: f"{n[1]} {n[2]}" + (", drop" if n[3] else ""); K, Z95 = 4, 1.645; CORES = max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 2)), 16))
WORK = os.path.join(OUT, "nets_" + hashlib.sha256((repr((NETS, STARTS, STEPS, EVERY, LR))).encode() + open(os.path.abspath(__file__), "rb").read()).hexdigest()[:10]); FOLDS = X.FOLDS

# ------------------------------------------------------------------ the new networks
def start(key, kind, H):
    k = jax.random.split(key, 8); n = K + 2; g = lambda q, a, b: jax.random.normal(q, (a, b)) / np.sqrt(a); own = lambda q: jnp.linalg.qr(jax.random.normal(q, (H, H)))[0]; gates = 3 if kind == "GRU" else 1
    return dict(x=jnp.stack([g(k[i], n, H) for i in range(gates)]), s=jnp.stack([own(k[3 + i]) for i in range(gates)]), b=jnp.zeros((gates, H)), first=jnp.zeros(H), over=.1 * own(k[6]), o=.1 * g(k[7], H, K), bo=jnp.zeros(K))
def play(p, d, kind, person, off=None):
    """off: rows x units, what is switched off while the network is trained. Log chances of the four options before every choice, rows x trials x 4. person: a new block does not wipe the memory, it passes it through one learned layer."""
    f = lambda k: jnp.moveaxis(d[k], 0, 1); B = d["choice"].shape[0]; sg = jax.nn.sigmoid
    def go(s, t):
        ch, y, reset, seen = t; new = jnp.tanh(p["first"] + s @ p["over"]) if person else jnp.broadcast_to(p["first"], s.shape); s = jnp.where(reset[:, None] > 0, new, s); u = s if off is None else s * off; out = u @ p["o"] + p["bo"]; x = jnp.concatenate([jax.nn.one_hot(ch, K), y[:, None], jnp.ones((B, 1))], -1); a = lambda i, h: x @ p["x"][i] + h @ p["s"][i] + p["b"][i]
        if kind == "GRU": z, r = sg(a(0, u)), sg(a(1, u)); h = (1 - z) * s + z * jnp.tanh(a(2, r * u))
        else: h = jnp.tanh(a(0, u))
        return jnp.where(seen[:, None] > 0, h, s), out
    return jnp.moveaxis(jax.nn.log_softmax(jax.lax.scan(go, jnp.zeros((B, len(p["first"]))), tuple(f(k) for k in ("choice", "y", "reset", "seen")))[1]), 0, 1)
def lean(d, person):
    """What the networks need. person: all blocks of a person in one row, in their order; a block that is not there changes nothing."""
    assert (np.diff(d["person"].reshape(-1, d["rounds_each"]), axis=1) == 0).all(), "the blocks of one person do not stand together"; there = d["seen"].sum(1, keepdims=True) > 0; d = {**d, "reset": d["reset"] * there}; q = dict(choice=d["choice"], y=d["gain"] - d["loss"], reset=d["reset"], seen=d["seen"], score=d["score"]); return {k: v.reshape(-1, d["rounds_each"] * v.shape[1]) for k, v in q.items()} if person else q
def loss_of(p, q, kind, person, off=None): return -jnp.take_along_axis(play(p, q, kind, person, off), q["choice"][..., None], -1)[..., 0] * q["score"]
@functools.partial(jax.jit, static_argnums=(5, 6, 7))
def step(p, m, v, q, lr, kind, person, drop, i, key):
    off = jax.random.bernoulli(key, 1 - drop, (q["choice"].shape[0], len(p["first"]))) / (1 - drop) if drop else None
    g = jax.grad(lambda p: loss_of(p, q, kind, person, off).sum() / q["score"].sum())(p); tm = jax.tree_util.tree_map; n = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(g))); g = tm(lambda x: x * jnp.minimum(1., 1. / (n + 1e-9)), g)
    m, v = tm(lambda a, b: .9 * a + .1 * b, m, g), tm(lambda a, b: .999 * a + .001 * b * b, v, g); return tm(lambda x, a, b: x - lr * (a / (1 - .9 ** i)) / (jnp.sqrt(b / (1 - .999 ** i)) + 1e-8), p, m, v), m, v
judge = functools.partial(jax.jit, static_argnums=(2, 3))(loss_of)
def all_losses(p, q, kind, person):
    n = 32 if person else 256; return np.concatenate([np.asarray(judge(p, {k: jnp.asarray(v[a:a + n]) for k, v in q.items()}, kind, person)) for a in range(0, len(q["choice"]), n)])
@functools.lru_cache(1)
def raw(): return X.read(RAW)
@functools.lru_cache(2)
def people(fold): return X.group(raw()[K], fold)
def train(a):
    (way, kind, H, drop), fold, s = a; f = os.path.join(WORK, f"{way}_{kind}_{H}_{drop}_{fold}_{s}.pkl"); key = jax.random.PRNGKey(147 + 10 * fold + s); t0 = time.time()
    if os.path.exists(f): return a, 0., 0
    X.digits(False); person = way == "person"; tr, va, te, _ = people(fold); qt, qv, qe = (lean(d, person) for d in (tr, va, te)); p = start(jax.random.PRNGKey(147 * 1000 + 10 * fold + s), kind, H); z = jax.tree_util.tree_map(jnp.zeros_like, p); m, v = z, z; rng = np.random.default_rng([147, fold, s]); live = np.flatnonzero(qt["score"].sum(1) > 0); B = min(16 if person else 64, len(live)); best = (np.inf, None, 0)
    for i in range(1, STEPS + 1):
        j = np.sort(rng.choice(live, B, replace=False)); p, m, v = step(p, m, v, {k: jnp.asarray(x[j]) for k, x in qt.items()}, LR * (1 - (i - 1) / STEPS), kind, person, drop, float(i), jax.random.fold_in(key, i))
        if i % EVERY == 0:
            l = float(all_losses(p, qv, kind, person).sum() / qv["score"].sum())
            if l < best[0]: best = (l, jax.tree_util.tree_map(np.asarray, p), i)
    L = all_losses(best[1], qe, kind, person).reshape(te["choice"].shape); jax.clear_caches(); X.put(dict(va=best[0], at=best[2], judged=L.astype(np.float32)), f); return a, (time.time() - t0) / 60, best[2]

# ------------------------------------------------------------------ the models of Test 1, played again: loss of every choice
def again(fold):
    f = os.path.join(WORK, f"again_{fold}.pkl")
    if os.path.exists(f): return fold
    r = lambda *a: X.get(os.path.join(MODELS, re.sub(r"[^\w.-]+", "-", "_".join(map(str, a))) + ".pkl")); tr, va, te, who = people(fold); law = X.get(os.path.join(X.FROZEN, "law.pkl")); out, bad = {}, []
    def keep(name, L, saved=None):
        out[name] = np.asarray(L, np.float32); d = 0. if saved is None else float(np.abs(X.per(L, te) - saved).max())
        if d > .05: bad.append(f"{name}: {d:.3f}")
    q = r("nothing fitted", K, fold, "law", 0); keep("the law, nothing fitted", X.S9.losses(X.law_run(law), X.law_start(law), te), q["judged"])
    hows = [r("fitted", K, fold, "law", s) for s in range(X.HOW["refits"]) if os.path.exists(os.path.join(MODELS, f"fitted_{K}_{fold}_law_{s}.pkl"))]; q = min(hows, key=lambda x: x["va"]); X.law_start(law); keep("the law, fitted there", X.S9.losses(X.law_run(law), X.tree(jnp.asarray, q["p"]), te), q["judged"])
    small = os.path.join(X.BASE, "small_law", "small_law.pkl")
    if os.path.exists(small): s = X.get(small); X.law_start({**law, "p": s["p"]}); keep("the small law, nothing fitted", X.S9.losses(X.S9.runner(s["kind"], s["way"]), X.tree(jnp.asarray, s["p"]), te))
    for name in (X.DEEP, X.KALMAN):
        q, s = min(((r("rival", K, fold, name, s), s) for s in X.sizes(name, X.HOW) if os.path.exists(os.path.join(MODELS, re.sub(r"[^\w.-]+", "-", f"rival_{K}_{fold}_{name}_{s}") + ".pkl"))), key=lambda x: x[0]["va"]); X.digits(True); keep(name, X.M.losses(X.R6.model(name, s)[0], X.R6.wide(q["p"]), X.plain(te)), q["judged"])
    X.digits(False); nets = [r("network", K, fold, "", s) for s in range(X.HOW["starts"]) if os.path.exists(os.path.join(MODELS, f"network_{K}_{fold}__{s}.pkl"))]; keep("our small network", np.mean([X.E.net_losses(q["p"], X.E.slim(te))[0] for q in nets], 0), np.mean([q["judged"] for q in nets], 0))
    X.put(dict(L=out, bad=bad, who=list(who), choice=te["choice"], y=te["gain"] - te["loss"], score=te["score"], seen=te["seen"], person=te["person"], rounds=te["rounds_each"]), f); return fold

# ------------------------------------------------------------------ results
def main():
    o = os.path.join(OUT, "summary.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    os.makedirs(WORK, exist_ok=True); S = []; say = lambda x="": (S.append(x), print(x, flush=True)); t0 = time.time(); jobs = [(n, f, s) for s in range(STARTS) for n in sorted(NETS, key=lambda n: -n[2]) for f in range(FOLDS)]; print(f"{len(jobs)} networks on {CORES} cores", flush=True)
    with mp.get_context("spawn").Pool(CORES) as pool:
        for f in pool.imap_unordered(again, range(FOLDS), 1): print(f"  group {f + 1}: the models of Test 1 are played again; {(time.time() - t0) / 60:.0f} minutes", flush=True)
        bad = [f"group {f + 1}, {b}" for f in range(FOLDS) for b in X.get(os.path.join(WORK, f"again_{f}.pkl"))["bad"]]
        if bad: pool.terminate(); sys.exit("The models of Test 1 do not play as they did: " + "; ".join(bad))
        for i, (a, m, at) in enumerate(pool.imap_unordered(train, jobs, 1), 1): print(f"  {i}/{len(jobs)} {a[0][0]} {TAG(a[0])}, group {a[1] + 1}, start {a[2]}: best at step {at}, {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    G = [X.get(os.path.join(WORK, f"again_{f}.pkl")) for f in range(FOLDS)]
    net = lambda n, f: [X.get(os.path.join(WORK, f"{n[0]}_{n[1]}_{n[2]}_{n[3]}_{f}_{s}.pkl")) for s in range(STARTS)]; T = max(g["choice"].shape[1] for g in G); wide = lambda v: np.pad(v, ((0, 0), (0, T - v.shape[1])))
    L = {k: np.concatenate([wide(g["L"][k]) for g in G]) for k in G[0]["L"]}; score, choice, y, seen = (np.concatenate([wide(g[k]) for g in G]) for k in ("score", "choice", "y", "seen")); first = np.cumsum([0] + [len(g["who"]) for g in G]); person = np.concatenate([g["person"] + first[i] for i, g in enumerate(G)]); L["guessing"] = np.log(K) * score; pick = {}
    for way in ("blocks", "person"):
        for n in [n for n in NETS if n[0] == way]: L[f"{way}: {TAG(n)}"] = np.concatenate([wide(np.mean([q["judged"] for q in net(n, f)], 0)) for f in range(FOLDS)])
        one = [min(((q["va"], n, s) for n in NETS if n[0] == way for s, q in enumerate(net(n, f))), key=lambda v: v[0]) for f in range(FOLDS)]; best = [v[1] for v in one]; pick[way] = best; L[f"BEST NETWORK, {way}"] = np.concatenate([wide(net(n, f)[s]["judged"]) for f, (_, n, s) in enumerate(one)]); L[f"best network, {way}, three starts together"] = np.concatenate([wide(-np.log(np.mean([np.exp(-q["judged"]) for q in net(n, f)], 0))) for f, n in enumerate(best)]) * score
    n = score.sum(1); live = n > 0; N = np.bincount(person, n); per = {k: np.bincount(person, v.sum(1)) for k, v in L.items()}; tot = {k: v.sum() / N.sum() for k, v in per.items()}; BB, PP, OUR = "BEST NETWORK, blocks", "BEST NETWORK, person", "our small network"
    z = lambda a, b: (lambda d: d.sum() / (d.std(ddof=1) * np.sqrt(len(d))))(per[a] - per[b]); rng = np.random.default_rng(147); I = rng.integers(0, len(N), (4000, len(N)))
    def part(lo, x, hi): d, e = per[lo] - per[x], per[lo] - per[hi]; v = d[I].sum(1) / e[I].sum(1); return d.sum() / e.sum(), np.quantile(v, .025), np.quantile(v, .975)
    say(f"How far is the law from the best network? {time.strftime('%Y-%m-%d %H:%M')}. Exploration after Test 1 was scored" + (". A TEST OF THE SCRIPT ON MADE-UP PEOPLE" if TEST else "")); say(f"{len(N)} people, {int(live.sum())} blocks, {int(N.sum())} choices; nobody is judged by a model that was trained on them\n\n  {'':46s}{'nats per':>10s}{'over blocks':>13s}{'over people':>13s}{'share of the best':>19s}\n  {'':46s}{'choice':>10s}{'(Eckstein)':>13s}{'(Kasenberg)':>13s}{'block network':>19s}")
    order = ["guessing", X.DEEP, X.KALMAN, "the law, nothing fitted", "the small law, nothing fitted", "the law, fitted there", OUR] + [f"{n[0]}: {TAG(n)}" for n in NETS] + [BB, "best network, blocks, three starts together", PP, "best network, person, three starts together"]
    for k in order:
        if k in L: say(f"  {k:46s}{tot[k]:>10.4f}{np.exp(-L[k].sum(1)[live] / T).mean():>13.1%}{np.exp(-per[k] / N).mean():>13.1%}{part('guessing', k, BB)[0]:>19.1%}")
    say(f"  Eckstein et al. report, for their 86 test people, over blocks: best hand-written rule 60.6%, best networks 68.3%. In the second column a missed trial counts as fully predicted (the sum is divided by {T} trials, as in their paper), so guessing gives a little more than 25%")
    for w in pick: say(f"  taken in the five groups, {w}: " + "; ".join(TAG(n) for n in pick[w]))
    a, b = part("guessing", "the law, nothing fitted", OUR)[0], part("guessing", "the law, nothing fitted", BB)[0]; weak = z(OUR, BB) > Z95 and a - b > .02; say("\nTHE VERDICTS"); say(f"  1 OUR NETWORK IS {'TOO WEAK A YARDSTICK' if weak else 'A FAIR YARDSTICK'}: the best block network beats it with z = {z(OUR, BB):.1f}; the law's share is {a:.1%} against ours and {b:.1%} against the best one"); say(f"  2 THE PERSON {'MATTERS' if z(BB, PP) > Z95 else 'DOES NOT MATTER'}: carrying something from block to block helps with z = {z(BB, PP):.1f} ({(tot[BB] - tot[PP]):+.4f} nats per choice)"); say("  3 The way from DeepMind's best hand-written rule (fitted here with several kinds of player) to the best block network:")
    for k in ("the law, nothing fitted", "the small law, nothing fitted", "the law, fitted there", OUR):
        if k in L: q = part(X.DEEP, k, BB); say(f"      {k:36s}{q[0]:>7.0%} ({q[1]:.0%} to {q[2]:.0%})")
    say("  4 No verdict, only numbers printed elsewhere (Kasenberg et al., 2026, Table A1; mean over their 431 test people, compare with the third column): GRU 16 62.7%; hand-written rule 56.1% and AI-written programs 59.3% to 62.1%, both with numbers\n    fitted to every person's other blocks. Other people and other rules of play than here")
    say("  5 Where the best block network beats the fitted law"); gain = (L["the law, fitted there"] - L[BB]); C = len(choice); last, before, stays, way_, points = np.full(C, -1), np.full(C, -1), np.zeros(C, int), np.full(C, -1), np.zeros(C); tried = np.zeros((C, K), bool); F = {k: np.zeros(choice.shape) for k in ("last", "before", "run", "way", "points", "tried")}; r = np.arange(C)
    for j in range(T):          # what stood before every choice; a missed trial changes nothing
        for k, v in (("last", last), ("before", before), ("run", stays), ("way", way_), ("points", points), ("tried", tried.sum(1))): F[k][:, j] = v
        on = seen[:, j] > 0; c = choice[:, j]; moved = on & (last >= 0) & (c != last); way_ = np.where(moved, (c - last) % K, way_); before = np.where(moved, last, before); stays = np.where(on, np.where(c == last, stays + 1, 1), stays); last = np.where(on, c, last); points = np.where(on, y[:, j], points); tried[r[on], c[on]] = True
    ok = (score > 0) & (F["last"] >= 0); stay = choice == F["last"]; clock = (choice - F["last"]) % K; t = np.arange(T)[None] * np.ones_like(choice); mid = np.median(F["points"][ok]); runb = F["run"]; q = F["points"]
    rows = [("stays", stay), ("switches", ~stay), ("  switches back to the one before (A B A)", ~stay & (choice == F["before"])), ("  switches on in the same direction (A B C)", ~stay & (choice != F["before"]) & (clock == F["way"])), ("  switches to the neighbor key", ~stay & (np.abs(choice - F["last"]) == 1)), ("after 1 choice of the same option", runb == 1), ("after 2 to 3", (runb >= 2) & (runb <= 3)), ("after 4 to 10", (runb >= 4) & (runb <= 10)), ("after more than 10", runb > 10), ("after low points", q <= mid), ("after high points", q > mid), ("trials 2 to 15", t < 15), ("trials 16 to 75", (t >= 15) & (t < 75)), ("trials 76 to 150", t >= 75), ("an option was never tried yet", F["tried"] < K)]
    say(f"      {'kind of choice':46s}{'share of choices':>18s}{'gain per choice':>17s}{'part of the whole gain':>25s}"); [say(f"      {name:46s}{(ok & m).sum() / ok.sum():>18.0%}{gain[ok & m].mean() if (ok & m).any() else 0:>+17.4f}{gain[ok & m].sum() / ok.sum():>+25.4f}") for name, m in rows]; say(f"      {'all of them together':46s}{1:>18.0%}{gain[ok].mean():>+17.4f}{gain[ok].mean():>+25.4f}")
    np.savez_compressed(os.path.join(OUT, "losses.npz"), person=person, score=score, **{re.sub(r"\W+", "_", k): v.astype(np.float32) for k, v in L.items()}); say(f"\n{(time.time() - t0) / 60:.0f} minutes.")
    with open(o + ".part", "w") as h: h.write("\n".join(S) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
