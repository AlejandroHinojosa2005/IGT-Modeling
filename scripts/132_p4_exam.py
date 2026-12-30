#!/usr/bin/env python3
"""Paper 4, study 2: the exam. Tests 1 to 4 of the paper. Written December 29, 2026, before the registration, and before anybody here opened a file of exam 1 or 2 or looked at a choice of exam 3.

The law is one equation with one set of numbers for every game. It was found in six games. Here it is frozen, and it meets people and games that it has never seen. (Test 5, the blind IGT, is script 103.)
  test 1  THE MAIN TEST  Exam 1 (Eckstein et al.'s game: four options, payoffs drift, points; OSF 8xz3w). The law, with nothing fitted there, against the best hand-built model that was fitted there. It holds if the law's lead, in nats
                         per choice, is larger than MARGIN (lower limit of a one-sided 95% interval over people), and the law is better for more than half of the people (one-sided, 5%)
  test 2  six            Unseen people in the six games: the law with its one set of numbers against the standard models with their own numbers in every game (the fairly trained ones of script 126). It holds if the law is better in Bahrami,
                         restless and four losses, z > 1.645 in each. The three short games are described
  test 3  exam 2         Win or nothing (Zid et al.'s drifting games with two, three and four options; figshare 32193990). Prediction: the equation travels, its numbers do not. It holds if the law with nothing fitted keeps less than 80% of
                         what a network that was trained there predicts above chance (upper limit), and the same equation fitted there keeps more than 90% (lower limit)
  test 4  exam 3         The player knows how many choices are left (Dubois & Hauser, 2022; the locked 131 test people). Prediction: the law keeps more than 80% with nothing fitted (lower limit), but loses to the best hand-built model,
                         z > 1.645, because the law cannot see how many choices are left
Every other number in the output is described, among them the smaller or larger model beside the law, and what the fitted law reaches in every exam.

The same for every exam
  who is judged   nobody is judged by a model that was fitted to them. Exams 1 and 2: the people are dealt into five groups (seed below); each group is judged by models that were fitted to three other groups and chosen on the fifth.
                  Exam 3: the locked groups of script 79
  the rivals      the hand-built models listed in RIVALS, trained as our own rule was (script 126: 72,000 steps, three orders of people, 64-bit numbers), each with six kinds of player and with as many kinds as it takes to have at least
                  99 numbers, like our rule with one kind: in script 126 more kinds helped the rivals much more than more training did. In every group the one that is best on the validation people is the rival
  the network     script 80, price 0.0003, three starts, 3,000 steps, as in the six games. Only a yardstick for "how much can be predicted"
  one step only   nothing in the law is fitted. Outcomes are divided by their usual size (root mean square over the training people of the group), as in the six games; this uses payoffs and no choice pattern
  who is left out people with fewer than 80% valid free choices, and people whom the authors mark as excluded. First session only. A missed choice stays in its place: nothing is learned from it and it is not judged
The files of exams 1 and 2 are not known here. After the registration a small reader brings them into one form and does nothing else: a csv with the columns person, options (2, 3, 4), round (in the order in which the person played), trial,
choice (1 to options; empty = missed), outcome (what the player saw; empty = not shown), free (1 = the player chose, 0 = the game did), left (choices left after this one, only if the player is told). All rounds of the first session go in.

  ~/.venvs/p4/bin/python scripts/132_p4_exam.py rehearse                                               # made-up people: do the tests hold when they should, and only then?
  ~/.venvs/p4/bin/python scripts/132_p4_exam.py freeze                                                 # after jobs 33, 35 and 37: takes the law by the rules of scripts 129 and 131, and writes the fingerprints
  ~/.venvs/p4/bin/python scripts/132_p4_exam.py validation                                             # test 2 with validation people in the place of the test people: a test of the script
  ~/.venvs/p4/bin/python scripts/132_p4_exam.py six    --registered https://osf.io/XXXXX               # test 2
  ~/.venvs/p4/bin/python scripts/132_p4_exam.py exam1  --registered https://osf.io/XXXXX               # test 1 (also exam2, exam3). If it stops, run it again: finished models are kept
Writes output/p4/frozen_exam/, output/p4/exam_registered.json and output/p4/exam/.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, functools, glob, hashlib, importlib.util, json, multiprocessing as mp, pickle, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
import p4_guard as guard
S10 = load("p4shrink", "131_p4_shrink.py"); S9 = S10.S9; R6 = load("p4fair", "126_p4_fair_rivals.py"); S4, V, W, E, M, H, N = S9.S4, S9.V, S9.W, S9.E, S9.M, S9.H, S9.E.N; jax, jnp, digits, tree, TASKS, get = S9.jax, S9.jnp, S9.digits, S9.tree, S9.TASKS, S9.get
MARGIN = .005          # nats per choice. Set on December 29 after job 33: against the fairly trained standard models the law led, with nothing fitted, by about .013 in the two games that are most like exam 1
SEED = 20261229; FOLDS = 5; Z95 = 1.645; LONG = ("bahrami", "restless", "four-losses"); PRICE, WIDE = 3e-4, dict(D=6, E=3, hidden=16); CORES = S9.CORES
BASE = os.path.join(ROOT, "output", "p4"); FROZEN, SETTINGS, OUT = os.path.join(BASE, "frozen_exam"), os.path.join(BASE, "exam_registered.json"), os.path.join(BASE, "exam"); NETS = os.path.join(BASE, "frozen", "weights")
HOW = dict(steps=2000, again=11, net=3000, starts=3, refit=4000, refits=3, numbers=99)          # rivals: 3 orders x 2,000 steps x 12 rounds = 72,000
def put(x, f): os.makedirs(os.path.dirname(f), exist_ok=True); pickle.dump(x, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)

# ------------------------------------------------------------------ two more hand-built models, for the game with a told number of choices
def situation(d): return jnp.where(d["screen"][..., 1] > .5, 1 + jnp.clip(6 - jnp.round(6 * d["screen"][..., 0]).astype(int), 0, 5), 0)          # short game; long game with 6, 5 ... 1 choices left
def averages(d, K, out):
    """Goes through the trials with the sum and the number of the outcomes of every option in this round."""
    f = lambda x: jnp.moveaxis(x, 0, 1)
    def go(s, t): tot, n = s; ch, y, r, on, at = t; tot, n = (jnp.where(r[:, None] > 0, 0., x) for x in (tot, n)); one = jax.nn.one_hot(ch, K) * on[:, None]; return (tot + one * y[:, None], n + one), out(tot, n, at)
    z = jnp.zeros((len(d["choice"]), K)); return f(jax.lax.scan(go, (z, z), tuple(f(x) for x in (d["choice"], d["gain"] - d["loss"], d["reset"], d["seen"], situation(d))))[1])
def dubois_run(p, d, K):
    """After Dubois et al. (2021, 2022): value, a pull to what is less certain, a pull to what was never seen, and picks at random; each with one number for short and one for long games. A side for every place."""
    def out(tot, n, at): h = (at > 0).astype(int); k = jnp.exp(p["k0"]); s = jnp.exp(p["b"][h])[:, None] * (p["m0"] * k + tot) / (k + n) + p["unsure"][h][:, None] / jnp.sqrt(k + n) + p["new"][h][:, None] * (n < .5) + p["side"]; e = p["random"][h][:, None]; return jnp.logaddexp(jax.nn.log_softmax(s) + jax.nn.log_sigmoid(-e), jax.nn.log_sigmoid(e) - jnp.log(K))
    return averages(d, K, out)
def wilson_run(p, d, K):
    """Script 94's version of Wilson et al. (2014), for any number of options: value and a pull to the option seen less often, with their own numbers in each of seven situations, and a side for every place."""
    def out(tot, n, at): less = .5 * jnp.sign(n[:, None, :] - n[:, :, None]).sum(-1) / (K - 1); return jax.nn.log_softmax(jnp.exp(p["b"][at])[:, None] * tot / jnp.maximum(n, 1.) + p["info"][at][:, None] * less + p["side"])
    return averages(d, K, out)
DEEP, LEAVE, KALMAN, APART, DUBOIS, WILSON = "Eckstein et al.'s rule", R6.LEAVE, "Kalman filter +", "wins and losses apart", "Dubois et al.'s model", "Wilson's model, any number of options"; A = jnp.array
R6.ONE.update({DEEP: (V.best_run, V.best_start), DUBOIS: (dubois_run, lambda k: dict(b=A([1.5, 1.5]), unsure=A([0., 0.]), new=A([0., 0.]), random=A([-3., -3.]), m0=A(1.), k0=A(0.), side=jnp.zeros(3))), WILSON: (wilson_run, lambda k: dict(b=jnp.full(7, 1.5), info=jnp.zeros(7), side=jnp.zeros(3)))})
RIVALS = {"exam1": (DEEP, KALMAN, LEAVE), "exam2": (LEAVE, DEEP, KALMAN, APART), "exam3": (DUBOIS, WILSON, KALMAN, DEEP)}

# ------------------------------------------------------------------ the files: one form for every exam
COLUMNS = ("person", "options", "round", "trial", "choice", "outcome", "free", "left")
def read(path):
    """{number of options: raw data}. Raw data: person x round x trial, with nan where there is nothing."""
    X = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f); miss = [c for c in COLUMNS if c not in (r.fieldnames or [])]
        if miss: sys.exit(f"{os.path.basename(path)}: no column {', '.join(miss)}")
        num = lambda s: np.nan if s in ("", "NA", "NaN", "nan") else float(s)
        for x in r: X.setdefault(int(x["options"]), {}).setdefault(x["person"], {}).setdefault(num(x["round"]), []).append([num(x[c]) for c in COLUMNS[3:]])
    return {K: shape(K, P) for K, P in sorted(X.items())}
def shape(K, P):
    who = sorted(P); R, T = max(len(p) for p in P.values()), max(len(t) for p in P.values() for t in p.values()); Z = np.full((len(who), R, T, 4), np.nan)
    for i, w in enumerate(who):
        for j, k in enumerate(sorted(P[w])): t = np.array(sorted(P[w][k], key=lambda v: v[0])); assert len(set(t[:, 0])) == len(t), f"{w}, round {k}: a trial is there twice"; Z[i, j, :len(t)] = t[:, 1:]
    ch, free = Z[..., 0], Z[..., 2]; assert np.isin(free[~np.isnan(free)], (0, 1)).all() and (np.isnan(ch) | ((ch >= 1) & (ch <= K) & (ch == np.round(ch)))).all(), "choices must be 1 to the number of options, and free 0 or 1"
    f = free == 1; ok = (f & ~np.isnan(ch)).sum((1, 2)) / np.maximum(f.sum((1, 2)), 1) >= .8; return dict(K=K, who=np.array(who)[ok], Z=Z[ok], dropped=int((~ok).sum()))
def carried(d, R):
    """As script 124: the number, sum and sum of squares of the outcomes that the person saw in earlier rounds."""
    y = (d["gain"] - d["loss"]).astype(float) * d["seen"]; x = np.stack([d["seen"].sum(1), y.sum(1), (y * y).sum(1)], -1).reshape(-1, R, 3); return {**d, "base": (np.cumsum(x, 1) - x).reshape(-1, 3).astype(np.float32), "rounds_each": R}
def pack(raw, people, scale):
    Z = raw["Z"][people]; n, R, T = Z.shape[:3]; ch, y, free, left = (Z[..., i].reshape(n * R, T) for i in range(4)); f = lambda v: np.asarray(v, np.float32); on = ~np.isnan(ch); reset = np.zeros((n * R, T)); reset[:, 0] = 1; y = np.nan_to_num(y) / scale
    return carried(dict(choice=np.where(on, ch - 1, 0).astype(np.int32), gain=f(np.maximum(y, 0) * on), loss=f(np.maximum(-y, 0) * on), left=f(np.clip(np.nan_to_num(left) / 6, 0, 1)), reset=f(reset), score=f((free == 1) & on), seen=f(on & ~np.isnan(Z[..., 1].reshape(n * R, T))), n_options=raw["K"], batch=int(np.clip(9600 // T, 16, 960)), person=np.repeat(np.arange(n), R)), R)
def deal(raw): return np.random.default_rng(SEED).permutation(len(raw["who"])) % FOLDS
def group(raw, fold):
    """Training, validation and judged people of one fold, and the names of the judged."""
    if "locked" in raw: return (*raw["locked"], raw["who"])
    g = deal(raw); te, va = g == fold, g == (fold + 1) % FOLDS; tr = ~te & ~va; y = raw["Z"][tr][..., 1]; s = float(np.sqrt(np.nanmean(y ** 2))); return pack(raw, tr, s), pack(raw, va, s), pack(raw, te, s), raw["who"][te]
def exam3(allow_test):
    C = load("p4check", "101_p4_check_task.py"); tr, s = C.group("train"); va, te = C.group("validation", s)[0], C.group("test", s, True)[0]; assert allow_test; return {3: dict(K=3, locked=[carried(d, 400) for d in (tr, va, te)], who=np.array([f"{i}" for i in range(te["person"].max() + 1)]), dropped=0)}

# ------------------------------------------------------------------ the law, frozen
def law_run(law): return S10.runner(law["remember"], law["f"]["line"]) if law["kind"] == "table" else S9.runner(law["kind"], law["way"])
def law_start(law, s=0):
    """The frozen numbers; s > 0: shaken a little, for fitting."""
    digits(law["kind"] == "rule"); q = tree(jnp.asarray, law["q"] if law["kind"] == "table" else law["p"]); q = H.shaken(q, jax.random.PRNGKey(s)) if s else q; return S10.pack(tree(np.asarray, q), law["f"]) if law["kind"] == "table" else q
def per(l, d): return np.bincount(d["person"], np.asarray(l, float).sum(1), d["person"].max() + 1)
def plain(d): return {k: v for k, v in d.items() if k not in ("base", "rounds_each")}
def choose():
    """The law and the model beside it, by the rules of scripts 129 and 131 and from their results."""
    text = lambda *p: open(os.path.join(BASE, *p)).read() if os.path.exists(os.path.join(BASE, *p)) else sys.exit(f"output/p4/{'/'.join(p)} is missing: run its job first."); a, b = text("first_looks", "summary.txt"), text("shrink", "summary.txt"); out = {}
    for k in ("rule", "nova"): way = re.search(re.escape(f"  {S9.NAME[k]}:\n") + r"(?:    .*\n)*?    Final version: ([^.]+)\.", a).group(1); r = S9.best_of(k, way, None); out[k] = dict(kind=k, way=way, p=r["p"], numbers=E.nums(r["p"]), name=f"{S9.NAME[k]}, {way}")
    if "THE SMALL LAW TAKES THE PLACE OF NOVA" in b: rows = [l for l in b.split("One set of numbers for all six games")[1].split("A GAME THAT IT HAS NEVER MET")[0].splitlines() if re.match(r"\s+\d+  \S", l)]; i = next(i for i, l in enumerate(rows) if "THE SMALL LAW" in l); w = os.path.join(BASE, "shrink", "way"); v = get(([os.path.join(w, "full.pkl")] + sorted(glob.glob(os.path.join(w, "kinds_*.pkl"))) + sorted(glob.glob(os.path.join(w, "line_*.pkl"))))[i]); out["nova"] = dict(kind="table", q=v["q"], f=v["f"], remember=out["nova"]["way"] in S9.KEEPS, numbers=S10.size(v["f"]), name=f"NOVA made small, {out['nova']['way']}"); assert re.match(rf"\s+{out['nova']['numbers']}  ", rows[i]), "the small law of script 131 was not found again"
    law = "nova" if re.search(r"3 THE LAW: (.+?), ", a).group(1) == S9.NAME["nova"].split(",")[0].upper() else "rule"; return {"law": out[law], "beside": out["nova" if law == "rule" else "rule"]}
def prints(): return {os.path.relpath(f, BASE): guard.sha(f) for f in sorted(glob.glob(os.path.join(FROZEN, "*.pkl")) + glob.glob(os.path.join(NETS, "*_network_*.pkl")))}
def scripts(): guard.SCORING = ("132_p4_exam.py",); return guard.scripts()
def freeze():
    if glob.glob(os.path.join(OUT, "*.txt")) and any("registered scoring" in open(f).read() for f in glob.glob(os.path.join(OUT, "*.txt"))): sys.exit("Something is scored already. Nothing is frozen again.")
    laws = choose()
    for k, v in laws.items(): put(v, os.path.join(FROZEN, f"{k}.pkl"))
    for t in TASKS: f = os.path.join(BASE, "fair_rivals", f"best_{t}.pkl"); put({k: v for k, v in get(f).items() if k != "L"} if os.path.exists(f) else sys.exit("Job 33 has no result yet."), os.path.join(FROZEN, f"standard_{t}.pkl"))
    P = prints(); S = {"written": time.strftime("%Y-%m-%d %H:%M"), "the law": f"{laws['law']['name']}, {laws['law']['numbers']} numbers", "beside it": f"{laws['beside']['name']}, {laws['beside']['numbers']} numbers", "margin of test 1, nats per choice": MARGIN, "seed": SEED, "groups of people": FOLDS, "rivals": {k: list(v) for k, v in RIVALS.items()}, "training": HOW, "network": dict(price=PRICE, **WIDE), "standard models of the six games": {t: get(os.path.join(FROZEN, f"standard_{t}.pkl"))["name"] for t in TASKS}, "scripts": scripts(), "frozen files": P, "FINGERPRINT OF THE EXAM": hashlib.sha256("".join(P[f] for f in sorted(P)).encode()).hexdigest()}
    json.dump(S, open(SETTINGS, "w"), indent=1); print(json.dumps({k: v for k, v in S.items() if k not in ("scripts", "frozen files")}, indent=1)); print("->", os.path.relpath(SETTINGS, ROOT))
def as_registered():
    if not __debug__: sys.exit("Run this without python -O: it switches the checks inside the scripts off.")
    S = json.load(open(SETTINGS)) if os.path.exists(SETTINGS) else sys.exit("Run 'freeze' first."); now = {"scripts": scripts(), "frozen files": prints()}; bad = [f"{f} has changed or is missing" for k in now for f in S[k] if now[k].get(f) != S[k][f]] + [f"{f} is used but was not registered" for f in now["scripts"] if f not in S["scripts"]]
    if S["margin of test 1, nats per choice"] != MARGIN or S["training"] != HOW: bad.append("the settings differ")
    if bad: sys.exit("This is not what was registered, so nothing is scored:\n  " + "\n  ".join(bad))
    return S

# ------------------------------------------------------------------ one exam
def ready(raw, laws, how, folder): global RAW, LAWS, DO, DIR; RAW, LAWS, DO, DIR = raw, laws, how, folder
@functools.lru_cache(2)
def people(K, fold): return group(RAW[K], fold)
def job(a):
    """One model for one group of people: its loss on the validation people and, for every judged person, the sum of the losses."""
    what, K, fold, name, s = a; file = os.path.join(DIR, "models", re.sub(r"[^\w.-]+", "-", "_".join(map(str, a))) + ".pkl"); t0 = time.time()
    if os.path.exists(file): return a, 0.
    tr, va, te, _ = people(K, fold)
    if what == "network": digits(False); p, _ = N.train([E.slim(tr)], [E.slim(va)], PRICE, seed=s, steps=DO["net"], warmup=DO["net"] // 4, every=DO["net"], **WIDE); L = [E.net_losses(p, E.slim(d))[0] for d in (va, te)]; keep = E.host(p)
    elif what == "rival": digits(True); p, _ = R6.fair_fit(name, s, plain(tr), plain(va), None, DO["steps"], DO["again"]); run = R6.model(name, s)[0]; L = [M.losses(run, R6.wide(p), plain(d)) for d in (va, te)]; keep = p
    else:
        law = LAWS[name]; p = law_start(law, s); run = law_run(law)
        if what == "fitted": S9.F["exam"], S9.GAP["exam"] = (tr, va), 1.; p = S9.together(run, p, ["exam"], DO["refit"], s, .02, every=max(20, min(200, DO["refit"] // 2)))
        L = [S9.losses(run, p, d) for d in (va, te)]; keep = E.host(p)
    jax.clear_caches(); put(dict(p=keep, va=float(np.asarray(L[0], float).sum()), judged=per(L[1], te)), file); return a, (time.time() - t0) / 60
def sizes(name, how): return sorted({6, R6.many(name, how["numbers"])})          # how many kinds of player a rival may have
def fit_all(raw, laws, how, folder, rivals):
    """Everything that is needed for one exam. Returns {what: loss of every judged person}, their choices and chance, and which rival was best in which group."""
    G = [(K, f) for K in raw for f in ([0] if "locked" in raw[K] else range(FOLDS))]; jobs = [("rival", K, f, r, k) for K, f in G for r in rivals for k in sizes(r, how)] + [("network", K, f, "", s) for K, f in G for s in range(how["starts"])] + [("fitted", K, f, k, s) for K, f in G for k in laws for s in range(how["refits"])] + [("nothing fitted", K, f, k, 0) for K, f in G for k in laws]; t0 = time.time(); print(f"{len(jobs)} models on {min(CORES, len(jobs))} cores", flush=True)
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(raw, laws, how, folder)) as P:
        for i, (a, m) in enumerate(P.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {a[0]} {a[3]}, {a[1]} options, group {a[2] + 1}, {'kinds' if a[0] == 'rival' else 'start'} {a[4]}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    ready(raw, laws, how, folder); r = lambda *a: get(os.path.join(folder, "models", re.sub(r"[^\w.-]+", "-", "_".join(map(str, a))) + ".pkl")); L, who, best = {}, [], {}; add = lambda k, x: L.setdefault(k, []).append(x)
    for K, f in G:
        te, names = people(K, f)[2:]; who += list(names); n = np.bincount(te["person"], te["score"].sum(1)); add("choices", n); add("chance", n * np.log(K)); q = {(x, k): r("rival", K, f, x, k) for x in rivals for k in sizes(x, how)}; best[K, f] = min(q, key=lambda x: q[x]["va"]); add("rival", q[best[K, f]]["judged"]); [add(x, min((q[x, k] for k in sizes(x, how)), key=lambda v: v["va"])["judged"]) for x in rivals]; add("network", np.mean([r("network", K, f, "", s)["judged"] for s in range(how["starts"])], 0))
        for k in laws: add(f"{k}, nothing fitted", r("nothing fitted", K, f, k, 0)["judged"]); add(f"{k}, fitted", min((r("fitted", K, f, k, s) for s in range(how["refits"])), key=lambda x: x["va"])["judged"])
    names, i = np.unique(who, return_inverse=True); return {k: np.bincount(i.ravel(), np.concatenate(v)) for k, v in L.items()}, best          # a person who played with several numbers of options is one person
def lead(worse, better, n): x = worse - better; e = x.sum() / n.sum(); se = x.std(ddof=1) * np.sqrt(len(x)) / n.sum(); k = (x > 0).sum(); return dict(lead=e, low=e - Z95 * se, z=e / se if se > 0 else 0., people=k / len(x), most=(k - len(x) / 2) / np.sqrt(len(x) / 4))
def keeps(L, k, draws=10000):
    """Share of what the network predicts above chance, with its one-sided 95% limits (people drawn again)."""
    a, b = L["chance"] - L[k], L["chance"] - L["network"]; i = np.random.default_rng(132).integers(0, len(a), (draws, len(a))); v = a[i].sum(1) / b[i].sum(1); return a.sum() / b.sum(), float(np.quantile(v, .05)), float(np.quantile(v, .95))
def verdict(name, L):
    law, fit = "law, nothing fitted", "law, fitted"; w = lead(L["rival"], L[law], L["choices"]); k0, k1 = keeps(L, law), keeps(L, fit)
    if name == "exam1": return w["low"] > MARGIN and w["most"] > Z95, f"TEST 1, THE MAIN TEST {{}}: the law, with nothing fitted, leads by {w['lead']:+.4f} nats per choice (lower limit {w['low']:+.4f}, needed more than {MARGIN}); it is better for {w['people']:.0%} of the people (z = {w['most']:.1f})"
    if name == "exam2": return k0[2] < .8 and k1[1] > .9, f"TEST 3 {{}}: with nothing fitted the law keeps {k0[0]:.1%} (upper limit {k0[2]:.1%}, predicted: below 80%); fitted, {k1[0]:.1%} (lower limit {k1[1]:.1%}, predicted: above 90%)"
    return k0[1] > .8 and w["z"] < -Z95, f"TEST 4 {{}}: with nothing fitted the law keeps {k0[0]:.1%} (lower limit {k0[1]:.1%}, predicted: above 80%), and against the best hand-built model z = {w['z']:.1f} (predicted: below -{Z95})"
def report(name, raw, L, best, laws, say):
    n = L["choices"].sum(); say(f"{', '.join(str(K) + ' options' for K in raw)}; {len(L['choices'])} people judged, {int(n)} choices; {sum(r['dropped'] for r in raw.values())} left out (fewer than 80% valid choices)"); say(f"The law: {laws['law']['name']}, {laws['law']['numbers']} numbers. Beside it: {laws['beside']['name']}, {laws['beside']['numbers']} numbers\n\n  {'':52s}{'nats per choice':>16s}{'share of the network':>28s}{'against the best rival: z':>27s}")
    for k, t in [("chance", "guessing"), ("network", "network, trained there"), ("rival", "THE BEST HAND-BUILT MODEL, fitted there")] + [(r, "    " + r) for r in RIVALS[name]] + [("law, nothing fitted", "THE LAW, NOTHING FITTED"), ("law, fitted", "the law, its numbers fitted there"), ("beside, nothing fitted", "the model beside it, nothing fitted"), ("beside, fitted", "the model beside it, fitted there")]: s = keeps(L, k); say(f"  {t:52s}{L[k].sum() / n:>16.4f}{f'{s[0]:.1%} ({s[1]:.1%} to {s[2]:.1%})':>28s}" + (f"{lead(L['rival'], L[k], L['choices'])['z']:>27.1f}" if k not in ("chance", "rival") else ""))
    say("  the best rival, group by group: " + ", ".join(f"{K} options {f + 1}: {r} x{k}" for (K, f), (r, k) in best.items())); ok, t = verdict(name, L); say("\n" + t.format("HOLDS" if ok else "DOES NOT HOLD")); return ok

# ------------------------------------------------------------------ test 2: unseen people in the six games
def six(data, laws, say):
    L, n = {}, {t: data[t]["score"].sum() for t in TASKS}; row = lambda name, f: say(f"  {name:52s}" + "".join(f"{f(t):>14s}" for t in TASKS))
    for t in TASKS:
        d = S9.by_person(t, data[t]); s = get(os.path.join(FROZEN, f"standard_{t}.pkl")); digits(True); L[t] = dict(std=per(M.losses(R6.model(s["base"], s["kinds"])[0], R6.wide(s["p"]), plain(d)), d)); digits(False); L[t]["network"] = np.mean([per(E.net_losses(get(f)["p"], plain(d))[0], d) for f in sorted(glob.glob(os.path.join(NETS, f"{t}_network_*.pkl")))], 0); L[t]["choices"] = per(d["score"], d); L[t]["chance"] = L[t]["choices"] * np.log(d["n_options"])
        for k in laws: p = law_start(laws[k]); L[t][k] = per(S9.losses(law_run(laws[k]), p, d), d); jax.clear_caches()
    say(f"The law: {laws['law']['name']}, {laws['law']['numbers']} numbers, the same in every game. Beside it: {laws['beside']['name']}, {laws['beside']['numbers']} numbers"); row("", str); row("people", lambda t: str(len(L[t]["choices"]))); say("Nats per choice"); [row(name, lambda t: f"{L[t][k].sum() / n[t]:.4f}") for k, name in (("network", "the game's own network"), ("std", "the standard model, its own numbers in every game"), ("law", "THE LAW, one set of numbers"), ("beside", "the model beside it, one set of numbers"))]
    say("Share of what the game's own network predicts above chance"); [row(name, lambda t: f"{keeps(L[t], k)[0]:.1%}") for k, name in (("std", "the standard model"), ("law", "THE LAW"), ("beside", "the model beside it"))]; z = {t: lead(L[t]["std"], L[t]["law"], L[t]["choices"]) for t in TASKS}; row("the law against the standard model: z", lambda t: f"{z[t]['z']:+.1f}"); row("    lead in nats per choice", lambda t: f"{z[t]['lead']:+.4f}"); row("    better for", lambda t: f"{z[t]['people']:.0%}"); ok = all(z[t]["z"] > Z95 for t in LONG); say(f"\nTEST 2 {'HOLDS' if ok else 'DOES NOT HOLD'}: the law is better in {', '.join(t for t in LONG if z[t]['z'] > Z95) or 'none'} of the three long games (z > {Z95} needed in each)"); return ok

# ------------------------------------------------------------------ the rehearsal: made-up people
def to_file(path, ch, pay, K, T, rounds, rng, tag):
    """Writes made-up play in the common form, with some missed choices and one lazy person."""
    n = len(ch) // rounds; new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(COLUMNS)
        for i in range(n):
            for r in range(rounds):
                for t in range(T): x = i * rounds + r; missed = rng.random() < (.5 if i == 0 else .02); c = int(ch[x, t]); w.writerow([f"{tag}{i:03d}", K, r + 1, t + 1, "" if missed else c + 1, "" if missed else round(float(pay[x, t, c]), 5), 1, ""])
def rehearse(say):
    import shutil; good = True; tmp = os.path.join(OUT, "rehearsal"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); how = dict(steps=250, again=1, net=250, starts=1, refit=400, refits=2, numbers=1)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"  {'PASS' if ok else 'FAIL'}  {s}")
    say("Rehearsal of the exam on made-up people. No person's data.\n"); digits(False); q, f = S10.truth(); law = dict(kind="table", q=q, f=f, remember=False, numbers=S10.size(f), name="the made-up law"); run = law_run(law); rng = np.random.default_rng(132)
    a = dict(gain=np.abs(rng.normal(size=(12, 5))), loss=np.zeros((12, 5)), seen=(rng.random((12, 5)) > .1) * 1., choice=np.zeros((12, 5), int), person=np.repeat(np.arange(4), 3)); line(np.allclose(carried(a, 3)["base"], S4.with_base("fan", a)["base"]), "what a person carries from round to round is what script 124 carries")
    r0 = S9.start("rule", S9.OLD, None, 0); b0 = S9.start("nova", S9.OLD, None, 0); laws = {"law": law, "beside": dict(kind="nova", way=S9.OLD, p=E.host(b0), numbers=E.nums(b0), name="a made-up NOVA")}; two = dict(kind="rule", way=S9.OLD, p=E.host(r0), numbers=E.nums(r0), name="a made-up rule")
    def game(path, K, n, T, rounds, player, p, seed, win=False): pay = V.drift(n * rounds, rng, T)[..., :K]; pay = (rng.random(pay.shape) < (pay - pay.min()) / (pay.max() - pay.min())).astype(np.float32) if win else pay; ch = W.play(player, p, pay, seed); to_file(path, ch, pay, K, T, rounds, rng, f"k{K}p"); return ch
    A1, A2, A3 = (os.path.join(tmp, f"{x}.csv") for x in ("people_of_the_law", "people_of_a_rival", "win_or_nothing")); ch = game(A1, 4, 150, 60, 1, run, law_start(law), 1); raw = read(A1); Z = raw[4]["Z"][:, 0, :, 0]; on = ~np.isnan(Z); line(len(raw[4]["who"]) == 149 and raw[4]["dropped"] == 1 and (Z[on] == ch[1:][on] + 1).all() and .9 < on.mean() < 1, "the file is read as it was written; the person with half of the choices missing is left out")
    g = deal(raw[4]); parts = [group(raw[4], k) for k in range(FOLDS)]; line(sorted(np.concatenate([p[3] for p in parts])) == sorted(raw[4]["who"]) and all(len(p[0]["choice"]) + len(p[1]["choice"]) + len(p[2]["choice"]) == 149 for p in parts), "every person is judged once, by models of other people")
    full = pack(raw[4], np.arange(149), 1.); p = law_start(law); digits(False); l0 = S9.losses(run, p, full); d2 = {**full, "choice": np.where(full["seen"] > 0, full["choice"], 3), "gain": np.where(full["seen"] > 0, full["gain"], 9.).astype(np.float32)}; line(np.abs(S9.losses(run, p, d2) - l0).max() < 1e-5 and (l0[full["score"] == 0] == 0).all(), "a missed choice teaches the law nothing and is not judged"); u = law_start(two); line(np.isfinite(S9.losses(law_run(two), u, full)).all(), "the written rule plays the exam too"); digits(False)
    say(""); L, best = fit_all(raw, laws, how, os.path.join(tmp, "one"), RIVALS["exam1"][:2]); L[LEAVE] = L["rival"]; ok = report("exam1", raw, L, best, laws, say); line(ok, "people who follow the law: test 1 holds"); line(keeps(L, "law, nothing fitted")[0] > .9, "and the law keeps more than 90% with nothing fitted")
    kal, ks = R6.ONE[KALMAN]; kp = {**ks(None), "b": A(2.), "bonus": A(1.5), "stay": A(-.5)}; game(A2, 4, 150, 60, 1, kal, kp, 2); raw = read(A2); say(""); L, best = fit_all(raw, laws, how, os.path.join(tmp, "two"), RIVALS["exam1"][:2]); L[LEAVE] = L["rival"]; ok = report("exam1", raw, L, best, laws, say); line(not ok, "people who follow a rival: test 1 does not hold")
    far = dict(law, q={**q, "a": np.where(np.arange(S10.C) == S10.AT["pull"], -3., q["a"]).astype(np.float32), "b": (q["b"] * .3).astype(np.float32), "common": np.where(np.arange(S10.C) == S10.AT["clock"], 1.5, q["common"]).astype(np.float32)}); [game(A3, K, 80, 40, 2, run, law_start(far), 3 + K, True) for K in (2, 3)]; raw = read(A3); say(""); L, best = fit_all(raw, laws, how, os.path.join(tmp, "three"), RIVALS["exam2"][:2]); [L.setdefault(r, L["rival"]) for r in RIVALS["exam2"]]; report("exam2", raw, L, best, laws, say); a, b = keeps(L, "law, nothing fitted"), keeps(L, "law, fitted"); line(b[0] > a[0] + .1, "people of the same equation with other numbers, win or nothing, two and three options: fitting helps the law, as it must")
    C = load("p4check", "101_p4_check_task.py"); T = [C.made_up(n, np.random.default_rng([132, n])) for n in (30, 15, 20)]; raw = {3: dict(K=3, locked=[carried(d, len(d["choice"]) // (d["person"].max() + 1)) for d in T], who=np.array([str(i) for i in range(20)]), dropped=0)}; say(""); L, best = fit_all(raw, laws, how, os.path.join(tmp, "four"), RIVALS["exam3"][:2]); [L.setdefault(r, L["rival"]) for r in RIVALS["exam3"]]; report("exam3", raw, L, best, laws, say); line(all(np.isfinite(v).all() for v in L.values()), "the game with a told number of choices runs through")
    x = np.random.default_rng(5); n = np.full(862, 700.); hold = lambda m: np.mean([(lambda w: w["low"] > MARGIN and w["most"] > Z95)(lead(x.normal(m, .081, 862) * 700, np.zeros(862), n)) for _ in range(2000)]); a, b, c = hold(MARGIN), hold(.013), hold(.02); line(a < .07 and b > .8, f"test 1 with 862 people who differ as in Bahrami: a true lead of exactly {MARGIN} passes in {a:.0%} of the studies, .013 (as in our games) in {b:.0%}, .02 in {c:.0%}")
    say("\n" + ("THE REHEARSAL PASSED. The tables above are about made-up people and mean nothing" if good else "THE REHEARSAL FAILED")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; os.makedirs(OUT, exist_ok=True); S_ = []; say = lambda s="": (S_.append(s), print(s, flush=True)); t0 = time.time()
    def write(f): say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(os.path.join(OUT, f), "w").write("\n".join(S_) + "\n"); print("->", os.path.relpath(os.path.join(OUT, f), ROOT))
    if what not in ("rehearse", "freeze", "validation", "six", "exam1", "exam2", "exam3"): sys.exit("Say rehearse, freeze, validation, six, exam1, exam2 or exam3.")
    if what == "rehearse": ok = rehearse(say); write("rehearsal.txt"); sys.exit(not ok)
    if what == "freeze": freeze(); return
    url = next((a for a in sys.argv[2:] if re.search(r"osf\.io/[a-z0-9]{5}", a.lower())), None); file = {"validation": "0_validation.txt", "six": "2_six_games.txt", "exam1": "1_exam1.txt", "exam2": "3_exam2.txt", "exam3": "4_exam3.txt"}[what]
    if what != "validation" and ("--registered" not in sys.argv or not url): sys.exit("This is read only after the registration: add --registered https://osf.io/XXXXX")
    if what != "validation" and os.path.exists(os.path.join(OUT, file)): sys.exit(f"output/p4/exam/{file} exists. Every test is scored once.")
    S = as_registered(); laws = {k: get(os.path.join(FROZEN, f"{k}.pkl")) for k in ("law", "beside")}; say(f"Paper 4, {'VALIDATION people in the place of the test people: a test of the script, not a result' if what == 'validation' else 'the registered scoring, ' + url}, {what}, {time.strftime('%Y-%m-%d %H:%M')}\nFingerprint of the exam: {S['FINGERPRINT OF THE EXAM']}\n")
    if what in ("validation", "six"): T = load("p4tasks", "93_p4_tasks.py"); six({t: T.load(t, "validation") if what == "validation" else T.load(t, "test", allow_test=True) for t in TASKS}, laws, say)
    else: raw = exam3(True) if what == "exam3" else read(os.path.join(ROOT, "data-raw", f"p4_{what}.csv")); report(what, raw, *fit_all(raw, laws, HOW, os.path.join(OUT, what), RIVALS[what]), laws, say)
    write(file)
if __name__ == "__main__": main()
