#!/usr/bin/env python3
"""Paper 4: how small can the law get? Written December 29, 2026, before the registration and before script 129 was run on people.

NOVA with one set of numbers for all six games has 87 numbers (93 if first looks are kept): 6 kinds of player with 13 (14) numbers each, 6 shares, and 3 for the yardstick that everybody starts with. Alejandro: "87 is still an absurd
amount". This script only takes away or ties together. It adds no part to what a player does, so the parts stay closed. It starts from the version of NOVA that script 129 keeps.

Where the ideas come from. Claude: step by step (way 1), and one line in place of the kinds (way 2), after looking at the fitted numbers of script 124. Alejandro gave both to Gemini (Neon), which attacked them. Taken over from Neon: greedy
steps never find a tie between two numbers unless the tie is itself a step; one clock for perseverance, momentum and routes; the start value in units of the worth of a point; one gap between learning after a win and after a loss; win
frequency for one kind only, and that kind kept off the line; every shared constant is counted; one form for each tie and no search among formulas. All ties were thought of after looking at one fit: the paper says so.
So the numbers are first written in other coordinates. This changes nothing that the full version can do, but now each tie is one step:
  gap        learning after a loss = learning after a win + gap (logit)
  clock      how fast perseverance fades. Momentum and routes run on the same clock, each with a shift of its own (logit): share the shifts, and one clock runs all three
  start      the start value counted in units of the worth of a point
Way 1, KINDS   every round tries each single step and fits again from where it stands: share a number over all kinds; fix a number at the value that does nothing (gap 0, shift 0, a straight line of value, no fading ...) or take out a part;
               win frequency for one kind only; one kind of player less. The step that costs least for each number that it saves is taken, until 5 points are lost
Way 2, A LINE  the last version of way 1 that has lost at most a third of a point is written again: every person has one hidden number z, normally distributed, and each number that differed between the kinds is a + b z (logit or log where it
               was so before). The kind that uses win frequency most stays apart. Then the same rounds as in way 1; one more step: the kind apart goes
Fixed before the run (validation people; share = part of what our network predicts above chance, one set of numbers for all six games)
  1  THE SMALL LAW is the version with the fewest numbers, on either way, that has lost at most 1 point on average over the six games, at most 2 points in any game, and has not let a game fall from at least 90% to below 90%, all
     against the full version. The full version is fitted three times longer first (3 times 8,000 more steps, the best counts), so that the small ones do not win by more fitting
  2  IT TRAVELS AS WELL if, fitted to five games and judged in the sixth, its mean is at most 2 points below that of the full version. The same is done for the versions with about 40, 25 and 15 numbers
  3  If 1 and 2 hold, the small law takes NOVA's place in the registration, whether NOVA is the law or the small version beside it. If not, NOVA stays as script 129 left it
Counting: every number that is fitted counts, also shared shifts and shares. The normal distribution of z is summed at 11 points; that is arithmetic and no choice of the model, and the check compares them with 41 points.
Limits: the validation people choose the steps, so the shares are a little too good. The form is chosen with all six games, so "never met" is a little too good for the small versions: their numbers never saw the sixth game, but their
form did. The exam decides. Test people, the IGT and the exam's data are not read.

  ~/.venvs/p4/bin/python scripts/131_p4_shrink.py check      # made-up players of a small law: is a law of about that size found, and does it keep what they use?
  ~/.venvs/p4/bin/python scripts/131_p4_shrink.py games      # the six games. If it stops, run it again: finished rounds and models are kept
Writes output/p4/shrink/. Needs script 129 with its result, and all that it needs.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, glob, importlib.util, multiprocessing as mp, pickle, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
S9 = load("p4firstlooks", "129_p4_first_looks.py"); S4, V, W, E, M = S9.S4, S9.V, S9.W, S9.E, S9.M; jax, jnp, digits, J, tree, TASKS, F, GAP, ROUNDS = S9.jax, S9.jnp, S9.digits, S9.J, S9.tree, S9.TASKS, S9.F, S9.GAP, S9.ROUNDS; QUICK, CORES, st, get, Z95 = S9.QUICK, S9.CORES, S9.st, S9.get, S9.Z95
OUT = os.path.join(ROOT, "output", "p4", "shrink" if QUICK == 1 else "shrink_quick"); ONE = "None"

# ------------------------------------------------------------------ the law as a table: players x numbers, in the coordinates of the docstring
# Every number is own (each kind has its own; on the line a + b z), shared (one for everybody), odd (only the kind apart has it, 0 for the others) or out (fixed at the value that does nothing)
NAMES = ("win", "gap", "clock", "shift m", "shift r", "rho", "alpha", "start", "bf", "bp", "worth", "pull", "route", "first"); AT = {n: i for i, n in enumerate(NAMES)}; C = len(NAMES); OWN, SHARED, ODD, OUT_ = 0, 1, 2, 3
NOTHING = np.zeros(C, np.float32); NOTHING[AT["rho"]], NOTHING[AT["first"]] = 40, -40          # rho 40: nothing fades; first -40: c = 0; gap 0: one learning speed; alpha 0: value is a straight line; shift 0: exactly the same clock
WORDS = dict(zip(NAMES, ("learning speed", "gap between learning after a loss and after a win", "the clock", "shift of momentum's clock", "shift of the routes' clock", "how slowly options not chosen fade", "the curve of value", "the start value", "the weight of win frequency", "the weight of perseverance", "the worth of a point", "the pull of momentum", "the pull of routes", "first looks")))
FIX = {"gap": "one learning speed after wins and losses", "shift m": "momentum on exactly the same clock", "shift r": "routes on exactly the same clock", "rho": "no fading", "alpha": "a straight line of value", "start": "start value 0", "bf": "no win frequency", "bp": "no perseverance", "pull": "no momentum", "route": "no routes", "first": "no first looks"}
def points(n): z = np.linspace(-2.4, 2.4, n); h = np.exp(-z * z / 2); return z, h / h.sum()
NODES, HEIGHT = points(11)
def table(each):
    e = {k: np.asarray(v, float) for k, v in each.items()}; w = np.exp(e["worth"]); r = e["route"]; col = {"win": e["win"], "gap": e["lose"] - e["win"], "clock": -e["trace"], "shift m": e["stay_pace"] + e["trace"], "shift r": r[:, 1] + e["trace"], "rho": e["rho"], "alpha": e["alpha"], "start": e["q0"] / w, "bf": e["bf"], "bp": e["bp"], "worth": e["worth"], "pull": e["stay_pull"], "route": r[:, 0], "first": e.get("first", np.full(len(w), -40.))}
    return np.stack([col[k] for k in NAMES], 1).astype(np.float32)
def back(t):
    c = {k: t[:, i] for i, k in enumerate(NAMES)}; return dict(win=c["win"], lose=c["win"] + c["gap"], trace=-c["clock"], stay_pace=c["clock"] + c["shift m"], rho=c["rho"], alpha=c["alpha"], q0=c["start"] * jnp.exp(c["worth"]), bf=c["bf"], bp=c["bp"], worth=c["worth"], stay_pull=c["pull"], route=jnp.stack([c["route"], c["clock"] + c["shift r"]], 1), first=c["first"])
def law(p, first):
    own = table(p["rest"]["each"]); form = np.zeros(C, int); form[AT["first"]] = OWN if first else OUT_; return dict(own=own, common=own.mean(0), share=np.asarray(p["rest"]["share"], np.float32), eye={k: np.asarray(v, np.float32) for k, v in p["eye"].items()}), dict(line=False, form=form, kinds=np.ones(len(own), bool), odd=0)
def pack(q, f):
    fixed = dict(form=J([[float(f["form"][c] == k) for c in range(C)] for k in range(4)]))
    if f["line"]: fixed["apart"] = J(0. if f["apart"] else -1e9)
    else: fixed.update(kinds=J(np.where(f["kinds"], 0., -1e9)), odd=J(np.eye(len(f["kinds"]))[f["odd"]]))
    return {**tree(jnp.asarray, q), "fixed": fixed}
def rows(p, line, nodes=NODES, height=HEIGHT):
    """The players: a table and the logarithm of how common each row is. The form is data and not code, so two compiled models (kinds, line) serve every form."""
    fx = tree(jax.lax.stop_gradient, p["fixed"]); own, shared, odd, out = fx["form"]; rest = shared * p["common"] + out * jnp.asarray(NOTHING)
    if not line: return own * p["own"] + rest + odd * p["own"] * fx["odd"][:, None], p["share"] + fx["kinds"]
    z = jnp.asarray(nodes, p["a"].dtype); s = p["apart share"] + fx["apart"]; t = jnp.concatenate([own * (p["a"] + z[:, None] * p["b"]) + rest, (own * p["apart"] + rest + odd * p["apart"])[None]]); return t, jnp.concatenate([jnp.log(jnp.asarray(height, p["a"].dtype)) - jax.nn.softplus(s), -jax.nn.softplus(-s)[None]])
@functools.lru_cache(None)
def runner(remember, line, fine=False):
    g = S9.kinds(S9.nova_one, remember); n, h = points(41) if fine else (NODES, HEIGHT)
    def run(p, d, K): t, w = rows(p, line, n, h); return g(dict(share=w, each=back(t)), S4.felt(p["eye"], "both", d), K)
    return run
def size(f):
    s = list(f["form"])
    if f["line"]: return s.count(OWN) * (3 if f["apart"] else 2) + s.count(SHARED) + s.count(ODD) + (1 if f["apart"] else 0) + 3
    k = int(f["kinds"].sum()); return s.count(OWN) * k + s.count(SHARED) + s.count(ODD) + (k if k > 1 else 0) + 3
def copy(q, f): return {k: (dict(v) if isinstance(v, dict) else np.array(v)) for k, v in q.items()}, {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in f.items()}
VARY = lambda f: ("a", "b", "apart") if f["line"] else ("own",)
def common_of(q, f):
    """What everybody would share: the mean over the players."""
    if f["line"]: return q["a"]
    w = np.where(f["kinds"], np.exp(q["share"] - q["share"][f["kinds"]].max()), 0.); return (w / w.sum()) @ q["own"]
def tidy(q, f):
    """Clocks that nothing runs on are out. If perseverance is out, the clock is that of the first part that is left, so that no number is counted that does nothing."""
    i, on = AT, lambda k: f["form"][AT[k]] != OUT_
    if not on("pull"): f["form"][i["shift m"]] = OUT_
    if not on("route"): f["form"][i["shift r"]] = OUT_
    if not on("bp"):
        lead = "shift m" if on("pull") else "shift r" if on("route") else None
        if lead is None: f["form"][i["clock"]] = OUT_
        elif on(lead):          # the clock takes over the shift of the part that leads now
            c, l, r = i["clock"], i[lead], i["shift r"]; st_ = lambda k: f["form"][k]
            def move(to, sign):
                own = OWN in (st_(to), st_(l)); 
                for v in VARY(f): base = lambda k: q[v][..., k] if st_(k) == OWN else (q["common"][k] if v != "b" and st_(k) == SHARED else 0.); new = base(to) + sign * base(l); q[v][..., to] = new
                q["common"][to] = (q["common"][to] if st_(to) == SHARED else 0.) + sign * (q["common"][l] if st_(l) == SHARED else 0.); return OWN if own else SHARED
            if lead == "shift m" and on("route"): new_r = move(r, -1.)
            new_c = move(c, 1.)
            if lead == "shift m" and on("route"): f["form"][r] = new_r
            f["form"][c] = new_c; f["form"][l] = OUT_
    return q, f
def steps_from(q, f):
    """Every single step that makes the law smaller: (name, numbers, form)."""
    out = []; many = f["line"] or f["kinds"].sum() > 1; mean = common_of(q, f)
    def add(name, change): a, b = copy(q, f); change(a, b); a, b = tidy(a, b); out.append((name, a, b)) if size(b) < size(f) else None
    for k, c in AT.items():
        if f["form"][c] == OWN and many:
            def share(a, b, c=c): b["form"][c] = SHARED; a["common"][c] = mean[c]
            add(f"share {WORDS[k]}", share)
        if k in FIX and f["form"][c] != OUT_:
            def fix(a, b, c=c): b["form"][c] = OUT_
            add(f"{FIX[k]}", fix)
    if f["form"][AT["bf"]] == OWN and many and (not f["line"] or f["apart"]):
        def lone(a, b):
            b["form"][AT["bf"]] = ODD
            if not f["line"]: b["odd"] = int(np.argmax(np.where(f["kinds"], np.abs(q["own"][:, AT["bf"]]), -1)))
        add("win frequency for one kind only", lone)
    if f["line"] and f["apart"]:
        def gone(a, b): b["apart"] = False; b["form"][b["form"] == ODD] = OUT_
        add("the kind apart goes", gone)
    if not f["line"] and many:
        w = np.where(f["kinds"], np.exp(q["share"] - q["share"][f["kinds"]].max()), 0.); w = w / w.sum()
        for k in np.flatnonzero(f["kinds"]):
            def less(a, b, k=k):
                b["kinds"][k] = False
                if k == f["odd"]: b["form"][b["form"] == ODD] = OUT_
            add(f"one kind less ({w[k]:.0%} of the players)", less)
    return out
def on_a_line(q, f):
    """The kinds written as one line and one kind apart. The start: the main axis of the differences between the kinds."""
    c = AT["bf"]; k = f["kinds"].copy(); odd = f["odd"] if f["form"][c] == ODD else int(np.argmax(np.where(k, np.abs(q["own"][:, c]), -1))); w = np.where(k, np.exp(q["share"] - q["share"][k].max()), 0.); w = w / w.sum(); s = float(w[odd]); k[odd] = False; v = w[k] / w[k].sum(); x = q["own"][k]; use = f["form"] == OWN; m = v @ x; sd = np.sqrt(v @ (x - m) ** 2) + 1e-6; u = np.linalg.svd(np.sqrt(v)[:, None] * ((x - m) / sd)[:, use], full_matrices=False)[0][:, 0]; z = u / np.sqrt(v); z = (z - v @ z) / np.sqrt(v @ (z - v @ z) ** 2 + 1e-9)
    return dict(a=m.astype(np.float32), b=((v * z) @ x).astype(np.float32), apart=np.array(q["own"][odd]), common=np.array(q["common"]), eye=dict(q["eye"]), **{"apart share": np.float32(np.log(s / (1 - s)))}), dict(line=True, apart=True, form=f["form"].copy())

# ------------------------------------------------------------------ fitting
def ready(data, gap, remember): global REMEMBER; REMEMBER = remember; F.update(data); GAP.update(gap); digits(False)
def host(p): return {k: tree(np.asarray, v) for k, v in p.items() if k != "fixed"}
def refit(a): i, q, f, games, steps, seed, lr = a; run = runner(REMEMBER, f["line"]); p = S9.together(run, pack(q, f), games, steps, seed, lr, every=max(20, min(200, steps // 2))); return i, host(p), S9.score(run, p, games)
def judged(a): q, f, games = a; run = runner(REMEMBER, f["line"]); p = pack(q, f); return {t: S9.losses(run, p, F[t][1]) for t in games}
def away_job(a):
    j, f, game, s, first, games = a; file = os.path.join(OUT, "models", f"{j}_{game}_{s}.pkl")
    if not os.path.exists(file):
        q, g = law(tree(np.asarray, S9.start("nova", S9.FIRST if first else S9.OLD, game, s)), first); play = [t for t in games if t != game]
        if f["line"]: q, _ = on_a_line(q, g)
        q["common"] = common_of(q, g if not f["line"] else f).astype(np.float32); _, q, l = refit((0, q, f, play, st(4000), s, .02)); pickle.dump(dict(q=q, fit=l, L=judged((q, f, [game]))[game]), open(file + ".tmp", "wb")); os.replace(file + ".tmp", file)
    return a
def save(x, file): pickle.dump(x, open(file + ".tmp", "wb")); os.replace(file + ".tmp", file)
def way(P, q, f, top, games, keep, down, name):
    """One way down. top: score of the full version. Every round is kept in the folder. Returns a list of versions: step, numbers, form, score."""
    file = lambda i: os.path.join(keep, f"{name}_{i:02d}.pkl"); os.makedirs(keep, exist_ok=True); path = []; t0 = time.time()
    while os.path.exists(file(len(path))): path.append(get(file(len(path))))
    def add(v): save(v, file(len(path))); path.append(v)
    if not path: _, q, l = P.apply(refit, ((0, q, f, games, st(3000), 0, .01),)); add(dict(step="the full version, in other coordinates" if name == "kinds" else "the kinds on one line, one kind apart", q=q, f=f, score=l))
    while path[-1]["score"] - top <= down:
        now = path[-1]; todo = steps_from(now["q"], now["f"])
        if not todo: break
        got = {i: (q, l) for i, q, l in P.imap_unordered(refit, [(i, q, f, games, st(400), len(path), .01) for i, (_, q, f) in enumerate(todo)], 1)}; cost = lambda i: (got[i][1] - now["score"]) / (size(now["f"]) - size(todo[i][2])); best = min(got, key=cost); step, _, f = todo[best]
        _, q, l = P.apply(refit, ((0, got[best][0], f, games, st(1200), 100 + len(path), .01),)); q, l = (q, l) if l < got[best][1] else got[best]; add(dict(step=step, q=q, f=f, score=l, tried={todo[i][0]: got[i][1] for i in got})); print(f"  {name}, round {len(path) - 1}: {step}; {size(f)} numbers, lost {(l - top) * 100:+.2f} points; {(time.time() - t0) / 60:.0f} minutes", flush=True)
    return path
def go_down(P, q, f, games, keep, down=.05):
    """The full version, fitted longer; way 1; way 2."""
    file = os.path.join(keep, "full.pkl"); os.makedirs(keep, exist_ok=True)
    if not os.path.exists(file): r = P.map(refit, [(s, q, f, games, st(8000), 50 + s, lr) for s, lr in enumerate((.005, .01, .02))]); _, q, l = min(r, key=lambda x: x[2]); save(dict(step="the full version", q=q, f=f, score=l), file)
    full = get(file); print(f"The full version is fitted: {size(f)} numbers", flush=True); one = way(P, full["q"], f, full["score"], games, keep, down, "kinds"); ok = [v for v in one if v["score"] - full["score"] <= .01 / 3 and v["f"]["kinds"].sum() >= 3]; two = way(P, *on_a_line(ok[-1]["q"], ok[-1]["f"]), full["score"], games, keep, down, "line") if ok else []; return [full] + one + two, len(one)
def smallest(path, S):
    """Rule 1. S: the share of every game, for every version; the first one is the full version."""
    ok = [np.mean(list(S[0].values())) - np.mean(list(s.values())) <= .01 and all(S[0][t] - s[t] <= .02 for t in s) and not any(S[0][t] >= .9 > s[t] for t in s) for s in S]; return min((i for i, o in enumerate(ok) if o), key=lambda i: (size(path[i]["f"]), -np.mean(list(S[i].values()))))
def describe(v, say):
    f, q = v["f"], v["q"]; named = lambda s: [c for c in range(C) if f["form"][c] == s]; e = q["eye"]
    if f["line"]: say(f"  every person has one hidden number z (mean 0, spread 1){', and ' + format(1 / (1 + np.exp(-float(q['apart share']))), '.0%') + ' of the players are a kind apart' if f['apart'] else ''}"); say("  on the line, a + b z" + (" [the kind apart]" if f["apart"] else "") + ": " + ("; ".join(f"{WORDS[NAMES[c]]} {q['a'][c]:+.2f} {q['b'][c]:+.2f} z" + (f" [{q['apart'][c]:+.2f}]" if f["apart"] else "") for c in named(OWN)) or "none")); say(f"  only the kind apart: {'; '.join(f'{WORDS[NAMES[c]]} ({q[chr(97) + chr(112) + chr(97) + chr(114) + chr(116)][c]:+.2f})' for c in named(ODD)) or 'nothing'}")
    else: k = f["kinds"]; w = np.exp(q["share"][k] - q["share"][k].max()); w = w / w.sum(); o = np.argsort(-w); say(f"  kinds of player: {', '.join(f'{x:.0%}' for x in w[o])}"); say("  own numbers of each kind: " + ("; ".join(f"{WORDS[NAMES[c]]} ({', '.join(f'{x:+.2f}' for x in q['own'][k][o, c])})" for c in named(OWN)) or "none")); say(f"  only one kind: {'; '.join(f'{WORDS[NAMES[c]]} ' + format(q['own'][f['odd'], c], '+.2f') for c in named(ODD)) or 'nothing'}")
    say("  the same for everybody: " + ("; ".join(f"{WORDS[NAMES[c]]} ({q['common'][c]:+.2f})" for c in named(SHARED)) or "none")); say("  fixed or out: " + (", ".join(FIX[NAMES[c]] for c in named(OUT_) if NAMES[c] in FIX) or "nothing")); say(f"  the yardstick at the start: {np.exp(float(e['count'])):.1f} outcomes, level {float(e['level']):+.2f}, spread {np.exp(float(e['spread'])):.2f}\n  (speeds and gaps are logits, the worth of a point is a logarithm)")

# ------------------------------------------------------------------ the six games
def games(say):
    src = os.path.join(ROOT, "output", "p4", "first_looks" if QUICK == 1 else "first_looks_quick"); text = open(os.path.join(src, "summary.txt")).read() if os.path.exists(os.path.join(src, "summary.txt")) else sys.exit("Script 129 has no result yet."); kept = re.search(re.escape(f"  {S9.NAME['nova']}:\n") + r"(?:    .*\n)*?    Final version: ([^.]+)\.", text).group(1); first, remember = kept in S9.LOOKS, kept in S9.KEEPS
    start = min((get(p) for p in glob.glob(os.path.join(src, "models", f"nova_{S9.TAG[kept]}_{ONE}_*.pkl"))), key=lambda r: r["fit"]); q, f = law(start["p"], first); T = load("p4tasks", "93_p4_tasks.py"); data = {t: tuple(S9.by_person(t, T.load(t, g)) for g in ("train", "validation")) for t in TASKS}; D = {t: data[t][1] for t in TASKS}; n = {t: D[t]["score"].sum() for t in TASKS}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in TASKS}; os.makedirs(os.path.join(OUT, "models"), exist_ok=True); digits(False); plain = lambda t: {k: v for k, v in D[t].items() if k not in ("base", "rounds_each")}; net = {}
    for t in TASKS: net[t] = float(np.mean([E.net_losses(get(x)["p"], plain(t))[0].sum() for x in sorted(glob.glob(os.path.join(S9.FROZEN, f"{t}_network_*.pkl")))])); jax.clear_caches()
    gap = {t: float((ch[t] - net[t]) / n[t]) for t in TASKS}; keeps = lambda t, l: float((ch[t] - l.sum()) / (ch[t] - net[t])); ready(data, gap, remember); print(f"NOVA from script 129: {kept}, {size(f)} numbers. On {CORES} cores", flush=True)
    with mp.get_context("spawn").Pool(CORES, initializer=ready, initargs=(data, gap, remember)) as P:
        path, turn = go_down(P, q, f, list(TASKS), os.path.join(OUT, "way")); L = P.map(judged, [(v["q"], v["f"], TASKS) for v in path], 1); S = [{t: keeps(t, l[t]) for t in TASKS} for l in L]; small = smallest(path, S); sizes = [size(v["f"]) for v in path]; mean = lambda s: np.mean(list(s.values())); near = lambda x: min(range(len(path)), key=lambda i: (abs(sizes[i] - x) > 2, -mean(S[i]) if abs(sizes[i] - x) <= 2 else abs(sizes[i] - x))); look = sorted({0, small} | {near(x) for x in (40, 25, 15)}); jobs = [(j, path[j]["f"], t, s, first, list(TASKS)) for j in look for t in TASKS for s in (0, 1)]; print(f"{len(jobs)} fits for games never met", flush=True)
        for i, _ in enumerate(P.imap_unordered(away_job, jobs, 1), 1): print(f"  {i}/{len(jobs)}", flush=True)
    away = {(j, t): min((get(os.path.join(OUT, "models", f"{j}_{t}_{s}.pkl")) for s in (0, 1)), key=lambda r: r["fit"])["L"] for j in look for t in TASKS}; row = lambda name, g: say(f"  {name:68s}" + "".join(f"{g(t):>13s}" for t in TASKS)); A = {j: {t: max(0., keeps(t, away[j, t])) for t in TASKS} for j in look}; label = lambda j: f"{sizes[j]} numbers, {'line' if path[j]['f']['line'] else 'kinds'}" + (" (THE SMALL LAW)" if j == small and small else " (the full version)" if j == 0 else "")
    say(f"Paper 4: how small can the law get? {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read.\nThe start: NOVA as script 129 left it ({kept}), {size(f)} numbers. {sum(len(v.get('tried', {})) for v in path)} smaller forms were tried.\n\nOne set of numbers for all six games: share of what our network predicts above chance"); say(f"  {'numbers':>7s}  {'step':59s}" + "".join(f"{t:>13s}" for t in TASKS) + f"{'mean':>9s}")
    for i, v in enumerate(path):
        if i in (1, turn + 1): say(f"  {'WAY 1, KINDS' if i == 1 else 'WAY 2, A LINE'}")
        say(f"  {sizes[i]:>7d}  {v['step']:59s}" + "".join(f"{S[i][t]:>13.1%}" for t in TASKS) + f"{mean(S[i]):>9.1%}" + ("   <- THE SMALL LAW" if i == small and small else ""))
    say("\nA GAME THAT IT HAS NEVER MET (fitted to the other five)"); row("", str); [row(label(j), lambda t: f"{A[j][t]:.1%}") for j in look]; say("  means: " + ", ".join(f"{label(j)} {mean(A[j]):.1%}" for j in look)); [row("loss in nats per choice: " + label(j), lambda t: f"{away[j, t].sum() / n[t]:.4f}") for j in sorted({0, small})]
    if small: row("the small law against the full version, never met: z (above 0: better)", lambda t: f"{M.zscore(away[0, t], away[small, t], D[t]):+.1f}"); row("the same, one set for all six games: z", lambda t: f"{M.zscore(L[0][t], L[small][t], D[t]):+.1f}")
    travels = mean(A[small]) >= mean(A[0]) - .02; say(f"\nTHE VERDICTS\n  1 {'THE SMALL LAW HAS ' + str(sizes[small]) + ' NUMBERS (' + ('one line' if path[small]['f']['line'] else 'kinds') + '), from ' + str(sizes[0]) if small else 'NOTHING COULD BE TAKEN AWAY'}: mean {mean(S[small]):.1%} against {mean(S[0]):.1%}, largest loss in a game {max(S[0][t] - S[small][t] for t in TASKS) * 100:.1f} points; below 90% in {', '.join(t for t in TASKS if S[small][t] < .9) or 'no game'}\n  2 {'IT TRAVELS AS WELL' if travels else 'IT DOES NOT TRAVEL AS WELL'}: never met {mean(A[small]):.1%} against {mean(A[0]):.1%}\n  3 {'THE SMALL LAW TAKES THE PLACE OF NOVA' if small and travels else 'NOVA STAYS AS SCRIPT 129 LEFT IT'}"); say("\nThe small law"); describe(path[small], say)

# ------------------------------------------------------------------ made-up players of a small law
def truth():
    """Everybody on one line: learning speed, the worth of a point and the pull of momentum go with z. Shared: the clock, momentum's shift, fading, start value, perseverance. No win frequency, no routes, one learning speed, a straight line of value: 3 x 2 + 5 + 3 = 14 numbers."""
    a = np.array([.5, 0, -.3, -1., 0, 2., 0, .4, 0, -.8, .9, 2.5, 0, -40], np.float32); b = np.zeros(C, np.float32); b[[AT["win"], AT["worth"], AT["pull"]]] = (1.2, .6, -1.6); form = np.full(C, SHARED); form[[AT[k] for k in ("win", "worth", "pull")]] = OWN; form[[AT[k] for k in ("gap", "shift r", "alpha", "bf", "route", "first")]] = OUT_
    return dict(a=a, b=b, apart=a.copy(), common=a.copy(), eye={k: np.float32(v) for k, v in dict(count=1., level=.6, spread=-.6).items()}, **{"apart share": np.float32(-3)}), dict(line=True, apart=False, form=form)
def made(kind, n, seed, run, p):
    rng = np.random.default_rng([131, seed])
    if kind == "restless": pay = V.drift(n, rng, 100); d = V.pack(W.play(run, p, pay, seed), pay)
    else: mu = rng.normal(.4, .3, (n * 6, 1, 2)); pay = (mu + rng.normal(0, .1, (n * 6, 10, 2))).astype(np.float32); d = {**V.pack(W.play(run, p, pay, seed), pay), "person": np.repeat(np.arange(n), 6), "batch": 240}
    return S9.by_person("fan" if kind == "fan" else "restless", d)
def check(say):
    good = True; digits(False)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    for first in (False, True): p0 = S9.start("nova", S9.FIRST if first else S9.OLD, None, 0); q, f = law(tree(np.asarray, p0), first); d = made("restless", 6, 1, runner(False, False), pack(q, f)); b = S9.batch(d, np.arange(6)); a = np.asarray(S9.runner("nova", S9.FIRST if first else S9.OLD)(p0, b, 4)); c = np.asarray(runner(False, False)(pack(q, f), b, 4)); line(np.abs(a - c).max() < 1e-3 and size(f) == E.nums(p0), f"in the other coordinates it is still script 129's NOVA{' with first looks' if first else ''}: {size(f)} numbers, largest difference {np.abs(a - c).max():.0e}")
    see = lambda q, f: np.asarray(runner(False, f["line"])(pack(q, f), b, 4)); rng = np.random.default_rng(3); worst = 0.; tried = 0
    for g in (f, on_a_line(q, f)[1]):          # tidying up the clocks must not change the players; what is shared, out or gone must not matter; every step must save numbers
        u = q if not g["line"] else on_a_line(q, f)[0]
        for part in (("bp",), ("bp", "pull"), ("pull",), ("bp", "route")):
            x, y = copy(u, g); y["form"][[AT[k] for k in part]] = OUT_
            if "pull" in part and "bp" in part: pass
            x2, y2 = tidy(*copy(x, y)); worst = max(worst, np.abs(see(x, y) - see(x2, y2)).max()); tried += 1
        for name, x, y in steps_from(u, g):
            z, _ = copy(x, y); [z[v].__setitem__((..., y["form"] != OWN) if v == "b" or not (y["form"] == ODD).any() else (..., (y["form"] != OWN) & (y["form"] != ODD)), 9.) for v in VARY(y)]; z["common"] = np.where(y["form"] == SHARED, z["common"], -7.).astype(np.float32); worst = max(worst, np.abs(see(x, y) - see(z, y)).max()); tried += 1
    line(worst < 1e-3, f"numbers that are shared, fixed or out are really not used, and tidying up the clocks changes no player: {tried} forms, largest difference {worst:.0e}")
    q, f = truth(); p = pack(q, f); run = runner(False, True);     TG = ("restless", "fan"); data = {t: tuple(made(t, n, 10 * i + j, run, p) for j, n in enumerate((st(400) if t == "restless" else st(200), 100, 100))) for i, t in enumerate(TG)}; F.update(data); tru = {t: S9.losses(run, p, F[t][1]) for t in TG}; w = max(abs(tru[t].sum() - S9.losses(runner(False, True, True), p, F[t][1]).sum()) / F[t][1]["score"].sum() for t in TG); line(w < .001 and size(f) == 14, f"the made-up law has {size(f)} numbers; 11 points for z are as good as 41 (difference {w:.0e} nats per choice)"); ch = {t: np.log(F[t][1]["n_options"]) * F[t][1]["score"].sum() for t in TG}; gap = {t: float((ch[t] - tru[t].sum()) / F[t][1]["score"].sum()) for t in TG}
    q0, f0 = law(tree(np.asarray, S9.start("nova", S9.OLD, None, 1)), False); f0["kinds"] = np.arange(6) < 4; import shutil; keep = os.path.join(OUT, "check_way"); shutil.rmtree(keep, ignore_errors=True)
    with mp.get_context("spawn").Pool(CORES, initializer=ready, initargs=(data, gap, False)) as P: ready(data, gap, False); path, turn = go_down(P, q0, f0, list(TG), keep, down=.03)
    S = [{t: float((ch[t] - l.sum()) / (ch[t] - tru[t].sum())) for t, l in judged((v["q"], v["f"], TG)).items()} for v in path]; i = smallest(path, S); v = path[i]; g = v["f"]["form"]; av = lambda s: np.mean(list(s.values())); show = lambda a, z: ", ".join(f"{size(x['f'])} ({av(y):.1%})" for x, y in zip(path[a:z], S[a:z])); say(f"  the full version {show(0, 1)}\n  way 1, kinds: {show(1, turn + 1)}\n  way 2, a line: {show(turn + 1, None)}")
    line(av(S[i]) >= .97, f"the small law has {size(v['f'])} numbers (the players' law 14, the start {size(f0)}) and keeps {av(S[i]):.1%} of what the players' own law predicts"); line(size(v["f"]) <= 20, "it is not much larger than the players' law"); line(all(g[AT[k]] == OUT_ for k in ("bf", "route")), "win frequency and routes, which the players do not use, are out"); line(g[AT["pull"]] == OWN, "the pull of momentum, which differs most between the players, is still there and still differs")
    say("\nThe law that was found"); describe(v, say); say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
