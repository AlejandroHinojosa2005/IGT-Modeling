#!/usr/bin/env python3
"""Paper 4, exploratory, after the registration and before any test person is scored: how small can the law get? Written December 29, 2026.

The law is our written rule with 303 numbers: three kinds of player with 99 numbers each, 3 shares, 3 for the yardstick. Script 131 made NOVA smaller (87 to 77); nobody had tried the law itself. The registration
says what is done here ("Other planned analysis"): numbers are taken away step by step on the training and validation people of the six games, by the rule that was used for NOVA; the small law is committed before
scoring, scored by a script of its own, and no test depends on it.
  The law's numbers, for one kind of player     each of the 4 copies: what an outcome adds (4: always, gain, loss, won or lost), speed when chosen, speed when not, what it adds to an option not chosen (4), how the
                                                speed follows the outcome (4), its place in the bend (4) = 18; the bend 8 more; the last three outcomes 12; momentum 2; gears 3; routes 2
  Steps      every round tries: the same for all kinds (one group of numbers, or a whole copy); one part less (others, speeds, bend, replaying, momentum, gears, routes); one copy less; one unit of the bend less; the oldest
             of the three outcomes less; one input less in a table (for example "won or lost"); one kind of player less. All steps are fitted for a short time, the 14 cheapest per saved number longer, the winner longest
             A group that becomes the same for all kinds starts from the mean of the kinds and from the most common kind; the better start counts
  Before     the copies of the kinds are put in the same order (this changes no prediction), so that "the same for all kinds" compares like with like
  Which step is taken, among those that keep the rule below (if none does, among all): first the steps that lose nothing, the one that saves most numbers; else the one that costs least for each number saved. The way down
             ends after four rounds outside the rule or 3 lost points
Fixed before the run (validation people; share = part of what our network predicts above chance, one set of numbers for all six games)
  1  THE SMALL LAW is the version with the fewest numbers that has lost at most 1 point on average and at most 2 points in any game, and keeps at least 90% in every game. It is compared with the full version after that one was
     fitted three times longer, so that the small ones do not win by more fitting
  2  IT TRAVELS AS WELL if, fitted to five games and judged in the sixth, its mean is at most 2 points below that of the law. Both get the same four fits: script 129's two models, each fitted on twice for 4,000 steps
  3  If there is a small law, it is frozen (output/p4/small_law/small_law.pkl) and goes along in Tests 1 to 4, described. The law of the registration stays the law, whatever comes out here
Changed December 30, 2026, before the first run, after an outside audit (Gemini): which step is taken when several lose nothing (a loss below zero was divided by the numbers saved, so the smallest step won); the law gets as
many fits as the small law in verdict 2 (it had two, the small law four); a fit that breaks down is not used; old files of another version of this script are not used; the check is judged on people who chose nothing.
Limits: on a trial with a win of 1 and a loss of 1 the law sees 0 (script 124 takes the difference); this is part of the registered law and stays. The shares of the kinds count as three numbers, as in the registered 303.
The validation people choose the steps, so the shares are a little too good. The form was chosen with all six games, so "never met" is a little too good too. The new games decide. Test people, the IGT and the new
data are not read, and it stops if anything was scored already.

  ~/.venvs/p4/bin/python scripts/139_p4_small_law.py check      # made-up players of a small rule: is a small rule found, and does it keep what they use?
  ~/.venvs/p4/bin/python scripts/139_p4_small_law.py games      # the six games. If it stops, run it again: finished rounds and models are kept
Writes output/p4/small_law/. Needs script 129's models, the frozen law and all that script 131 needs.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, glob, hashlib, importlib.util, itertools, multiprocessing as mp, pickle, shutil, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BASE = os.path.join(ROOT, "output", "p4")
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
S9 = load("p4firstlooks", "129_p4_first_looks.py"); S4, V, W, E, M = S9.S4, S9.V, S9.W, S9.E, S9.M; jax, jnp, digits, tree, TASKS, F, GAP = S9.jax, S9.jnp, S9.digits, S9.tree, S9.TASKS, S9.F, S9.GAP; QUICK, CORES, st, get = S9.QUICK, S9.CORES, S9.st, S9.get; OUT = os.path.join(BASE, "small_law" if QUICK == 1 else "small_law_quick"); GO_ON = 14

# ------------------------------------------------------------------ the law as a table: kinds x 99 numbers. Every number is own (each kind has its own), shared (one for everybody) or out (0, which does nothing)
SHAPE = dict(w=(4, 4), chosen=(4,), other=(4,), fed_other=(4, 4), fast=(4, 4), A=(4, 4), a=(4,), v=(4,), back=(3, 4), stay_pull=(), stay_pace=(), gear_pull=(), gear_move=(2,), route=(2,)); AT, N = {}, 0
for k_, s_ in SHAPE.items(): n_ = int(np.prod(s_)) if s_ else 1; AT[k_] = np.arange(N, N + n_).reshape(s_); N += n_
OWN, SHARED, OUT_ = 0, 1, 2; INPUT = dict(w=("always", "gain", "loss", "won or lost"), fed_other=("always", "gain", "loss", "won or lost"), fast=("gain", "loss", "won or lost", "surprise"), back=("always", "gain", "loss", "won or lost"))
TABLE = dict(w="what an outcome adds", fed_other="what it adds to an option not chosen", fast="how the speed follows the outcome", back="the last three outcomes")
def copy_of(l): return np.concatenate([np.atleast_1d(AT[k][l]).ravel() for k in ("w", "chosen", "other", "fed_other", "fast", "A")])
def unit_of(u): return np.r_[AT["A"][:, u], AT["a"][u], AT["v"][u]]
GROUPS = {"what an outcome adds": AT["w"].ravel(), "speed of a chosen option": AT["chosen"], "speed of an option not chosen": AT["other"], "what an outcome adds to options not chosen": AT["fed_other"].ravel(), "how the speed follows the outcome": AT["fast"].ravel(), "the bend": np.r_[AT["A"].ravel(), AT["a"], AT["v"]], "the last three outcomes": AT["back"].ravel(),
          "the pull of momentum": AT["stay_pull"].ravel(), "the pace of momentum": AT["stay_pace"].ravel(), "the pull of the second gear": AT["gear_pull"].ravel(), "how the gears change": AT["gear_move"], "the pull of routes": AT["route"][:1], "the pace of routes": AT["route"][1:]}
PARTS = {"no learning about options not chosen": AT["fed_other"].ravel(), "one speed for all outcomes": AT["fast"].ravel(), "no bend": AT["v"], "no replaying": AT["back"].ravel(), "no momentum": AT["stay_pull"].ravel(), "no gears": AT["gear_pull"].ravel(), "no routes": AT["route"][:1]}
def flat(each): return np.concatenate([np.asarray(each[k], float).reshape(len(each["chosen"]), -1) for k in SHAPE], 1)
def back(t): return {k: t[:, AT[k].ravel()].reshape((t.shape[0],) + SHAPE[k]) for k in SHAPE}
sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def in_order(t, share):
    """The copies and the units of the bend of every kind in the order that fits the most common kind best. No prediction changes."""
    t = np.array(t, float); lead = int(np.argmax(share)); see = lambda r, o: np.concatenate([r[AT["w"][list(o)]].ravel(), 4 * sg(r[AT["chosen"][list(o)]]), 4 * sg(r[AT["other"][list(o)]]), r[AT["fed_other"][list(o)]].ravel()]); four = list(itertools.permutations(range(4)))
    for i in range(len(t)):
        if i == lead: continue
        o = min(four, key=lambda o: ((see(t[i], o) - see(t[lead], range(4))) ** 2).sum()); r = t[i].copy()
        for l, m in enumerate(o): t[i][copy_of(l)] = r[copy_of(m)]
        r = t[i].copy(); gap = lambda u, m, s: ((s * r[unit_of(m)] - t[lead][unit_of(u)]) ** 2).sum(); best = min(((sum(min((gap(u, m, s), s) for s in (1, -1))[0] for u, m in enumerate(o)), o) for o in four))[1]
        for u, m in enumerate(best): t[i][unit_of(u)] = min((gap(u, m, s), s) for s in (1, -1))[1] * r[unit_of(m)]
    return t
def law(p):
    share = np.array(p["rest"]["share"], float); own = in_order(flat(p["rest"]["each"]), share); return dict(own=own, common=mean_of(own, share, np.ones(len(own), bool)), share=share, eye={k: np.asarray(v, float) for k, v in p["eye"].items()}), dict(form=np.zeros(N, int), kinds=np.ones(len(own), bool))
def common(share, kinds): w = np.where(kinds, np.exp(share - share[kinds].max()), 0.); return w / w.sum()
def mean_of(own, share, kinds): return common(share, kinds) @ own
def pack(q, f): return {**tree(jnp.asarray, q), "fixed": dict(own=jnp.asarray((f["form"] == OWN) * 1.), shared=jnp.asarray((f["form"] == SHARED) * 1.), kinds=jnp.asarray(np.where(f["kinds"], 0., -1e9)))}
def host(p): return {k: tree(np.asarray, v) for k, v in p.items() if k != "fixed"}
@functools.lru_cache(None)
def runner():
    """The form is data and not code, so one compiled model serves every form."""
    g = S9.kinds(S9.rule_one, False)
    def run(p, d, K): x = tree(jax.lax.stop_gradient, p["fixed"]); return g(dict(share=p["share"] + x["kinds"], each=back(p["own"] * x["own"] + p["common"] * x["shared"])), S4.felt(p["eye"], "both", d), K)
    return run
def as_rule(q, f): t = (q["own"] * (f["form"] == OWN) + q["common"] * (f["form"] == SHARED))[f["kinds"]]; return dict(eye=dict(q["eye"]), rest=dict(each={k: np.asarray(v) for k, v in back(t).items()}, share=np.asarray(q["share"])[f["kinds"]]))          # in script 129's form: every scoring script can run it
def size(f): k = int(f["kinds"].sum()); return int((f["form"] == OWN).sum()) * k + int((f["form"] == SHARED).sum()) + (k if k > 1 else 0) + 3
def tidy(form):
    """What can do nothing any more is not counted: the rest of a copy that adds nothing, of a unit of the bend that is not heard, and the paces of parts that are gone."""
    o = form == OUT_; gone = lambda i: form.__setitem__(i, OUT_)
    for l in range(4):
        if o[AT["w"][l]].all() and o[AT["fed_other"][l]].all(): gone(copy_of(l))
    for u in range(4):
        if o[AT["v"][u]] or (form[AT["A"][:, u]] == OUT_).all(): gone(unit_of(u))
    for pull, rest in (("stay_pull", AT["stay_pace"]), ("gear_pull", AT["gear_move"])):
        if o[AT[pull]]: gone(rest)
    if o[AT["route"][0]]: gone(AT["route"][1:])
    return form
def steps_from(q, f):
    """Every single step that makes the law smaller: (name, numbers, form). Sharing is there twice, from two starts."""
    out = []; many = f["kinds"].sum() > 1; w = common(q["share"], f["kinds"]); form = f["form"]; starts = (("mean", w @ q["own"]), ("most common kind", q["own"][int(np.argmax(w))]))
    def add(name, form2, kinds2=None, common2=None):
        g = dict(form=tidy(form2), kinds=f["kinds"].copy() if kinds2 is None else kinds2); q2 = {**q, "common": q["common"] if common2 is None else common2}
        if g["kinds"].sum() == 1 and f["kinds"].sum() > 1: g["form"] = np.where(g["form"] == SHARED, OWN, g["form"]); q2["own"] = np.where(form == SHARED, q["common"], q["own"])
        if size(g) < size(f): out.append((name, q2, g))
    def less(name, i): x = form.copy(); x[i] = OUT_; add(name, x)
    if many:
        for name, i in {**GROUPS, **{f"copy {l + 1}": copy_of(l) for l in range(4)}}.items():
            i = i[form[i] == OWN]
            for _, c in starts if len(i) else (): x = form.copy(); x[i] = SHARED; y = q["common"].copy(); y[i] = c[i]; add(f"the same for all kinds: {name}", x, None, y)
        for k in np.flatnonzero(f["kinds"]): z = f["kinds"].copy(); z[k] = False; add(f"one kind less ({w[k]:.0%} of the players)", form.copy(), z)
    for name, i in PARTS.items(): (form[i] != OUT_).any() and less(name, i)
    live = [l for l in range(4) if (form[copy_of(l)] != OUT_).any()]
    for l in live if len(live) > 1 else (): less(f"one copy less (copy {l + 1})", copy_of(l))
    for u in range(4): form[AT["v"][u]] != OUT_ and less(f"one unit of the bend less (unit {u + 1})", unit_of(u))
    old = [i for i in range(3) if (form[AT["back"][i]] != OUT_).any()]; len(old) > 1 and less(f"replaying one outcome less (only the last {len(old) - 1})", AT["back"][old[-1]])
    for t in INPUT:
        for c, word in enumerate(INPUT[t]): (form[AT[t][:, c]] != OUT_).any() and (form[AT[t]] != OUT_).any(0).sum() > 1 and less(f"{TABLE[t]}: without \"{word}\"", AT[t][:, c])
    return out

# ------------------------------------------------------------------ fitting
def ready(data, gap): F.update(data); GAP.update(gap); digits(True)
def lost(run, p, games): return {t: S9.mean_loss(run, p, F[t][1]) / GAP[t] for t in games}          # a loss of .01 is one point of the share
def refit(a):
    """Fits on. If that breaks down, or ends worse than it began, the numbers that it began with are kept."""
    i, q, f, games, steps, seed, lr = a; run = runner(); p0 = pack(q, f); l0 = lost(run, p0, games); mean = lambda l: float(np.mean(list(l.values()))); p = S9.together(run, p0, games, steps, seed, lr, every=max(20, min(200, steps // 2)))
    if p is not None: l = lost(run, p, games)
    return (i, host(p), l) if p is not None and np.isfinite(mean(l)) and not mean(l) > mean(l0) else (i, host(p0), l0)
def judged(a): q, f, games = a[:3]; g = a[3] if len(a) > 3 else 1; run = runner(); p = pack(q, f); return {t: S9.losses(run, p, F[t][g]) for t in games}
def away_job(a):
    which, f, game, s, games = a; file = os.path.join(OUT, "models", f"{which}_{game}_{s}.pkl")
    if not os.path.exists(file):
        q, _ = law(tree(np.asarray, S9.start("rule", S9.OLD, game, s // 2))); w = common(q["share"], np.ones(len(q["share"]), bool)); o = np.argsort(-w); keep = np.flatnonzero(f["kinds"]); full = q["own"].copy(); sh = np.array(q["share"]); q["share"] = sh.copy(); q["own"][keep], q["share"][keep] = full[o[:len(keep)]], sh[o[:len(keep)]]          # the most common kinds of the start
        if len(keep) == len(full): q["own"], q["share"] = full.copy(), sh.copy()          # nobody is left out: as they were
        q["common"] = mean_of(q["own"], q["share"], f["kinds"]) if s % 2 == 0 else full[o[0]].copy(); play = [t for t in games if t != game]; _, q, l = refit((0, q, f, play, st(4000), s, .02)); save(dict(q=q, fit=np.mean(list(l.values())), L=judged((q, f, [game]))[game]), file)
    return a
def same_scripts(folder):
    """Finished rounds and models are used again only if the scripts that made them are the same."""
    now = {x: hashlib.sha256(open(os.path.join(HERE, x), "rb").read()).hexdigest() for x in ("139_p4_small_law.py", "129_p4_first_looks.py", "124_p4_spread.py", "123_p4_one_nova.py", "121_p4_tracks.py")}; f = os.path.join(folder, "made_by.pkl"); os.makedirs(folder, exist_ok=True)
    if os.path.exists(f) and get(f) != now or not os.path.exists(f) and glob.glob(os.path.join(folder, "*.pkl")): sys.exit(f"{os.path.relpath(folder, ROOT)} was made by another version of the scripts. Move that folder away and start again.")
    save(now, f)
def save(x, file): pickle.dump(x, open(file + ".tmp", "wb")); os.replace(file + ".tmp", file)
def go_down(P, q, f, games, keep, share, down=.03, outside=4):
    """The full version, fitted longer, and the way down. share(l): the share of every game from its scaled loss. Every round is kept in the folder."""
    same_scripts(keep); file = lambda i: os.path.join(keep, f"way_{i:02d}.pkl"); path = []; t0 = time.time(); avg = lambda l: float(np.mean(list(l.values())))
    while os.path.exists(file(len(path))): path.append(get(file(len(path))))
    def add(v): save(v, file(len(path))); path.append(v)
    if not path: r = P.map(refit, [(s, q, f, games, st(8000), 50 + s, lr) for s, lr in enumerate((.005, .01, .02))], 1); _, q, l = min(r, key=lambda x: avg(x[2])); add(dict(step="the law, fitted longer", q=q, f=f, l=l)); print(f"The full version is fitted: {size(f)} numbers; {(time.time() - t0) / 60:.0f} minutes", flush=True)
    top = path[0]["l"]; fine = lambda l: avg(l) - avg(top) <= .01 and all(l[t] - top[t] <= .02 and share(t, l[t]) >= .9 for t in l)
    def cost(i, l, now, todo):
        """Smaller is better: first what loses nothing, the most numbers saved in front; then the loss for each number saved; last what broke down."""
        d, k = avg(l) - avg(now["l"]), size(now["f"]) - size(todo[i][2]); return (2, 0., 0.) if not np.isfinite(d) else (0, -k, d) if d <= 0 else (1, d / k, 0.)
    while avg(path[-1]["l"]) - avg(top) <= down and any(fine(v["l"]) for v in path[-outside:]):
        now = path[-1]; todo = steps_from(now["q"], now["f"])
        if not todo: break
        quick = {i: (q, l) for i, q, l in P.imap_unordered(refit, [(i, q, f, games, st(120), len(path), .01) for i, (_, q, f) in enumerate(todo)], 1)}; on = sorted(quick, key=lambda i: cost(i, quick[i][1], now, todo))[:GO_ON]
        got = {i: (q, l) if avg(l) < avg(quick[i][1]) else quick[i] for i, q, l in P.imap_unordered(refit, [(i, quick[i][0], todo[i][2], games, st(400), 50 + len(path), .01) for i in on], 1)}; good = [i for i in got if fine(got[i][1])] or list(got); best = min(good, key=lambda i: cost(i, got[i][1], now, todo)); step, _, f = todo[best]
        r = P.map(refit, [(0, got[best][0], f, games, st(1200), 100 + 10 * len(path) + s, lr) for s, lr in enumerate((.01, .003))], 1); _, q, l = min(r, key=lambda x: avg(x[2])); q, l = (q, l) if avg(l) < avg(got[best][1]) else got[best]
        add(dict(step=step, q=q, f=f, l=l, tried={f"{todo[i][0]} ({i})": quick[i][1] for i in quick})); print(f"  round {len(path) - 1}: {step}; {size(f)} numbers, lost {(avg(l) - avg(top)) * 100:+.2f} points{'' if fine(l) else ' (outside the rule)'}; {(time.time() - t0) / 60:.0f} minutes", flush=True)
    return path
def smallest(path, S):
    """Rule 1. S: the share of every game, for every version; the first one is the full version."""
    m = lambda s: np.mean(list(s.values())); ok = [m(S[0]) - m(s) <= .01 and all(S[0][t] - s[t] <= .02 and s[t] >= .9 for t in s) for s in S]; good = [i for i, o in enumerate(ok) if o and i]; return min(good, key=lambda i: (size(path[i]["f"]), -m(S[i]))) if good else 0
def describe(v, say):
    f, q = v["f"], v["q"]; w = common(q["share"], f["kinds"])[f["kinds"]]; o = np.argsort(-w); own, shared, out = ((f["form"] == s) for s in (OWN, SHARED, OUT_)); say(f"  kinds of player: {', '.join(f'{x:.0%}' for x in w[o])}; each has {own.sum()} numbers of its own; {shared.sum()} are the same for everybody; {out.sum()} of the 99 are gone")
    live = [l for l in range(4) if not out[copy_of(l)].all()]; units = [u for u in range(4) if not out[AT["v"][u]]]; say(f"  copies of the memory: {len(live)} of 4; units of the bend: {len(units)} of 4; outcomes replayed: {sum(not out[AT['back'][i]].all() for i in range(3))} of 3")
    for name, i in GROUPS.items(): say(f"  {name:46s}{'gone' if out[i].all() else f'{own[i].sum()} own, {shared[i].sum()} shared, {out[i].sum()} gone'}")
    e = q["eye"]; say(f"  the yardstick at the start: {np.exp(float(e['count'])):.1f} outcomes, level {float(e['level']):+.2f}, spread {np.exp(float(e['spread'])):.2f}")

# ------------------------------------------------------------------ the six games
def nothing_scored():
    seen = [f for d in ("exam", "score") for f in glob.glob(os.path.join(BASE, d, "*.txt")) if (lambda x: "the registered scoring, http" in x or "Registered: http" in x)(open(f).read())]
    if seen: sys.exit(f"Something is scored already ({os.path.relpath(seen[0], ROOT)}). The small law must be made before that.")
def games(say):
    nothing_scored(); frozen = get(os.path.join(BASE, "frozen_exam", "law.pkl")); (frozen["kind"], frozen["way"]) == ("rule", S9.OLD) or sys.exit("The frozen law is not the written rule."); q, f = law(tree(np.asarray, frozen["p"])); T = load("p4tasks", "93_p4_tasks.py"); data = {t: tuple(S9.by_person(t, T.load(t, g)) for g in ("train", "validation")) for t in TASKS}; D = {t: data[t][1] for t in TASKS}; n = {t: D[t]["score"].sum() for t in TASKS}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in TASKS}; same_scripts(os.path.join(OUT, "models")); digits(False); plain = lambda t: {k: v for k, v in D[t].items() if k not in ("base", "rounds_each")}; net = {}
    for t in TASKS: net[t] = float(np.mean([E.net_losses(get(x)["p"], plain(t))[0].sum() for x in sorted(glob.glob(os.path.join(S9.FROZEN, f"{t}_network_*.pkl")))])); jax.clear_caches()
    gap = {t: float((ch[t] - net[t]) / n[t]) for t in TASKS}; keeps = lambda t, l: float((ch[t] - l.sum()) / (ch[t] - net[t])); share = {t: float(np.log(D[t]["n_options"]) / gap[t]) for t in TASKS}; ready(data, gap); L0 = judged((q, f, TASKS)); print(f"The law: {size(f)} numbers. On {CORES} cores", flush=True)
    with mp.get_context("spawn").Pool(CORES, initializer=ready, initargs=(data, gap)) as P:
        path = go_down(P, q, f, list(TASKS), os.path.join(OUT, "way"), functools.partial(lambda s, t, l: s[t] - l, share)); L = P.map(judged, [(v["q"], v["f"], TASKS) for v in path], 1); S = [{t: keeps(t, l[t]) for t in TASKS} for l in L]; small = smallest(path, S); sizes = [size(v["f"]) for v in path]; mean = lambda s: np.mean(list(s.values())); jobs = [(w, x, t, s, list(TASKS)) for w, x in (("small", path[small]["f"]), ("full", f)) for t in TASKS for s in range(4)] if small else []; print(f"{len(jobs)} fits for games never met", flush=True)
        for i, _ in enumerate(P.imap_unordered(away_job, jobs, 1), 1): print(f"  {i}/{len(jobs)}", flush=True)
    row = lambda name, g: say(f"  {name:68s}" + "".join(f"{g(t):>13s}" for t in TASKS)); say(f"Paper 4, exploratory: how small can the law get? {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read, and nothing was scored before.\n{sum(len(v.get('tried', {})) for v in path)} smaller forms were tried.\n\nOne set of numbers for all six games: share of what our network predicts above chance")
    say(f"  {'numbers':>7s}  {'step':66s}" + "".join(f"{t:>13s}" for t in TASKS) + f"{'mean':>9s}"); s0 = {t: keeps(t, L0[t]) for t in TASKS}; line = lambda a, b, s, more="": say(f"  {a:>7d}  {b:66s}" + "".join(f"{s[t]:>13.1%}" for t in TASKS) + f"{mean(s):>9.1%}" + more); line(size(f), "the law, as it is registered", s0); [line(sizes[i], v["step"], S[i], "   <- THE SMALL LAW" if i == small and small else "") for i, v in enumerate(path)]
    if not small: say("\nTHE VERDICTS\n  1 NOTHING COULD BE TAKEN AWAY within the rule. The law keeps its 303 numbers"); return True
    v = path[small]; best = lambda w, t: min((r for r in (get(os.path.join(OUT, "models", f"{w}_{t}_{s}.pkl")) for s in range(4)) if np.isfinite(r["fit"])), key=lambda r: r["fit"])["L"]; low, new = ({t: best(w, t) for t in TASKS} for w in ("full", "small")); was = {t: S9.best_of("rule", S9.OLD, t)["L"][t] for t in TASKS}; A, A0, A1 = ({t: max(0., keeps(t, l[t])) for t in TASKS} for l in (was, low, new)); say("\nA GAME THAT IT HAS NEVER MET (fitted to the other five)"); row("", str); row("the law, 303 numbers, as script 129 had it (two fits)", lambda t: f"{A[t]:.1%}"); row("the law, 303 numbers, with the same four fits as the small law", lambda t: f"{A0[t]:.1%}"); row(f"the small law, {sizes[small]} numbers", lambda t: f"{A1[t]:.1%}"); say(f"  means: the law {mean(A0):.1%}, the small law {mean(A1):.1%}")
    row("the small law against the law, never met: z (above 0: better)", lambda t: f"{M.zscore(low[t], new[t], D[t]):+.1f}"); row("the same, one set for all six games, against the registered law: z", lambda t: f"{M.zscore(L0[t], L[small][t], D[t]):+.1f}"); travels = mean(A1) >= mean(A0) - .02
    say(f"\nTHE VERDICTS\n  1 THE SMALL LAW HAS {sizes[small]} NUMBERS, from {size(f)}: mean {mean(S[small]):.1%}; the full version, fitted longer, {mean(S[0]):.1%}; the registered law {mean(s0):.1%}. Largest loss in a game {max(S[0][t] - S[small][t] for t in TASKS) * 100:.1f} points\n  2 {'IT TRAVELS AS WELL' if travels else 'IT DOES NOT TRAVEL AS WELL'}: never met {mean(A1):.1%} against {mean(A0):.1%}\n  3 It is frozen and goes along in Tests 1 to 4, described. The law of the registration stays the law"); say("\nThe small law"); describe(v, say)
    p = as_rule(v["q"], v["f"]); digits(True); l = {t: S9.losses(S9.runner("rule", S9.OLD), tree(jnp.asarray, p), F[t][1]) for t in TASKS}; w = max(np.abs(l[t] - L[small][t]).max() for t in TASKS); w < 1e-6 or sys.exit(f"The frozen small law does not predict what the fitted one predicts ({w}). Nothing is frozen.")
    out = os.path.join(OUT, "small_law.pkl"); save(dict(kind="rule", way=S9.OLD, p=p, numbers=sizes[small], name=f"the small law, {sizes[small]} numbers", form=v["f"]), out); say(f"\nFrozen: {os.path.relpath(out, ROOT)}, SHA-256 {hashlib.sha256(open(out, 'rb').read()).hexdigest()}"); return True

# ------------------------------------------------------------------ made-up players of a small rule
def truth():
    """Two kinds, one copy with a gain, a loss and an always, two speeds, momentum. The kinds differ in the pull of momentum and in the speed. 7 numbers, 2 of them own: 5 + 2 x 2 + 2 + 3 = 14."""
    own = np.zeros((2, N)); own[:, AT["w"][0]] = [-.2, 2.6, -2.2, 0]; own[:, AT["chosen"][0]] = [1.5, -1.]; own[:, AT["other"][0]] = -2.5; own[:, AT["stay_pull"]] = [3., .3]; own[:, AT["stay_pace"]] = -.8; form = np.full(N, OUT_); form[np.r_[AT["w"][0][:3], AT["other"][0], AT["stay_pace"].ravel()]] = SHARED; form[np.r_[AT["chosen"][0], AT["stay_pull"].ravel()]] = OWN
    return dict(own=own, common=own[0].copy(), share=np.array([.3, 0.]), eye=dict(count=np.array(1.), level=np.array(.6), spread=np.array(-.6))), dict(form=form, kinds=np.ones(2, bool))
def made(kind, n, seed, run, p):
    rng = np.random.default_rng([139, seed])
    if kind == "restless": pay = V.drift(n, rng, 100); d = V.pack(W.play(run, p, pay, seed), pay)
    else: mu = rng.normal(.4, .3, (n * 6, 1, 2)); pay = (mu + rng.normal(0, .1, (n * 6, 10, 2))).astype(np.float32); d = {**V.pack(W.play(run, p, pay, seed), pay), "person": np.repeat(np.arange(n), 6), "batch": 240}
    return S9.by_person("fan" if kind == "fan" else "restless", d)
def check(say):
    good = True; digits(True)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    p0 = tree(np.asarray, S9.start("rule", S9.OLD, None, 0)); q, f = law(p0); t, h = truth(); d = made("restless", 6, 1, runner(), pack(t, h)); b = S9.batch(d, np.arange(6)); see = lambda q, f: np.asarray(runner()(pack(q, f), b, 4)); a = np.asarray(S9.runner("rule", S9.OLD)(tree(jnp.asarray, p0), b, 4)); w = np.abs(a - see(q, f)).max(); line(w < 1e-9 and size(f) == 303 == E.nums(p0), f"as a table, with its copies in a new order, it is still the law: {size(f)} numbers, largest difference {w:.0e}")
    todo = steps_from(q, f); worst = 0.; rng = np.random.default_rng(3)
    for i in rng.permutation(len(todo))[:16]:
        name, x, y = todo[i]; more = steps_from(x, y); _, x, y = more[rng.integers(len(more))]; z = {**x, "own": np.where(y["form"] == OWN, x["own"], 9.), "common": np.where(y["form"] == SHARED, x["common"], -7.)}; z["own"][~y["kinds"]] = 5.; r = as_rule(x, y); e = np.asarray(S9.runner("rule", S9.OLD)(tree(jnp.asarray, r), b, 4)); worst = max(worst, np.abs(see(x, y) - see(z, y)).max(), np.abs(see(x, y) - e).max())
    line(worst < 1e-9, f"numbers that are shared or gone are really not used, and script 129's code plays the small forms the same ({len(todo)} first steps; largest difference {worst:.0e})"); x = f["form"].copy(); x[AT["w"][1]] = x[AT["fed_other"][1]] = OUT_; x[AT["v"][2]] = x[AT["stay_pull"]] = x[AT["gear_pull"]] = OUT_; y = tidy(x.copy()); w = np.abs(see(q, dict(f, form=x)) - see(q, dict(f, form=y))).max(); line(w < 1e-9 and (y == OUT_).sum() > (x == OUT_).sum(), f"what is no longer counted did nothing (largest difference {w:.0e})")
    TG = ("restless", "fan"); run = runner(); p = pack(t, h); data = {g: tuple(made(g, m, 10 * i + j, run, p) for j, m in enumerate((st(400) if g == "restless" else st(200), 100, 100))) for i, g in enumerate(TG)}; F.update(data); of = lambda k: ({g: S9.losses(run, p, F[g][k]) for g in TG}, {g: F[g][k]["score"].sum() for g in TG}, {g: np.log(F[g][k]["n_options"]) * F[g][k]["score"].sum() for g in TG}); tru, m, ch = of(1); tru2, _, ch2 = of(2); gap = {g: float((ch[g] - tru[g].sum()) / m[g]) for g in TG}; keep = os.path.join(OUT, "check_way"); shutil.rmtree(keep, ignore_errors=True); share = {g: float(np.log(F[g][1]["n_options"]) / gap[g]) for g in TG}
    with mp.get_context("spawn").Pool(CORES, initializer=ready, initargs=(data, gap)) as P: ready(data, gap); path = go_down(P, q, f, list(TG), keep, functools.partial(lambda s, g, l: s[g] - l, share))
    S = [{g: float((ch[g] - l.sum()) / (ch[g] - tru[g].sum())) for g, l in judged((v["q"], v["f"], TG)).items()} for v in path]; i = smallest(path, S); v = path[i]; fresh = {g: float((ch2[g] - l.sum()) / (ch2[g] - tru2[g].sum())) for g, l in judged((v["q"], v["f"], TG, 2)).items()}; av = lambda s: np.mean(list(s.values())); say("  the way: " + ", ".join(f"{size(x['f'])} ({av(y):.1%})" for x, y in zip(path, S))); g = v["f"]["form"]
    line(i and av(fresh) >= .97, f"the small law has {size(v['f'])} numbers (the players' own rule {size(h)}, the start 303) and keeps {av(fresh):.1%} of what that rule predicts, on 200 players who chose nothing here ({av(S[i]):.1%} on those who chose the steps)"); line(size(v["f"]) <= 60, "most of what the players do not use is gone"); line(g[AT["stay_pull"]] != OUT_, "momentum, which the players use, is still there"); say("\nThe law that was found"); describe(v, say); say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
