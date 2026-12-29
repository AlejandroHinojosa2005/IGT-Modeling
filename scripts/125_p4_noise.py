#!/usr/bin/env python3
"""Paper 4, exploration, THE LAST ROUND: does learning follow how noisy a game is? Written December 29, 2026, before the registration. After this run the parts are closed, whatever comes out (Alejandro, December 29).

Script 124: when outcomes are judged by the level and the spread of what a person has seen so far, one set of numbers keeps 84% on average in games that it has never met. Two games stay behind: two-armed (74%)
and four losses (62%). A guess at the reason: one outcome does not say equally much everywhere. In the game with four losses an option pays a win or nothing, so one outcome says little and learning should be
slow; in two-armed an option pays almost the same again, so one look is enough. A person can notice this without being told: when the same option is chosen again, how different is its outcome from the last one?
  noise   half the squared difference between two outcomes of the same option in a row (within a round), averaged over the session until now, as a share of the squared spread. 0: an option always pays the same;
          1: its last outcome says nothing about the next. It starts at a value that counts as some repeats (two numbers for everyone)
Versions, on top of level and spread (script 124's "both", whose fitted models are used here as they are)
  level and spread       nothing new
  + speed                the speed of learning about the chosen option is faster or slower by one number times the noise (its square root, minus .4), the same number for everyone
  + speed, clearness     and choices are clearer or less clear by a second number times the noise
Our written rule (three kinds of player) and NOVA with momentum and routes (six kinds). Fitted as in script 124: to six games (one set), and to five games, judged in the sixth (never met), 4,000 steps.
Fixed before the run (validation people; share = part of what our network predicts above chance)
  1  For each model the version is the one with the highest mean share over the six never-met games (a share below 0 counts as 0). The new part IS KEPT only if that mean is at least 5 points above level and
     spread, and the version beats it with z > 1.645 in at least four of the six. Otherwise the model stays with level and spread
  2  THE MODEL TRAVELS if it keeps at least 90% in all six never-met games
  3  THE LAW, which is frozen for the registration: NOVA, if one set of its numbers keeps at least 90% in all six games and its mean over the never-met games is at most 2 points below that of the written rule;
     otherwise the written rule, and NOVA goes along as the small version. Nothing is added after this
Training people to fit, validation people to judge. Test people, the IGT and the data of Eckstein et al. are not read. No frozen file and no earlier script is changed: two functions get one more input here.

  ~/.venvs/p4/bin/python scripts/125_p4_noise.py check      # made-up players: is the noise right, is nothing changed when it is off, and is it found when it is there?
  ~/.venvs/p4/bin/python scripts/125_p4_noise.py games      # the six games. If it stops, run it again: finished models are kept
Writes output/p4/noise/. Needs scripts 86, 93, 94, 95, 104, 109, 113 and 121 to 124, the frozen files of job 23 and the models of job 30.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, glob, importlib.util, inspect, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "noise" if QUICK == 1 else "noise_quick"); FROZEN = os.path.join(ROOT, "output", "p4", "frozen", "weights")
CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); st = lambda n: max(20, int(n * QUICK)); Z95 = 1.645; get = lambda f: pickle.load(open(f, "rb"))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
S4 = load("p4spread", "124_p4_spread.py"); U, V, W, E, H, M = S4.U, S4.V, S4.W, S4.E, S4.H, S4.M; R = V.R; jax, jnp, digits, J, tree = S4.jax, S4.jnp, S4.digits, S4.J, S4.tree; TASKS, LONG, F, GAP, ROUNDS = S4.TASKS, S4.LONG, S4.F, S4.GAP, S4.ROUNDS; sg = jax.nn.sigmoid

# ------------------------------------------------------------------ the two models with one more input: d["calm"], added to the logit of the speed of learning about the chosen option
def patched(f, home, *changes):
    """The function's own source with a few exact changes, run in a copy of its module. Stops if a line is not found exactly once."""
    s = inspect.getsource(f)
    for a, b in changes:
        if s.count(a) != 1: sys.exit(f"{f.__name__} has changed: a line was not found once.")
        s = s.replace(a, b)
    space = dict(home.__dict__); exec(compile(s, f"{f.__name__} with calm", "exec"), space); return space[f.__name__]
rule_core = patched(E.run, E, ("ch, gain, loss, reset, seen, left, own = t", "ch, gain, loss, reset, seen, left, own, calm = t"), ('("choice", "gain", "loss", "reset", "seen", "left", "score")', '("choice", "gain", "loss", "reset", "seen", "left", "score", "calm")'), ('a, u = p["chosen"][None, None], p["other"][None, None]', 'a, u = p["chosen"][None, None] + calm[:, None, None], p["other"][None, None]'))
nova_core = patched(V.nova_run, V, ("ch, gain, loss, reset, seen = t", "ch, gain, loss, reset, seen, calm = t"), ('("choice", "gain", "loss", "reset", "seen")', '("choice", "gain", "loss", "reset", "seen", "calm")'), ("a = good * win + (1 - good) * lose;", "a = good * win + (1 - good) * lose; a = sg(jnp.log(a / (1 - a)) + calm);"))
def rule_one(p, d, K):
    if "route" not in p or K == 2: return jax.nn.log_softmax(rule_core({k: v for k, v in p.items() if k != "route"}, d, K))
    return jax.nn.log_softmax(rule_core({k: v for k, v in p.items() if k != "route"}, d, K) + p["route"][0] * R.feats(d, K, sg(p["route"][1]), .3)[0])          # as script 104 adds routes
def nova_one(p, d, K): return nova_core(U.two(p, K), d, K)
BASE = {"rule": H.kinds(rule_one, None, n=3)[0], "nova": H.kinds(nova_one, S4.PLAIN)[0], "one": nova_one}; NAME = S4.NAME; WAYS = ("level and spread", "+ speed", "+ speed, clearness"); SHORT = dict(zip(WAYS, ("both", "speed", "speed-clear"))); OFF = dict(repeats=J(1.), noise=J(-1.), speed=J(0.), clear=J(0.))

# ------------------------------------------------------------------ how noisy is this game?
def repeats(d):
    """For every trial: is it a repeat of an option of this round, and half the squared difference from that option's last outcome."""
    y = (d["gain"] - d["loss"]) * d["seen"]; K = 4; one = jax.nn.one_hot(d["choice"], K, dtype=y.dtype) * d["seen"][..., None]; f = lambda x: jnp.moveaxis(x, 0, 1)
    def go(s, t): last, have = s; o, v, r = t; last, have = (jnp.where(r[:, None] > 0, 0., x) for x in (last, have)); again = (have * o).sum(-1); return (jnp.where(o > 0, v[:, None], last), jnp.maximum(have, o)), (again, again * (v - (last * o).sum(-1)) ** 2 / 2)
    z = jnp.zeros((len(y), K), y.dtype); _, (n, e) = jax.lax.scan(go, (z, z), (f(one), f(y), f(d["reset"]))); return f(n), f(e)
def noise(eye, d):
    """The square root of the noise share before every trial, at most 1.5."""
    n, e = repeats(d); b = d["base2"] if "base2" in d else jnp.zeros((len(n), 2), n.dtype); so_far = lambda x, i: b[:, i:i + 1] + jnp.cumsum(x, 1) - x; s = S4.known(eye, d)[1]; k = jnp.exp(eye["repeats"]); return jnp.minimum(jnp.sqrt((k * jnp.exp(eye["noise"]) + so_far(e, 1) / s ** 2) / (k + so_far(n, 0)) + 1e-9), 1.5)
@functools.lru_cache(None)
def runner(model, way):
    if way == WAYS[0]: return S4.runner(model, "both")
    def run(p, d, K):
        w = noise(p["eye"], d) - .4; lp = BASE[model](p["rest"], {**S4.felt(p["eye"], "both", d), "calm": p["eye"]["speed"] * w}, K); return jax.nn.log_softmax(jnp.exp(p["eye"]["clear"] * w)[..., None] * lp) if way == WAYS[2] else lp
    return run
def start(model, way, game, s): p = S4.start(model, "both", game, s); return p if way == WAYS[0] else {**p, "eye": {**p["eye"], **H.shaken(OFF, jax.random.PRNGKey(100 + s))}}
def with_base(t, d):
    d = S4.with_base(t, d); n, e = (np.asarray(x, float) for x in repeats({k: jnp.asarray(d[k]) for k in ("choice", "gain", "loss", "seen", "reset")})); b = np.zeros((len(n), 2))
    if t in ROUNDS: x = np.stack([n.sum(1), e.sum(1)], -1); c = np.cumsum(x, 0) - x; first = np.r_[True, np.diff(d["person"]) > 0]; b = c - c[np.maximum.accumulate(np.where(first, np.arange(len(c)), 0))]
    return {**d, "base2": b.astype(np.float32)}

# ------------------------------------------------------------------ the jobs: (model, way, game that is left out or None, start)
def ready(data, gap): F.update(data); GAP.update(gap)
def path(j):
    model, way, game, s = j; name = f"{model}_{SHORT[way]}_{game}_{s}.pkl"; old = os.path.join(ROOT, "output", "p4", "spread" if QUICK == 1 else "spread_quick", "models", name); return old if way == WAYS[0] and os.path.exists(old) else os.path.join(OUT, "models", name)
def job(j):
    if os.path.exists(path(j)): return j, 0.
    t0 = time.time(); model, way, game, s = j; digits(model == "rule"); run = runner(model, way); play = [t for t in TASKS if t != game]; p = U.together(run, start(model, way, game, s), play, st(4000), s); out = dict(p=E.host(p), L={t: np.asarray(M.losses(run, p, F[t][1]), float) for t in ([game] if game else TASKS)}, fit=U.score(run, p, play), minutes=(time.time() - t0) / 60)
    jax.clear_caches(); pickle.dump(out, open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j)); return j, out["minutes"]
def best_of(model, way, game): return min((get(path((model, way, game, s))) for s in range(3) if os.path.exists(path((model, way, game, s)))), key=lambda r: r["fit"])
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: tuple(with_base(t, T.load(t, g)) for g in ("train", "validation")) for t in TASKS}; D = {t: data[t][1] for t in TASKS}; n = {t: D[t]["score"].sum() for t in TASKS}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in TASKS}; os.makedirs(os.path.join(OUT, "models"), exist_ok=True); t0 = time.time(); std, net = {}, {}; digits(False)
    for t in TASKS: s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); std[t] = M.losses(H.MODELS[s["name"]][0], s["p"], D[t]).astype(float); net[t] = np.mean([E.net_losses(get(f)["p"], {k: v for k, v in D[t].items() if k not in ("base", "base2")})[0] for f in sorted(glob.glob(os.path.join(FROZEN, f"{t}_network_*.pkl")))], 0).astype(float); jax.clear_caches()
    gap = {t: float((ch[t] - net[t].sum()) / n[t]) for t in TASKS}; jobs = [(k, w, t, s) for k in ("rule", "nova") for t, S in [(None, 3)] + [(t, 2) for t in TASKS] for w in WAYS[::-1] for s in range(S)]; todo = [j for j in jobs if not os.path.exists(path(j))]; print(f"{len(todo)} models to fit on {min(CORES, max(1, len(todo)))} cores; {len(jobs) - len(todo)} are there already", flush=True)
    if todo:
        with mp.get_context("spawn").Pool(min(CORES, len(todo)), initializer=ready, initargs=(data, gap)) as P:
            for i, (j, m) in enumerate(P.imap_unordered(job, todo, 1), 1): print(f"  {i}/{len(todo)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    keeps = lambda t, l: float((ch[t] - l.sum()) / (ch[t] - net[t].sum())); row = lambda name, f: say(f"  {name:46s}" + "".join(f"{f(t):>14s}" for t in TASKS)); KIND = ("rule", "nova"); one = {(k, w): best_of(k, w, None) for k in KIND for w in WAYS}; away = {(k, w, t): best_of(k, w, t)["L"][t] for k in KIND for w in WAYS for t in TASKS}; z = lambda a, b, t: f"{M.zscore(a, b, D[t]):+.1f}"
    say(f"Paper 4, the last round: does learning follow the noise of the game? {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read.")
    say("\nHow noisy is each game? Training people, all repeats: half the squared difference between two outcomes in a row of the same option, as a share of the squared spread; its square root"); row("", str); share = {}
    for t in TASKS: d = data[t][0]; a, e = (np.asarray(x, float) for x in repeats({k: jnp.asarray(d[k]) for k in ("choice", "gain", "loss", "seen", "reset")})); y = (d["gain"] - d["loss"])[d["seen"] > 0]; share[t] = e.sum() / a.sum() / y.var()
    row("noise share", lambda t: f"{share[t]:.2f}"); row("its square root", lambda t: f"{np.sqrt(share[t]):.2f}"); say("\nShare of what our network predicts above chance (the network has its own numbers in every game)"); row("", str); row("our standard models, own numbers", lambda t: f"{keeps(t, std[t]):.1%}"); floor = {}
    for k in KIND:
        for title, f in (("one set for all six games", lambda w, t: one[k, w]["L"][t]), ("A GAME THAT IT HAS NEVER MET", lambda w, t: away[k, w, t])):
            say(f"{NAME[k]}: {title}")
            for w in WAYS: floor[k, w] = np.mean([max(0., keeps(t, f(w, t))) for t in TASKS]); say(f"  {w:46s}" + "".join(f"{keeps(t, f(w, t)):>14.1%}" for t in TASKS) + f"    mean {floor[k, w]:.1%}")
    say("\nNever met: z against level and spread (above 0: better)"); row("", str); [row(f"{NAME[k]}: {w}", lambda t: z(away[k, WAYS[0], t], away[k, w, t], t)) for k in KIND for w in WAYS[1:]]; say("Never met, against the standard model that was fitted to that very game: z"); [row(f"{NAME[k]}: {w}", lambda t: z(std[t], away[k, w, t], t)) for k in KIND for w in WAYS]; say("\nTHE VERDICTS"); final = {}
    for k in KIND:
        w = max(WAYS, key=lambda w: floor[k, w]); wins = [t for t in TASKS if M.zscore(away[k, WAYS[0], t], away[k, w, t], D[t]) > Z95] if w != WAYS[0] else []; kept = w != WAYS[0] and floor[k, w] - floor[k, WAYS[0]] >= .05 and len(wins) >= 4; f = final[k] = w if kept else WAYS[0]; far = [t for t in TASKS if keeps(t, away[k, f, t]) >= .9]; low = [t for t in TASKS if keeps(t, one[k, f]["L"][t]) < .9]
        say(f"  {NAME[k]}: best mean in never-met games with '{w}', {floor[k, w]:.1%} against {floor[k, WAYS[0]]:.1%}; better in {len(wins)} of 6 -> 1 THE NEW PART IS {'KEPT' if kept else 'NOT KEPT'}. Final version: {f}\n    2 {'THE MODEL TRAVELS' if len(far) == 6 else f'DOES NOT TRAVEL TO ALL: {len(far)} of 6'} ({', '.join(far) or 'none'}); one set for all six games: {'at least 90% in every game' if not low else 'below 90% in ' + ', '.join(low)}")
    size = lambda k: E.nums(one[k, final[k]]["p"]) - (final[k] == WAYS[1])          # with '+ speed' the number for clearness stays 0 and is not used
    good = all(keeps(t, one["nova", final["nova"]]["L"][t]) >= .9 for t in TASKS); near = floor["nova", final["nova"]] >= floor["rule", final["rule"]] - .02; law = "nova" if good and near else "rule"; say(f"\n3 THE LAW: {NAME[law].upper()}, {final[law]}, {size(law)} numbers. (NOVA: one set at least 90% everywhere: {'yes' if good else 'no'}; at most 2 points behind in never-met games: {'yes' if near else 'no'}; {size('nova')} numbers.) The parts are closed.")
    say("\nWhat everyone brings along (one set for all games)"); [say(f"  {NAME[k]}, {w}: noise at the start {np.exp(float(e['noise']) / 2):.2f} (square root), counts as {np.exp(float(e['repeats'])):.1f} repeats; speed changes by {float(e['speed']):+.2f} for noise from 0 to 1" + (f", clearness by {float(e['clear']):+.2f}" if w == WAYS[2] else "")) for k in KIND for w in WAYS[1:] for e in [one[k, w]["p"]["eye"]]]

# ------------------------------------------------------------------ made-up players: four games that differ in their noise
def world(name, n, rng):
    x = V.drift(n, rng, 100)
    if name == "exact": return x
    if name == "win or nothing": p = np.clip((x - x.min()) / (x.max() - x.min()), .05, .95); return (rng.random(p.shape) < p).astype(np.float32)
    if name == "blurred": return x + rng.normal(0, .3, x.shape).astype(np.float32)
    mu = rng.normal(.9, .3, (n * 5, 1, 2)); return (mu + rng.normal(0, .12, (n * 5, 10, 2))).astype(np.float32)
WORLDS = ("exact", "blurred", "win or nothing", "short")
def check_job(a):
    who, steps = a; digits(False); true = dict(rest={**S4.PLAIN(None), **{k: J(v) for k, v in S4.TRUE.items() if v is not None}, "win": J(.6), "lose": J(.4), "stay_pull": J(1.), "worth": J(1.)}, eye={**dict(count=J(.7), level=J(.8), spread=J(-.5)), **OFF, "speed": J(-5. if who == "follow" else 0.)}); g = runner("one", WAYS[1]); data = {}
    for t in WORLDS: data[t] = tuple(V.pack(W.play(g, true, x, 7 + i), x) for i, x in enumerate(world(t, n, np.random.default_rng([125, i, WORLDS.index(t)])).astype(np.float32) for i, n in enumerate((250, 80, 300))))
    F.update(data); GAP.update({t: 1. for t in WORLDS}); L = lambda run, p, t: np.asarray(M.losses(run, p, F[t][2]), float); out = {}
    for w in WAYS[:2]:
        run = runner("one", w)
        for t in WORLDS: play = [u for u in WORLDS if u != t]; begin = lambda s: dict(rest=H.shaken(S4.PLAIN(None), jax.random.PRNGKey(s)), eye={**S4.EYE, **(OFF if w != WAYS[0] else {})}); p = min((U.together(run, begin(s), play, steps, s) for s in (0, 1)), key=lambda p: U.score(run, p, play)); c = np.log(F[t][2]["n_options"]) * F[t][2]["choice"].size; l = L(run, p, t); out[w, t] = (c - l.sum()) / (c - L(g, true, t).sum()), l
    return who, {k: v[0] for k, v in out.items()}, {t: M.zscore(out[WAYS[0], t][1], out[WAYS[1], t][1], F[t][2]) for t in WORLDS}
def check(say):
    good = True; rng = np.random.default_rng(125); digits(True)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    n, T = 6, 12; y = rng.normal(.3, 1., (n, T)); on = (rng.random((n, T)) > .15) * 1.; y = y * on; ch = rng.integers(0, 2, (n, T)); who = np.array([0, 0, 0, 1, 1, 2]); reset = np.zeros((n, T)); reset[:, 0] = 1; d = with_base("fan", dict(choice=ch.astype(np.int32), gain=np.maximum(y, 0), loss=np.maximum(-y, 0), seen=on, reset=reset, person=who)); eye = {**S4.EYE, **OFF}; q = {k: jnp.asarray(d[k], jnp.float64 if k != "choice" else jnp.int32) for k in ("choice", "gain", "loss", "seen", "reset", "base", "base2")}; a = np.asarray(noise(eye, q)); s = np.asarray(S4.known(eye, q)[1]); worst = 0.
    def seen_repeats(i, upto): last, e = {}, []; [(e.append((y[i, t] - last[ch[i, t]]) ** 2 / 2) if ch[i, t] in last else None, last.__setitem__(ch[i, t], y[i, t])) for t in range(upto) if on[i, t] > 0]; return e
    for i in range(n):
        for t in range(T): e = sum((seen_repeats(j, T) for j in range(i) if who[j] == who[i]), []) + seen_repeats(i, t); k = np.exp(1.); worst = max(worst, abs(min(np.sqrt((k * np.exp(-1.) + sum(e) / s[i, t] ** 2) / (k + len(e))), 1.5) - a[i, t]))
    line(worst < 1e-5, f"the noise is that of a plain count over all earlier repeats, rounds before included (largest difference {worst:.0e})")
    f = dict(W.empty(5, 40), choice=jnp.asarray(rng.integers(0, 4, (5, 40)), jnp.int32), gain=jnp.asarray(rng.uniform(.2, 1.7, (5, 40)))); r = tree(jnp.asarray, get(os.path.join(FROZEN, "bahrami_rules.pkl"))["p"]["three"]); zero = {**f, "calm": jnp.zeros((5, 40))}; b = [float(np.abs(np.asarray(BASE["rule"](r, zero, 4)) - np.asarray(U.rule_any(r, f, 4))).max()), float(np.abs(np.asarray(nova_one(S4.PLAIN(None), zero, 4)) - np.asarray(U.nova_any(S4.PLAIN(None), f, 4))).max())]; g = {**f, "choice": f["choice"] % 2}; b.append(float(np.abs(np.asarray(BASE["rule"](r, {**g, "calm": jnp.zeros((5, 40))}, 2)) - np.asarray(U.rule_any(r, g, 2))).max())); line(max(b) < 1e-9, f"with the new part off, the written rule and NOVA are what they were (differences {b[0]:.0e}, {b[1]:.0e}, with two options {b[2]:.0e})")
    c = [float(np.abs(np.asarray(m(p, {**f, "calm": jnp.full((5, 40), 1.)}, 4)) - np.asarray(m(p, zero, 4))).max()) for m, p in ((BASE["rule"], r), (nova_one, S4.PLAIN(None)))]; line(min(c) > .01, f"with it on, both change ({c[0]:.2f}, {c[1]:.2f})")
    with mp.get_context("spawn").Pool(min(CORES, 2)) as P: res = {w: (o, z) for w, o, z in P.imap_unordered(check_job, [(w, st(3000)) for w in ("follow", "do not")], 1)}
    show = lambda who, w: ", ".join(f"{t} {res[who][0][w, t]:.0%}" for t in WORLDS); mean = lambda who, w: np.mean([max(0., res[who][0][w, t]) for t in WORLDS]); line(mean("follow", WAYS[1]) - mean("follow", WAYS[0]) >= .05 and mean("follow", WAYS[1]) >= .9, f"players whose learning follows the noise, in a game never met: without the part {show('follow', WAYS[0])}; with it {show('follow', WAYS[1])}")
    line(mean("do not", WAYS[1]) - mean("do not", WAYS[0]) < .05, f"players whose learning does not: without {show('do not', WAYS[0])}; with it {show('do not', WAYS[1])}: rule 1 would not keep a part that is not there")
    say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
