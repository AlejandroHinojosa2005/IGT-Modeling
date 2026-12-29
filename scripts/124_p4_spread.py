#!/usr/bin/env python3
"""Paper 4, exploration: does a moving spread let one set of numbers travel to a game that it has never met? Written December 29, 2026, before the registration.

Script 123: our written rule serves all six games with one set of numbers (at least 92% of what our network predicts in each), but numbers fitted to five games fail in a sixth game with losses (-6% and 27%).
A guess at the reason: a point does not mean the same everywhere. In Bahrami's game every outcome is a gain close to one level; in the games with losses outcomes lie around zero. People may judge an outcome by
what they have seen in this game so far: by the usual level (above it is good) and by the usual spread (how many usual steps above it). Then the same numbers could work in every game.
What a person has seen: all outcomes of the session until now, earlier rounds of the same game included, each with the same say, on top of a start that counts as some outcomes (three numbers for everyone: how many,
their level, their spread). m: the level; s: the spread around m; r: the size around zero. Four ways to feed an outcome y (gain and loss) to a model:
  units    as until now: y in units of the game's usual outcome over the training people. The game tells the model its scale
  spread   y / r            the size that the person has seen takes over from the game's unit
  level    y - m            above the level is a gain, below it a loss
  both     (y - m) / s      level and spread
The rest of the model is not changed: our written rule (three kinds of player), and NOVA with momentum and routes (six kinds). NOVA has its own moving reference with units and spread; with both, m takes its place.
The unit of the game is still used for one thing, the start; it fades as outcomes come in. Rounds are taken in the order in which they were played. In the game with four losses each run of 200 choices stands alone.
Fitted as in script 123, 4,000 steps for every version: to all six games (one set), and to five games, judged in the sixth (never met). The start of a fit is chosen on the games that it was fitted to.
Fixed before the run (validation people; share = part of what our network predicts above chance)
  the version  is the one with the highest mean share over the six never-met games; a share below 0 counts as 0
  1  IT HELPS if that mean is at least 5 points higher than with units, and the version beats units with z > 1.645 in at least four of the six never-met games
  2  THE MODEL TRAVELS if that version keeps at least 90% in all six never-met games
  3  IT COSTS NOTHING if one set for all six games still keeps at least 90% in every game
Training people to fit, validation people to judge. Test people, the IGT and the data of Eckstein et al. are not read. No frozen file is changed.

  ~/.venvs/p4/bin/python scripts/124_p4_spread.py check      # made-up players: is the level and the spread right, does nobody see the future, and does the right version travel?
  ~/.venvs/p4/bin/python scripts/124_p4_spread.py games      # the six games. If it stops, run it again: finished models are kept
Writes output/p4/spread/. Needs scripts 86, 93, 94, 95, 104, 109, 113, 121, 122 and 123 and the frozen files of job 23.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, glob, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "spread" if QUICK == 1 else "spread_quick"); FROZEN = os.path.join(ROOT, "output", "p4", "frozen", "weights")
CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); st = lambda n: max(20, int(n * QUICK)); Z95 = 1.645; get = lambda f: pickle.load(open(f, "rb"))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
U = load("p4onenova", "123_p4_one_nova.py"); V, W, E, H, M = U.V, U.W, U.E, U.H, U.M; jax, jnp, digits, J, tree = E.jax, E.jnp, V.digits, V.J, U.tree; TASKS, LONG, F, GAP = U.TASKS, U.LONG, U.F, U.GAP; ROUNDS = ("two-armed", "horizon", "fan")          # games of many short rounds

# ------------------------------------------------------------------ what a person has seen
def known(eye, d):
    """Level, spread and size before every outcome. d["base"]: how many outcomes earlier rounds had, their sum, their sum of squares."""
    on = d["seen"]; y = (d["gain"] - d["loss"]) * on; b = d["base"] if "base" in d else jnp.zeros((len(y), 3), y.dtype); so_far = lambda x, i: b[:, i:i + 1] + jnp.cumsum(x, 1) - x; n, a, q = so_far(on, 0), so_far(y, 1), so_far(y * y, 2)
    k, m0, s0 = jnp.exp(eye["count"]), eye["level"], jnp.exp(eye["spread"]); m = (k * m0 + a) / (k + n); var = (k * (s0 ** 2 + (m0 - m) ** 2) + q - 2 * m * a + n * m * m) / (k + n); size = (k * (s0 ** 2 + m0 ** 2) + q) / (k + n); return m, jnp.sqrt(jnp.maximum(var, 1e-6)), jnp.sqrt(jnp.maximum(size, 1e-6))
def felt(eye, way, d):
    if way == "units": return d
    m, s, r = known(eye, d)
    if way == "spread": return {**d, "gain": d["gain"] / r, "loss": d["loss"] / r}
    x = (d["gain"] - d["loss"] - m) * (1. if way == "level" else 1 / s) * d["seen"]; return {**d, "gain": jnp.maximum(x, 0.), "loss": jnp.maximum(-x, 0.)}
EYE = dict(count=J(1.), level=J(.5), spread=J(-.7)); PLAIN = V.nova_start("none", ["momentum", "routes"]); SIX0 = H.kinds(U.nova_any, PLAIN)
BASE = {"rule": lambda way: (U.rule_any, None), "nova": lambda way: SIX0 if way == "both" else U.SIX, "one": lambda way: (U.nova_any, PLAIN if way in ("both", "level") else U.START)}          # "one": NOVA with one kind of player, for the check
WAYS = {"rule": ("units", "spread", "level", "both"), "nova": ("units", "spread", "both")}; NAME = {"rule": "our written rule, three kinds", "nova": "NOVA, six kinds"}
@functools.lru_cache(None)
def runner(model, way): g = BASE[model](way)[0]; return lambda p, d, K: g(p["rest"], felt(p["eye"], way, d), K)
def start(model, way, game, s):
    key = jax.random.PRNGKey(s); a = BASE[model](way)[1]
    if a is None: src = [t for t in (LONG[::-1] if way in ("level", "both") else LONG) if t != game]; rest = H.shaken(tree(jnp.asarray, get(os.path.join(FROZEN, f"{src[s % len(src)]}_rules.pkl"))["p"]["three"]), key)          # from the frozen numbers of a game that it is fitted to; with a level, the game with losses comes first
    else: rest = H.shaken(a(jax.random.fold_in(key, 1)), jax.random.fold_in(key, 2))
    return dict(rest=rest, eye=H.shaken(EYE, jax.random.fold_in(key, 3)))
def with_base(t, d):
    """Adds what the same person saw in earlier rounds of the game. The rows of a person are in the order in which the rounds were played."""
    b = np.zeros((len(d["choice"]), 3)); y = (d["gain"] - d["loss"]).astype(float) * d["seen"]
    if t in ROUNDS:
        if (np.diff(d["person"]) < 0).any(): sys.exit(f"{t}: the rounds of a person are not together.")
        x = np.stack([d["seen"].sum(1), y.sum(1), (y * y).sum(1)], -1); c = np.cumsum(x, 0) - x; first = np.r_[True, np.diff(d["person"]) > 0]; b = c - c[np.maximum.accumulate(np.where(first, np.arange(len(c)), 0))]
    return {**d, "base": b.astype(np.float32)}

# ------------------------------------------------------------------ the jobs: (model, way, game that is left out or None, start)
def ready(data, gap): F.update(data); GAP.update(gap)
def path(j): return os.path.join(OUT, "models", "_".join(map(str, j)) + ".pkl")
def job(j):
    if os.path.exists(path(j)): return j, 0.
    t0 = time.time(); model, way, game, s = j; digits(model == "rule"); run = runner(model, way); play = [t for t in TASKS if t != game]; p = U.together(run, start(model, way, game, s), play, st(4000), s); out = dict(p=E.host(p), L={t: np.asarray(M.losses(run, p, F[t][1]), float) for t in ([game] if game else TASKS)}, fit=U.score(run, p, play), minutes=(time.time() - t0) / 60)
    jax.clear_caches(); pickle.dump(out, open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j)); return j, out["minutes"]
def best_of(model, way, game): return min((get(path((model, way, game, s))) for s in range(3) if os.path.exists(path((model, way, game, s)))), key=lambda r: r["fit"])
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: tuple(with_base(t, T.load(t, g)) for g in ("train", "validation")) for t in TASKS}; D = {t: data[t][1] for t in TASKS}; n = {t: D[t]["score"].sum() for t in TASKS}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in TASKS}; os.makedirs(os.path.join(OUT, "models"), exist_ok=True); t0 = time.time(); std, net = {}, {}; digits(False)
    for t in TASKS: s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); std[t] = M.losses(H.MODELS[s["name"]][0], s["p"], D[t]).astype(float); net[t] = np.mean([E.net_losses(get(f)["p"], {k: v for k, v in D[t].items() if k != "base"})[0] for f in sorted(glob.glob(os.path.join(FROZEN, f"{t}_network_*.pkl")))], 0).astype(float); jax.clear_caches()
    gap = {t: float((ch[t] - net[t].sum()) / n[t]) for t in TASKS}; jobs = [(k, w, t, s) for k in ("rule", "nova") for t, S in [(None, 3)] + [(t, 2) for t in TASKS] for w in WAYS[k][::-1] for s in range(S)]; print(f"{len(jobs)} models on {min(CORES, len(jobs))} cores", flush=True)
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(data, gap)) as P:
        for i, (j, m) in enumerate(P.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    keeps = lambda t, l: float((ch[t] - l.sum()) / (ch[t] - net[t].sum())); row = lambda name, f: say(f"  {name:46s}" + "".join(f"{f(t):>14s}" for t in TASKS)); one = {(k, w): best_of(k, w, None) for k in WAYS for w in WAYS[k]}; away = {(k, w, t): best_of(k, w, t)["L"][t] for k in WAYS for w in WAYS[k] for t in TASKS}; z = lambda a, b, t: f"{M.zscore(a, b, D[t]):+.1f}"
    say(f"Paper 4: does a moving spread let one set of numbers travel? {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read.")
    y = {t: (lambda d: (d["gain"] - d["loss"])[d["seen"] > 0])(data[t][0]) for t in TASKS}; say("\nThe outcomes of the games, in units of the usual outcome (training people)"); row("", str); row("level (mean)", lambda t: f"{y[t].mean():+.2f}"); row("spread (standard deviation)", lambda t: f"{y[t].std():.2f}")
    say("\nShare of what our network predicts above chance (the network has its own numbers in every game)"); row("", str); row("our standard models, own numbers", lambda t: f"{keeps(t, std[t]):.1%}"); floor = {}
    for k in WAYS:
        for title, f in (("one set for all six games", lambda w, t: one[k, w]["L"][t]), ("A GAME THAT IT HAS NEVER MET", lambda w, t: away[k, w, t])):
            say(f"{NAME[k]}: {title}")
            for w in WAYS[k]: floor[k, w] = np.mean([max(0., keeps(t, f(w, t))) for t in TASKS]); say(f"  {w:46s}" + "".join(f"{keeps(t, f(w, t)):>14.1%}" for t in TASKS) + f"    mean {floor[k, w]:.1%}")
    say("\nNever met: z against units (above 0: better)"); row("", str); [row(f"{NAME[k]}: {w}", lambda t: z(away[k, "units", t], away[k, w, t], t)) for k in WAYS for w in WAYS[k][1:]]; say("Never met, against the standard model that was fitted to that very game: z"); [row(f"{NAME[k]}: {w}", lambda t: z(std[t], away[k, w, t], t)) for k in WAYS for w in WAYS[k]]; say("\nTHE VERDICTS")
    for k in WAYS:
        w = max(WAYS[k], key=lambda w: floor[k, w]); a = {t: keeps(t, away[k, w, t]) for t in TASKS}; o = {t: keeps(t, one[k, w]["L"][t]) for t in TASKS}; wins = [t for t in TASKS if M.zscore(away[k, "units", t], away[k, w, t], D[t]) > Z95] if w != "units" else []; helps = w != "units" and floor[k, w] - floor[k, "units"] >= .05 and len(wins) >= 4; far = [t for t in TASKS if a[t] >= .9]; low = [t for t in TASKS if o[t] < .9]
        say(f"  {NAME[k]}: the version is '{w}', mean {floor[k, w]:.1%} in never-met games, against {floor[k, 'units']:.1%} with units; better in {len(wins)} of 6\n    1 {'IT HELPS' if helps else 'IT DOES NOT HELP ENOUGH'}   2 {'THE MODEL TRAVELS' if len(far) == 6 else f'THE MODEL DOES NOT TRAVEL TO ALL: {len(far)} of 6'} ({', '.join(far) or 'none'})   3 {'IT COSTS NOTHING' if not low else 'ONE SET FALLS BELOW 90% IN ' + ', '.join(low)}")
    say("\nWhat everyone brings along (one set for all games): the start counts as so many outcomes; its level and spread in usual outcomes"); [say(f"  {NAME[k]}, {w}: {np.exp(float(e['count'])):.1f} outcomes, level {float(e['level']):+.2f}, spread {np.exp(float(e['spread'])):.2f}") for k in WAYS for w in WAYS[k][1:] for e in [one[k, w]["p"]["eye"]]]

# ------------------------------------------------------------------ made-up players: three games whose points mean different things
def world(name, n, rng):
    if name == "high": return 1.5 + .25 * (V.drift(n, rng, 100) - .9)          # all gains, close together
    if name == "around zero": return 3 * (V.drift(n, rng, 100) - .9)          # gains and losses, far apart
    mu = rng.normal(.4, .1, (n * 5, 1, 2)); return (mu + rng.normal(0, .05, (n * 5, 10, 2))).astype(np.float32)          # short rounds, two options, tiny steps
WORLDS = ("high", "around zero", "short"); TRUE = dict(level=None, bf=.6, bp=-.6, stay_pull=2., route=[2., -1.], worth=.6, win=.3, lose=-.8, rho=2., q0=.2)
def check_job(a):
    who, steps = a; digits(False); way = who; true = dict(rest={**(PLAIN if way == "both" else V.nova_start("none", ["momentum", "routes"]))(None), **{k: J(v) for k, v in TRUE.items() if v is not None}}, eye=dict(count=J(.7), level=J(.8), spread=J(-.5))); g = lambda p, d, K: U.nova_any(p["rest"], felt(p["eye"], way, d), K); data = {}
    for t in WORLDS: data[t] = tuple(V.pack(W.play(g, true, x, 7 + i), x) for i, x in enumerate(world(t, n, np.random.default_rng([124, i, WORLDS.index(t)])).astype(np.float32) for i, n in enumerate((250, 80, 250))))
    F.update(data); GAP.update({t: 1. for t in WORLDS}); L = lambda run, p, t: np.asarray(M.losses(run, p, F[t][2]), float); out = {}
    for w in ("units", "both"):
        run = runner("one", w)
        for t in WORLDS: play = [u for u in WORLDS if u != t]; p = min((U.together(run, start("one", w, None, s), play, steps, s) for s in (0, 1)), key=lambda p: U.score(run, p, play)); c, l, b = np.log(F[t][2]["n_options"]) * F[t][2]["choice"].size, L(run, p, t).sum(), L(g, true, t).sum(); out[w, t] = (c - l) / (c - b)
    return who, out
def check(say):
    good = True; rng = np.random.default_rng(124); digits(True)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    y = rng.normal(.3, 1., (6, 12)); on = (rng.random((6, 12)) > .15) * 1.; y = y * on; who = np.array([0, 0, 0, 1, 1, 2]); d = with_base("fan", dict(choice=np.zeros((6, 12), int), gain=np.maximum(y, 0), loss=np.maximum(-y, 0), seen=on, person=who)); q = {k: jnp.asarray(d[k], jnp.float64) for k in ("gain", "loss", "seen", "base")}; k, m0, s0 = np.exp(float(EYE["count"])), .5, np.exp(-.7); a = [np.asarray(v) for v in known(EYE, q)]; worst = 0.
    for i in range(6):
        for t in range(12): past = np.concatenate([y[j][on[j] > 0] for j in range(i) if who[j] == who[i]] + [y[i, :t][on[i, :t] > 0]]); m = (k * m0 + past.sum()) / (k + len(past)); s = np.sqrt((k * (s0 ** 2 + (m0 - m) ** 2) + ((past - m) ** 2).sum()) / (k + len(past))); r = np.sqrt((k * (s0 ** 2 + m0 ** 2) + (past ** 2).sum()) / (k + len(past))); worst = max(worst, abs(m - a[0][i, t]), abs(s - a[1][i, t]), abs(r - a[2][i, t]))
    line(worst < 1e-5, f"level, spread and size are those of a plain count over all earlier outcomes, rounds before included (largest difference {worst:.0e})")
    x = {**q, "gain": q["gain"].at[:, 6:].add(5.)}; b = known(EYE, x); line(max(float(jnp.abs(b[i][:, :7] - a[i][:, :7]).max()) for i in range(3)) < 1e-9 and float(jnp.abs(b[0][:, 7:] - a[0][:, 7:]).max()) > .01, "an outcome changes what comes after it, and nothing before it")
    one = dict(W.empty(4, 30), gain=jnp.asarray(rng.uniform(.2, 1.7, (4, 30))))
    fa, fb = (np.asarray(felt(dict(EYE, count=J(-14.)), "both", {**one, "gain": g})["gain"] - felt(dict(EYE, count=J(-14.)), "both", {**one, "gain": g})["loss"])[:, 2:] for g in (one["gain"], 7 * one["gain"] + 3)); line(np.abs(fa - fb).max() < 1e-3, f"once the start has faded, points times 7 plus 3 feel the same as points (difference {np.abs(fa - fb).max():.0e})")
    with mp.get_context("spawn").Pool(min(CORES, 2)) as P: r = dict(P.imap_unordered(check_job, [(w, st(3000)) for w in ("both", "units")], 1))
    f = lambda who, w: ", ".join(f"{t} {r[who][w, t]:.0%}" for t in WORLDS); mean = lambda who, w: np.mean([r[who][w, t] for t in WORLDS])
    line(min(r["both"]["both", t] for t in WORLDS) >= .9, f"players who judge by level and spread, in a game never met: the model with both finds {f('both', 'both')} (at least 90%)"); line(mean("both", "both") - mean("both", "units") >= .05, f"    the model with units finds {f('both', 'units')}: rule 1 would see the difference (at least 5 points)")
    line(min(r["units"]["units", t] for t in WORLDS) >= .9 and mean("units", "both") - mean("units", "units") < .05, f"players who take points as they are: units find {f('units', 'units')}, both find {f('units', 'both')}: rule 1 would not see a gain that is not there")
    say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
