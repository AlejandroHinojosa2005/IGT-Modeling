#!/usr/bin/env python3
"""Paper 4, exploration: a rival from the literature. Written December 28, 2026, before the registration, after a check of earlier work; the plan did not know this model.

Zid et al. (2026, Nature Communications, doi 10.1038/s41467-026-75773-4) say that people in drifting bandits do not compare all options. They ask one question: stay or leave? The option that you are on has one value,
which moves toward each outcome. You stay while it is above a threshold. When you leave, you go to any other option, and the value starts again at the threshold. One version has a memory of staying: the pull to
stay grows with every stay and is 0 again after you leave. That is close to our momentum, which does not start again after you leave.

Two questions, for the three long games (Bahrami, restless, four-losses). In the short games there are two options and ten choices, so they are left out.
  1  Is it the better standard model? H1b and H6a say that our network and our rule beat the best model that was built by hand. Three versions, each with one kind and with six kinds of player (as the standard models):
       simple     value (one speed), threshold, noise. 3 numbers
       full       + another speed when the outcome is below the value, a threshold that moves with every stay, and the memory of staying. 8 numbers. The three additions are theirs; that the threshold may move to any
                  level, and not only to 0, is ours, because our outcomes can be losses
       full+where + it also learns what each option pays and goes to the better ones when it leaves. 11 numbers. This one is ours: with four options, leaving to any option would be an unfair handicap
     Fixed before the run: in each game the model to beat in H1b and H6a becomes the version with six kinds that has the lowest loss on validation people, if that loss is lower than the loss of the present standard
     model. Then the files are frozen again before the registration. If no version is better, the present standard model stays, and the best version is reported beside it
  2  Does the memory of staying carry on after you leave? Our rule (script 97's, one kind of player) with its momentum, against the same rule in which the memory starts again at 0 whenever you leave, fitted in the same way.
     Fixed before the run: CARRIES ON in a game if the rule with momentum is better with z > 1.645; STARTS AGAIN if the other one is better with z > 1.645, and then H6b and H7 must be changed before the registration;
     otherwise the two cannot be told apart in that game, and the paper says so. The rule without momentum stands beside them
Training people to fit, validation people to judge; test people and the IGT are not read. No frozen file and no frozen script is changed.

  ~/.venvs/p4/bin/python scripts/120_p4_stay_or_leave.py check       # made-up players: does each model find its own rule, and can the two memories be told apart?
  ~/.venvs/p4/bin/python scripts/120_p4_stay_or_leave.py games       # the three long games. If it stops, run it again: finished models are kept
Writes output/p4/stay_or_leave/. Needs scripts 86, 93, 94, 95, 97, 104 and 109, the weights of job 12 and the frozen files of job 23.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, multiprocessing as mp, pickle, time, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1)); OUT = os.path.join(ROOT, "output", "p4", "stay_or_leave" if QUICK == 1 else "stay_or_leave_quick")
FROZEN = os.path.join(ROOT, "output", "p4", "frozen", "weights"); CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); st = lambda n: max(20, int(n * QUICK)); Z95 = 1.645
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
O = load("p4onerule", "109_p4_one_rule.py"); E, M, H, R = O.E, O.M, O.H, O.R; jax, jnp = E.jax, E.jnp; sg, J = jax.nn.sigmoid, jnp.array; LONG = ("bahrami", "restless", "four-losses"); F = {}; get = lambda f: pickle.load(open(f, "rb"))
PARTS = ("replaying", "others", "speeds", "bend", "momentum", "gears", "route")          # the registered rule's seven parts (script 97)
def digits(double): jax.config.update("jax_enable_x64", double)                            # as in script 97: rules with 64-bit numbers, standard models with 32

# ------------------------------------------------------------------ 1. stay or leave
def leave_run(p, d, K):
    """Log-chance of every option before every choice. v: the value of the option that you are on. bar: the threshold. kept: the memory of staying, 0 after every leave. worth: what each option pays (only with "w_pull")."""
    B = d["choice"].shape[0]; f = lambda k: jnp.moveaxis(d[k], 0, 1); up = sg(p["fast"]); down = sg(p["fast_low"]) if "fast_low" in p else up; bar0 = p["bar"]; hold = sg(p["hold"]) if "hold" in p else 1.; end = p["bar_end"] if "bar_end" in p else bar0; pull, pace = (p["pull"], sg(p["pace"])) if "pull" in p else (0., 0.)
    def go(s, t):
        v, bar, kept, last, worth = s; ch, gain, loss, reset, seen = t; r = reset > 0; last, worth = (jnp.where(r[:, None], 0., x) for x in (last, worth)); has = last.sum(-1) > 0
        stay = jnp.exp(p["b"]) * (v - bar) + pull * kept; w = p["w_pull"] * worth if "w_pull" in p else jnp.zeros((B, K)); other = jax.nn.log_softmax(jnp.where(last > 0, -1e9, w)); lp = jnp.where(last > 0, jax.nn.log_sigmoid(stay)[:, None], jax.nn.log_sigmoid(-stay)[:, None] + other); lp = jnp.where(has[:, None], lp, jax.nn.log_softmax(w))
        one = jax.nn.one_hot(ch, K); stayed = has & ((one * last).sum(-1) > .5); y = gain - loss; v0 = jnp.where(stayed, v, bar0); v1 = v0 + jnp.where(y > v0, up, down) * (y - v0); bar1 = jnp.where(stayed, hold * bar + (1 - hold) * end, bar0); kept1 = jnp.where(stayed, kept + pace * (1 - kept), 0.)
        if "w_pull" in p: a = sg(p["w_fast"]); worth1 = jnp.where(one > 0, worth + a * (y[:, None] - worth), sg(p["w_keep"]) * worth)
        else: worth1 = worth
        q = seen > 0; return (jnp.where(q, v1, v), jnp.where(q, bar1, bar), jnp.where(q, kept1, kept), jnp.where(q[:, None], one, last), jnp.where(q[:, None], worth1, worth)), lp
    z = jnp.zeros(B); return jnp.moveaxis(jax.lax.scan(go, (z + bar0, z + bar0, z, jnp.zeros((B, K)), jnp.zeros((B, K))), tuple(f(k) for k in ("choice", "gain", "loss", "reset", "seen")))[1], 0, 1)
simple = lambda k: dict(fast=J(0.), bar=J(.5), b=J(1.)); full = lambda k: dict(simple(k), fast_low=J(0.), hold=J(2.), bar_end=J(.5), pull=J(.5), pace=J(-1.)); where = lambda k: dict(full(k), w_pull=J(1.), w_fast=J(-.5), w_keep=J(2.))
MODELS = {"simple": (leave_run, simple), "full": (leave_run, full), "full+where": (leave_run, where)}; MODELS.update({k + ", six kinds": H.kinds(*v) for k, v in list(MODELS.items())})
def fit_leave(name, tr, va, start, steps): g, s = MODELS[name]; return M.fit(g, lambda k: H.shaken(s(jax.random.fold_in(k, start)), jax.random.fold_in(k, 7 + start)), tr, va, steps, .02, 1)[1]          # as script 95 fits the standard models

# ------------------------------------------------------------------ 2. our rule with a memory of staying that starts again
def again_module():
    """Script 95 with one line changed: after a leave, the memory of staying is 0. The file itself is not touched."""
    if "p4explore_again" in sys.modules: return sys.modules["p4explore_again"]
    f = os.path.join(HERE, "95_p4_explore.py"); src = open(f).read(); old, new = 'jnp.where(count, stays + sg(p["stay_pace"]) * (stayed - stays), stays)', 'jnp.where(count, stayed * (stays + sg(p["stay_pace"]) * (1 - stays)), stays)'
    if src.count(old) != 1: sys.exit("Script 95 has changed: the line of the memory of staying was not found once.")
    m = types.ModuleType("p4explore_again"); m.__file__ = f; keep = dict(sys.modules); sys.modules["p4explore_again"] = m; exec(compile(src.replace(old, new), f, "exec"), m.__dict__)
    for k, v in keep.items(): sys.modules[k] = v          # script 95 loads its helpers under fixed names: give every name back
    return m
def again_run(p, d, K):
    m = again_module()
    if "route" not in p: return m.run(p, d, K)
    keep = sys.modules["p4explore"]; sys.modules["p4explore"] = m          # script 104's run looks its rule up under this name
    try: return R.run(p, d, K)
    finally: sys.modules["p4explore"] = keep
RUNS = {"carries on": O.run, "starts again": again_run}
def fresh_rule(run, tr, va, copies, names, steps, seeds):
    """Four copies, then the parts, fitted twice more: script 113's way, for any run."""
    K = tr["n_options"]; again = lambda p: M.fit(run, lambda k: H.shaken(p, k), tr, va, steps, .02, seeds)[1]; return again(again(O.with_parts(E.fresh(copies, (), tr, va, steps, seeds), names, K)))

# ------------------------------------------------------------------ the jobs
def ready(data): F.update(data)
def path(j): return os.path.join(OUT, "models", "_".join(str(x) for x in j).replace(" ", "-").replace(",", "").replace("+", "and") + ".pkl")
def job(j):
    if os.path.exists(path(j)): return j, 0.
    t0 = time.time(); what, t = j[:2]; tr, va = F[t]
    if what == "leave": digits(False); g = MODELS[j[2]][0]; p = fit_leave(j[2], tr, va, j[3], st(3000)); L = M.losses(g, p, va)
    else:          # the rule that starts again: from the frozen rule, and from new starts; the better one counts, as in script 97
        digits(True); one = get(os.path.join(FROZEN, f"{t}_rules.pkl"))["p"]["one"]; p = M.fit(again_run, lambda k: H.shaken(one, k), tr, va, st(2000), .02, 3)[1] if j[2] == "near" else fresh_rule(again_run, tr, va, 4, PARTS, st(2000), 3); L = M.losses(again_run, p, va)
    jax.clear_caches(); pickle.dump(dict(p=E.host(p), L=np.asarray(L, float)), open(path(j) + ".tmp", "wb")); os.replace(path(j) + ".tmp", path(j)); return j, (time.time() - t0) / 60
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in LONG}; t0 = time.time(); names = list(MODELS)
    jobs = [("rule", t, w) for t in LONG for w in ("fresh", "near")] + [("leave", t, n, s) for t in LONG for n in names[::-1] for s in (0, 1, 2)]; os.makedirs(os.path.join(OUT, "models"), exist_ok=True); print(f"{len(jobs)} models on {min(CORES, len(jobs))} cores", flush=True)
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(data,)) as P:
        for i, (j, m) in enumerate(P.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {' '.join(map(str, j))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    D = {t: data[t][1] for t in LONG}; n = {t: D[t]["score"].sum() for t in LONG}; ch = {t: np.log(D[t]["n_options"]) * n[t] for t in LONG}; low = lambda q: min(q, key=lambda r: r["L"].sum()); leave = {(t, k): low([get(path(("leave", t, k, s))) for s in (0, 1, 2)]) for t in LONG for k in names}; std, rule = {}, {}
    for t in LONG:
        digits(False); s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); std[t] = s["name"], M.losses(H.MODELS[s["name"]][0], s["p"], D[t]).astype(float); digits(True); r = get(os.path.join(FROZEN, f"{t}_rules.pkl"))["p"]
        rule[t] = {"carries on": np.asarray(M.losses(O.run, r["one"], D[t]), float), "none": np.asarray(M.losses(O.run, r["no momentum"], D[t]), float), "starts again": low([get(path(("rule", t, w))) for w in ("fresh", "near")])["L"]}; jax.clear_caches()
    row = lambda name, f: say(f"  {name:46s}" + "".join(f"{f(t):>20s}" for t in LONG)); per = lambda l: lambda t: f"{l(t).sum() / n[t]:.4f}"
    say(f"Paper 4: stay or leave? The model of Zid et al. (2026) in the three long games. {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Training people to fit, validation people to judge; test people were not read.")
    say("\n1. THE STANDARD MODEL. Loss per choice (lower is better)"); row("", str); row("people", lambda t: str(D[t]["person"].max() + 1)); row("the present standard model", lambda t: std[t][0].replace(", six kinds", ", six")); row("  its loss", per(lambda t: std[t][1]))
    for k in names: row(f"stay or leave, {k}", per(lambda t: leave[t, k]["L"]))
    row("our rule, one kind of player", per(lambda t: rule[t]["carries on"])); row("chance", lambda t: f"{ch[t] / n[t]:.4f}"); six = [k for k in names if "six" in k]; best = {t: min(six, key=lambda k: leave[t, k]["L"].sum()) for t in LONG}; new = {t: leave[t, best[t]]["L"] for t in LONG}; wins = {t: new[t].sum() < std[t][1].sum() for t in LONG}
    row("best version with six kinds", lambda t: best[t].replace(", six kinds", "")); row("  against the present standard model, z", lambda t: f"{M.zscore(std[t][1], new[t], D[t]):+.1f}"); row("  our rule against the best version, z", lambda t: f"{M.zscore(new[t], rule[t]['carries on'], D[t]):+.1f}"); row("THE MODEL TO BEAT", lambda t: "STAY OR LEAVE" if wins[t] else "stays as it is")
    say("  (z above 0: the first-named model is the worse one in line 'present standard model', and our rule is the better one in line 'our rule')")
    say("\n2. THE MEMORY OF STAYING in our rule. Loss per choice"); row("", str); row("it carries on after a leave (momentum)", per(lambda t: rule[t]["carries on"])); row("it starts again after every leave", per(lambda t: rule[t]["starts again"])); row("no memory of staying", per(lambda t: rule[t]["none"])); z = {t: M.zscore(rule[t]["starts again"], rule[t]["carries on"], D[t]) for t in LONG}
    row("carries on against starts again, z", lambda t: f"{z[t]:+.1f}"); row("starts again against none, z", lambda t: f"{M.zscore(rule[t]['none'], rule[t]['starts again'], D[t]):+.1f}"); row("VERDICT", lambda t: "CARRIES ON" if z[t] > Z95 else "STARTS AGAIN" if z[t] < -Z95 else "cannot be told")
    say("\nWhat to do, by the rules set before the run"); say(f"  H1b and H6a: " + ("a new model to beat in " + ", ".join(t for t in LONG if wins[t]) + ": freeze again before the registration." if any(wins.values()) else "nothing changes; the best version is reported beside the standard model.")); bad = [t for t in LONG if z[t] < -Z95]; say("  H6b and H7: " + ("MUST BE CHANGED before the registration (" + ", ".join(bad) + ")." if bad else "they stand."))
    say("\nNumbers of the full version, one kind of player"); row("", str); s_ = lambda v: 1 / (1 + np.exp(-float(v))); P_ = lambda t: leave[t, "full"]["p"]; [row(*x) for x in (("speed, outcome above the value", lambda t: f"{s_(P_(t)['fast']):.2f}"), ("speed, outcome below the value", lambda t: f"{s_(P_(t)['fast_low']):.2f}"), ("threshold after a leave", lambda t: f"{float(P_(t)['bar']):.2f}"), ("threshold after many stays", lambda t: f"{float(P_(t)['bar_end']):.2f}"), ("memory of staying: pull", lambda t: f"{float(P_(t)['pull']):+.2f}"), ("memory of staying: speed", lambda t: f"{s_(P_(t)['pace']):.2f}"))]

# ------------------------------------------------------------------ made-up players, in plain numpy
def players(kind, people, rng, T=150, K=4):
    """leave: they follow the full version with a memory of staying. values: they compare the values of all options and stay a little. carries on, starts again: they compare values, and a memory of staying pulls."""
    r = np.arange(people); mu = rng.uniform(20, 80, (people, K)); ch, G, P = np.zeros((people, T), np.int32), np.zeros((people, T)), np.zeros((people, T, K)); v, bar, kept, S = np.full(people, .9), np.full(people, .9), np.zeros(people), np.zeros(people); last = np.zeros((people, K)); Q = np.zeros((people, K))
    for t in range(T):
        if kind == "leave":
            s = 1 / (1 + np.exp(-(4 * (v - bar) + 2.5 * kept))); p = np.where(last > 0, s[:, None], (1 - s)[:, None] / (K - 1)) if t else np.full((people, K), 1 / K)
        else: z = 3 * Q + (.4 if kind == "values" else 3 * (S if kind == "carries on" else kept)[:, None]) * last; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        j = np.minimum((p.cumsum(1) > rng.random((people, 1))).argmax(1), K - 1); o = np.clip(np.round(mu[r, j] + rng.normal(0, 4, people)), 1, 100) / 55; ch[:, t], G[:, t], P[:, t] = j, o, p; stayed = (last[r, j] > 0)
        v0 = np.where(stayed, v, .9); v = v0 + np.where(o > v0, .5, .7) * (o - v0); bar = np.where(stayed, .9 * bar + .1 * .7, .9); kept = np.where(stayed, kept + .3 * (1 - kept), 0.); S = S + .3 * (stayed - S) if t else S; Q *= .9; Q[r, j] = Q[r, j] / .9 + .6 * (o - Q[r, j] / .9); last[:] = 0; last[r, j] = 1; mu = np.clip(.98 * mu + 1 + rng.normal(0, 4, mu.shape), 1, 100)
    f = lambda x: np.asarray(x, np.float32); reset = np.zeros((people, T)); reset[:, 0] = 1; return dict(choice=ch, gain=f(G), loss=f(0 * G), left=f(0 * G), reset=f(reset), score=f(1 + 0 * G), seen=f(1 + 0 * G), n_options=K, batch=64, person=r, cue=np.zeros((people, T), int)), P
def check_job(a):
    kind, model, steps = a; rng = np.random.default_rng([120, ["leave", "values", "carries on", "starts again"].index(kind)]); tr, va, (te, P) = players(kind, 300, rng)[0], players(kind, 100, rng)[0], players(kind, 300, rng)
    if model in RUNS: digits(True); run = RUNS[model]; p = fresh_rule(run, tr, va, 2, ("momentum",), steps, 2)
    elif model in MODELS: digits(False); run = MODELS[model][0]; p = min((fit_leave(model, tr, va, s, steps) for s in (0, 1)), key=lambda p: M.losses(run, p, va).sum())
    else: digits(False); run, s = H.MODELS[model]; p = M.fit(run, lambda k: H.shaken(s(k), k), tr, va, steps, .02, 2)[1]
    L = np.asarray(M.losses(run, p, te), float); jax.clear_caches(); true = -np.log(np.take_along_axis(P, te["choice"][..., None], -1)[..., 0]); return kind, model, L, true, te["person"]
def check(say):
    p, d = players("carries on", 5, np.random.default_rng(3), 30); names = ("momentum", "route"); digits(True); q = O.with_parts(M.trace_init(jax.random.PRNGKey(0), 4), names, 4); q = {**q, "stay_pull": J(0.), "route": J([.7, -1.])}; b = M.arrays(p, slice(0, 5)); same = float(np.abs(np.asarray(O.run(q, b, 4)) - np.asarray(again_run(q, b, 4))).max()); q["stay_pull"] = J(2.); differ = float(np.abs(np.asarray(O.run(q, b, 4)) - np.asarray(again_run(q, b, 4))).max()); ok = same < 1e-9 < 1e-3 < differ; good = ok
    say(f"Check on made-up players (no person's data): 300 to learn from, 100 to stop by, 300 to judge; 150 choices, four options"); say(f"{'PASS' if ok else 'FAIL'}  the two rules are the same without a pull to stay (difference {same:.0e}) and differ with one (up to {differ:.2f})")
    steps = st(1500); jobs = [("leave", m, steps) for m in ("simple", "full", "full+where", "Kalman filter +")] + [("values", m, steps) for m in ("full", "full+where", "Kalman filter +")] + [(k, m, steps) for k in RUNS for m in RUNS]; got = {}
    with mp.get_context("spawn").Pool(min(CORES, len(jobs))) as P:
        for k, m, L, true, who in P.imap_unordered(check_job, jobs, 1): got[k, m] = L; got[k] = true; got["who"] = who; print(f"  {k}: {m}", flush=True)
    find = lambda k, m: (np.log(4) * got[k].size - got[k, m].sum()) / (np.log(4) * got[k].size - got[k].sum()); z = lambda k, worse, better: M.zscore(got[k, worse], got[k, better], dict(person=got["who"]))
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    line(find("leave", "full") >= .98, "players who stay or leave: the full version finds " + f"{find('leave', 'full'):.1%} of what can be predicted (at least 98%); simple {find('leave', 'simple'):.1%}, full+where {find('leave', 'full+where'):.1%}, Kalman filter + {find('leave', 'Kalman filter +'):.1%}")
    b = max(("full", "full+where"), key=lambda m: find("values", m)); line(z("values", b, "Kalman filter +") > Z95, f"players who compare all values: the Kalman filter + is better than the best version ({b}), z = {z('values', b, 'Kalman filter +'):.1f}, so stay or leave does not win everywhere")
    for k, o in (("carries on", "starts again"), ("starts again", "carries on")): line(z(k, o, k) > Z95, f"players whose memory of staying {k}: the rule that {k} is better, z = {z(k, o, k):.1f}; it finds {find(k, k):.1%}, the other {find(k, o):.1%}")
    say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
