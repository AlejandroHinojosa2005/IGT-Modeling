#!/usr/bin/env python3
"""Paper 4: the registered scoring. First written December 27, 2026; rewritten December 28, 2026 for H1a, H1b, H2 and H6 in their new forms. No test person was read before either version.

The order is fixed, and every step after the registration runs once: its result file is never overwritten.
  before the registration
    rehearse     everything below on made-up people, networks included. No person's data. Also: do the tests give a false alarm about 5% of the time?
    freeze       trains everything that is scored, on the training people; validation people choose between starts. Writes output/p4/frozen/. About three hours on 16 cores; finished parts are kept
    settings     writes output/p4/registered.json: what is scored, with a fingerprint of every frozen file. Paste the last one into the form
    validation   H1, H2 and H6 with the validation people in the place of the test people: does the script run on the real files? Nothing new is seen
  after the registration (each needs --registered and the address of the registration)
    1 test       the test people of the six training tasks: H1a, H1b, H2, H6
    2 igt        the disclosed IGT samples: H3, H4. Needs data-raw/p4_igt.csv from script 97b. (The check task, script 101, comes between the two; it is described, not tested)
What is scored
  networks       script 80's network with more room (6 variables for each option, 3 for the task, layers of 16 units: the rule of script 113), 3,000 steps for each task that it learns (the rule of script
                 108), price 0.0003 (the plan's 98% rule chose it for all three sorts of network in job 13), three starts. The loss of a choice is the average over the three starts.
                 own: one for each task; together: one for all six; quiet: one without the two loss tasks
  the rule       four copies and seven parts (script 109), for each task: one kind of player; without momentum; without routes; three kinds of player. The best of several starts on validation people,
                 script 109's own fit among them
  standard       the task's hand-built model with six kinds of player; the start that was best on validation people (script 95)
  z              paired over people: sum of the differences / (their standard deviation x square root of the number of people)
  H1a            the network of all tasks keeps at least 90% of what the task's own network predicts above chance: the lower end of the one-sided 95% interval (people resampled 10,000 times) is above
                 90%, in every task
  H1b            the task's own network beats the standard model, z > 1.645, in every task
  H2             first free choice of a Horizon game: the own network, told the true number of choices left, predicts better than when it is told the other number (script 111), z > 1.645
  H3a, b, c      IGT, choices 2 to 100, each predicted from the earlier ones; both samples together (600 people), each sample described. a: better than win-stay/lose-shift, z > 1.645.
                 b: worse than NOVA, z < -1.645. c: NOVA's lead per choice is larger after a net loss, whatever the person then chose, than after the
                 other outcomes, z > 1.645 (changed December 28, before registration: a test of the choices where people stayed would also reward a predictor that only says "stay" more often)
  H4             on the choice after a net loss, the network trained with the loss tasks beats the one trained without them, z > 1.645
  H6a            the rule with one kind of player beats the standard model, z > 1.645, in five tasks; the Horizon task is described
  H6b            in each long game (Bahrami, restless, four-losses) the rule without momentum predicts worse, z > 1.645, and so does the rule without routes
  H6c            in every task, three kinds of player predict better than one, z > 1.645, and close at least a third of the distance between the rule with one kind and the task's own network
  The IGT's outcomes are divided by one number, their root mean square in the two samples (wins and losses apart, as shown)

  ~/.venvs/p4/bin/python scripts/97_p4_score.py rehearse
Writes output/p4/score/ and output/p4/frozen/. Needs scripts 80, 86, 91, 93, 94, 95, 99, 104, 109, 110, 111 and 113, the exploration's weights (job 12) and script 109's (job 20).
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, importlib.util, json, multiprocessing as mp, pickle, re, shutil, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2)))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
E = load("p4explore", "95_p4_explore.py"); M, H, N = E.M, E.H, E.N; Z95, PART, THIRD = 1.645, .90, 1 / 3; PRICE, WIDE = 3e-4, dict(D=6, E=3, hidden=16); TASKS, LOSS_TASKS, LONG, FIVE = E.TASKS, ("fan", "four-losses"), ("bahrami", "restless", "four-losses"), tuple(t for t in E.TASKS if t != "horizon")
COMMON, HABITS = ("replaying", "others", "speeds", "bend", "momentum", "gears", "route"), ("momentum", "route"); weights = lambda out, *a: os.path.join(out, "weights", f"{a[0]}_{a[1]}_{a[2]}_{a[3]}".replace(" ", "-").replace("'", "") + ".pkl"); get = lambda f: pickle.load(open(f, "rb"))
def digits(double): E.jax.config.update("jax_enable_x64", double)          # script 99 switches 64-bit numbers on for the whole process: the rules use them, the networks and the older models do not
def put(x, f): pickle.dump(x, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)

# ------------------------------------------------------------------ the statistics
def z_of(x): x = np.asarray(x, float); return x.sum() / (x.std(ddof=1) * np.sqrt(len(x)))
def lower(num, den, q=.05, draws=10000, seed=97): r = np.random.default_rng(seed).integers(0, len(num), (draws, len(num))); return float(np.quantile(num[r].sum(1) / den[r].sum(1), q))
def per(l, d): return M.per_person(l, d)
def h1a(own, all_, d): n = per(d["score"], d); x = per(own, d) - per(all_, d); return x.sum() / n.sum(), lower(x, n)
def beats(worse, better, d): return z_of(per(worse, d) - per(better, d))
def keeps(model, best, d): c = per(d["score"], d) * np.log(d["n_options"]); a, b = c - per(model, d), c - per(best, d); return a.sum() / b.sum(), lower(a, b)
def closes(one, three, net, d=None):
    """How much of the distance from the rule to the network do more kinds of player close? Holds from a third on; if the rule is as good as the network already, any gain is enough."""
    a, b = float((one - three).sum()), float((one - net).sum()); return (a / b if b > 0 else np.nan), a >= THIRD * b
def h3(net, wsls, nova, after_loss):
    """Log-probabilities, people x 99 choices. H3c sorts the choices only by what was known before them (the last outcome), never by the choice itself."""
    gap = nova - net; w = after_loss; k, m = w.sum(1), (~w).sum(1); has = (k > 0) & (m > 0); c = (gap * w).sum(1)[has] / k[has] - (gap * ~w).sum(1)[has] / m[has]; return z_of((net - wsls).sum(1)), z_of((net - nova).sum(1)), z_of(c), c.mean(), int(has.sum())
def h4(with_, without, after_loss): x = ((with_ - without) * after_loss).sum(1)[after_loss.any(1)]; return z_of(x), x.sum() / after_loss.sum()

# ------------------------------------------------------------------ the models that are scored
def networks(out, who, price=PRICE): return [get(weights(out, who, "network", price, s))["p"] for s in E.STARTS if os.path.exists(weights(out, who, "network", price, s))]
def net_loss(ps, d): return np.mean([E.net_losses(p, d)[0] for p in ps], 0).astype(float)
def best_start(out, t, kind, x): q = [get(weights(out, t, kind, x, s)) for s in E.STARTS if os.path.exists(weights(out, t, kind, x, s))]; return min(q, key=lambda r: r["of"][t]["L"].sum())["p"]
def of_who(who): return list(TASKS) if who == "together" else [t for t in TASKS if t not in LOSS_TASKS] if who == "quiet" else [who]
def freeze_job(a):
    what, who, start, out, old, steps, fit_steps, seeds = a; t0 = time.time(); f = weights(out, who, "network", PRICE, start) if what == "network" else os.path.join(out, "weights", f"{who}_rules.pkl")
    if os.path.exists(f): return a, 0.
    if what == "network":
        digits(False); own = of_who(who); n = steps * len(own); p, _ = N.train([E.slim(E.F[t][0]) for t in own], [E.slim(E.F[t][1]) for t in own], PRICE, seed=start, steps=n, warmup=n // 4, every=n, **WIDE); put(dict(p=E.host(p), of={t: dict(L=E.net_losses(p, E.F[t][1])[0]) for t in own}), f); E.jax.clear_caches(); return a, (time.time() - t0) / 60
    X = load("p4small", "113_p4_small_rule.py"); digits(True); O = X.O; tr, va = E.F[who]; K = tr["n_options"]; loss = lambda p, k=1: float(X.M.losses(X.runner(k), p, va).sum()); again = lambda p: X.M.fit(O.run, lambda k: X.H.shaken(p, k), tr, va, fit_steps, .02, seeds)[1]; best = lambda q, k=1: min(q, key=lambda p: loss(p, k)); fresh = lambda names: X.fit_rule(tr, va, 4, names, 1, None, fit_steps, seeds); r = {}
    found = os.path.join(os.path.dirname(old), "one_rule", "way_2000.pkl"); first = [w["p"][who] for w in get(found) if set(w["parts"]) == set(COMMON)] if os.path.exists(found) and not out.endswith("rehearsal") else []
    q = first + [again(p) for p in first] + [fresh(COMMON)]; r["one"] = best(q); E.jax.clear_caches()
    for part, name in (("momentum", "no momentum"), ("route", "no route")):
        if part == "route" and K == 2: continue
        r[name] = best([again(O.without(r["one"], part)), fresh(tuple(n for n in COMMON if n != part))]); E.jax.clear_caches()
    r["three"] = X.fit_rule(tr, va, 4, COMMON, 3, r["one"], fit_steps, seeds); E.jax.clear_caches(); s = fresh(HABITS); r["small, three"] = X.fit_rule(tr, va, 4, HABITS, 3, s, fit_steps, seeds); put(dict(p={k: E.host(p) for k, p in r.items()}, L={k: loss(p, 3 if "three" in k else 1) for k, p in r.items()}, n={k: E.nums(p) for k, p in r.items()}), f); return a, (time.time() - t0) / 60
def freeze(out, old, data, steps=3000, fit_steps=2000, seeds=3, starts=None):
    os.makedirs(os.path.join(out, "weights"), exist_ok=True); st = E.STARTS if starts is None else starts; order = ("together", "quiet", "four-losses", "restless", "bahrami", "horizon", "fan", "two-armed"); more = (out, old, steps, fit_steps, seeds); jobs = [("network", "together", s, *more) for s in st] + [("rules", t, 0, *more) for t in order[2:]] + [("network", w, s, *more) for w in order[1:] for s in st]; t0 = time.time()
    with mp.get_context("spawn").Pool(min(len(jobs), CORES), initializer=E.ready, initargs=(data,)) as P:
        for i, (a, m) in enumerate(P.imap_unordered(freeze_job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {a[0]}, {a[1]}, start {a[2]}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    for t in TASKS: std = H.OF[t][-1] + ", six kinds"; h = min((16, 64), key=lambda h: min(get(weights(old, t, "ceiling", h, s))["of"][t]["L"].sum() for s in E.STARTS if os.path.exists(weights(old, t, "ceiling", h, s)))); put(dict(name=std, p=best_start(old, t, "standard", std)), os.path.join(out, "weights", f"{t}_standard.pkl")); put(dict(name=f"{h} units", p=best_start(old, t, "ceiling", h)), os.path.join(out, "weights", f"{t}_ceiling.pkl"))
def prints(out): w = os.path.join(out, "weights"); return {f: hashlib.sha256(open(os.path.join(w, f), "rb").read()).hexdigest() for f in sorted(os.listdir(w)) if f.endswith(".pkl")}
def settings(out):
    P = prints(out); need = [os.path.basename(weights(out, w, "network", PRICE, s)) for w in ("together", "quiet", *TASKS) for s in E.STARTS] + [f"{t}_{k}.pkl" for t in TASKS for k in ("rules", "standard", "ceiling")]; miss = [f for f in need if f not in P]
    if miss: sys.exit(f"Run 'freeze' first. Missing: {', '.join(miss)}")
    used = ("80_p4_network.py", "86_p4_measures.py", "91_p4_missing.py", "93_p4_tasks.py", "94_p4_models.py", "95_p4_explore.py", "97_p4_score.py", "104_p4_routes.py", "109_p4_one_rule.py", "110_p4_horizon_look.py", "111_p4_told_truth.py", "113_p4_small_rule.py"); sha = lambda f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
    return {"written": time.strftime("%Y-%m-%d %H:%M"), "networks": dict(price=PRICE, starts=len(E.STARTS), steps_for_each_task=3000, **WIDE), "price of the network of all tasks": PRICE, "standard model": {t: get(os.path.join(out, "weights", f"{t}_standard.pkl"))["name"] for t in TASKS}, "ceiling": {t: get(os.path.join(out, "weights", f"{t}_ceiling.pkl"))["name"] for t in TASKS}, "the rule": "4 copies + " + ", ".join(COMMON), "numbers in the rule": {t: get(os.path.join(out, "weights", f"{t}_rules.pkl"))["n"] for t in TASKS}, "scripts": {f: sha(f) for f in used}, "frozen files": {f: P[f] for f in need}, "FINGERPRINT OF ALL FROZEN FILES": hashlib.sha256("".join(P[f] for f in sorted(need)).encode()).hexdigest()}

# ------------------------------------------------------------------ step 1: people of the training tasks
def step_people(out, test, say):
    """test: {task: people to score}. Returns the verdicts."""
    X = load("p4small", "113_p4_small_rule.py"); U = load("p4told", "111_p4_told_truth.py"); digits(False); ok = {}; all_ = networks(out, "together"); own = {t: networks(out, t) for t in TASKS}; L, n = {}, {t: test[t]["score"].sum() for t in TASKS}; row = lambda name, f, S=TASKS: say(f"  {name:46s}" + "".join(f"{f(t) if t in S else '-':>19s}" for t in TASKS)); yes = lambda b: "yes" if b else "NO"
    for t in TASKS:
        d = test[t]; w = lambda k: get(os.path.join(out, "weights", f"{t}_{k}.pkl")); r, s, c = w("rules")["p"], w("standard"), w("ceiling"); L[t] = dict(all=net_loss(all_, d), own=net_loss(own[t], d), std=M.losses(H.MODELS[s["name"]][0], s["p"], d).astype(float), ceiling=M.losses(M.gru_run, c["p"], d).astype(float)); digits(True); L[t].update({k: X.M.losses(X.runner(3 if "three" in k else 1), p, d).astype(float) for k, p in r.items()}); digits(False); E.jax.clear_caches()
    row("", str); row("people", lambda t: str(test[t]["person"].max() + 1)); row("choices", lambda t: str(int(n[t]))); say("Loss per choice")
    for k, name in (("own", "the task's own network"), ("all", "one network for all tasks"), ("one", "the rule"), ("three", "the rule, three kinds of player"), ("no momentum", "the rule without momentum"), ("no route", "the rule without routes"), ("small, three", "4 copies + habits, three kinds (described)"), ("std", "standard model, six kinds"), ("ceiling", "unrestricted network (described)")): row(name, lambda t: f"{L[t][k].sum() / n[t]:.4f}" if k in L[t] else "-")
    say("Share of what the own network predicts above chance"); [row(name, lambda t: f"{keeps(L[t][k], L[t]['own'], test[t])[0]:.1%}") for k, name in (("one", "the rule"), ("three", "the rule, three kinds of player"), ("small, three", "4 copies + habits, three kinds (described)"), ("std", "standard model, six kinds"))]
    q = {t: keeps(L[t]["all"], L[t]["own"], test[t]) for t in TASKS}; ok["H1a"] = all(q[t][1] > PART for t in TASKS); say(f"\nH1a. One network for all tasks keeps at least {PART:.0%} of what each task's own network predicts above chance: {'HOLDS' if ok['H1a'] else 'DOES NOT HOLD'}"); row("keeps", lambda t: f"{q[t][0]:.1%}"); row("lower limit", lambda t: f"{q[t][1]:.1%} {yes(q[t][1] > PART)}"); x = {t: h1a(L[t]["own"], L[t]["all"], test[t]) for t in TASKS}; row("nats per choice (described)", lambda t: f"{x[t][0]:+.4f}")
    z = {t: beats(L[t]["std"], L[t]["own"], test[t]) for t in TASKS}; ok["H1b"] = all(z[t] > Z95 for t in TASKS); say(f"\nH1b. Each task's own network beats the standard model with six kinds of player: {'HOLDS' if ok['H1b'] else 'DOES NOT HOLD'}"); row("z", lambda t: f"{z[t]:.1f} {yes(z[t] > Z95)}")
    d = test["horizon"]; a, b, long_ = U.first_loss(lambda g: np.mean([E.probs("network", p, g) for p in own["horizon"]], 0), d); v = U.verdict(a, b, d); ok["H2"] = v["z"] > Z95; say(f"\nH2. Told the true number of choices left, the network predicts the first free Horizon choice better than told the other number: {'HOLDS' if ok['H2'] else 'DOES NOT HOLD'}\n  gain {v['gain']:+.4f} per choice, z = {v['z']:.2f}; {v['up']:.0%} of people; {v['share']:.1%} of what the network predicts there")
    a = {t: beats(L[t]["std"], L[t]["one"], test[t]) for t in TASKS}; ok["H6a"] = all(a[t] > Z95 for t in FIVE); say(f"\nH6a. The rule beats the standard model with six kinds of player in five tasks: {'HOLDS' if ok['H6a'] else 'DOES NOT HOLD'}"); row("z", lambda t: f"{a[t]:.1f} " + (yes(a[t] > Z95) if t in FIVE else "(described)"))
    m, r = ({t: beats(L[t][k], L[t]["one"], test[t]) for t in S} for k, S in (("no momentum", TASKS), ("no route", LONG))); ok["H6b"] = all(m[t] > Z95 and r[t] > Z95 for t in LONG); say(f"\nH6b. In the three long games the rule needs momentum and routes: {'HOLDS' if ok['H6b'] else 'DOES NOT HOLD'}"); row("z, worse without momentum", lambda t: f"{m[t]:.1f} " + (yes(m[t] > Z95) if t in LONG else "(described)")); row("z, worse without routes", lambda t: f"{r[t]:.1f} {yes(r[t] > Z95)}", LONG)
    z = {t: beats(L[t]["one"], L[t]["three"], test[t]) for t in TASKS}; g = {t: closes(L[t]["one"], L[t]["three"], L[t]["own"], test[t]) for t in TASKS}; ok["H6c"] = all(z[t] > Z95 and g[t][1] for t in TASKS); say(f"\nH6c. Three kinds of player predict better than one, and close at least a third of the distance to the own network, in every task: {'HOLDS' if ok['H6c'] else 'DOES NOT HOLD'}"); row("z", lambda t: f"{z[t]:.1f} {yes(z[t] > Z95)}"); row("closed", lambda t: (f"{g[t][0]:.0%} " if g[t][0] == g[t][0] else "no distance ") + yes(g[t][1])); say("\nIn short: " + ", ".join(f"{k} {'holds' if v else 'does not hold'}" for k, v in ok.items())); return ok

# ------------------------------------------------------------------ step 2: the IGT
def igt_people(path):
    """data-raw/p4_igt.csv (script 97b): sample, subj, trial, choice (1 to 4), win, loss, lp_nova, lp_wsls."""
    X = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f): X.setdefault((r["sample"], int(r["subj"])), []).append([int(r["trial"])] + [float(r[k]) if r[k] not in ("NA", "") else np.nan for k in ("choice", "win", "loss", "lp_nova", "lp_wsls")])
    ids = sorted(X); A = np.array([sorted(X[i]) for i in ids]); assert A.shape[1:] == (100, 6) and (A[..., 0] == np.arange(1, 101)).all() and not np.isnan(A[:, 1:]).any(); return np.array([i[0] for i in ids]), A[..., 1].astype(int) - 1, np.abs(A[..., 2]), np.abs(A[..., 3]), A[:, 1:, 4], A[:, 1:, 5]
def step_igt(out, igt, say):
    sample, ch, win, loss, nova, wsls = igt; n, T = ch.shape; s = np.sqrt((win ** 2 + loss ** 2).mean()); f = lambda v: np.asarray(v, np.float32); one = np.ones((n, T)); reset = 0 * one; reset[:, 0] = 1; d = dict(choice=ch.astype(np.int32), gain=f(win / s), loss=f(loss / s), left=f(0 * one), reset=f(reset), score=f(one), seen=f(one), n_options=4, batch=64, person=np.arange(n))
    net = -net_loss(networks(out, "together"), d)[:, 1:]; quiet = -net_loss(networks(out, "quiet"), d)[:, 1:]; lost = (win - loss)[:, :-1] < 0; stay = ch[:, 1:] == ch[:, :-1]; ok = {}
    say(f"{n} people, choices 2 to {T}; outcomes divided by {s:.1f}. Log-probability per choice: network of all tasks {net.mean():.4f}, without the loss tasks {quiet.mean():.4f}, NOVA {nova.mean():.4f}, win-stay/lose-shift {wsls.mean():.4f}, chance {-np.log(4):.4f}\n")
    for k in ["both samples"] + sorted(set(sample)):
        w = np.ones(n, bool) if k == "both samples" else sample == k; a, b, c, mc, m = h3(net[w], wsls[w], nova[w], lost[w]); lead = lambda q: (nova - net)[w][q[w]].mean(); z4, g4 = h4(net[w], quiet[w], lost[w])
        if k == "both samples": ok = {"H3a": a > Z95, "H3b": b < -Z95, "H3c": c > Z95, "H4": z4 > Z95}
        say(f"{k} ({w.sum()} people){'' if k == 'both samples' else ', described'}\n  H3a, better than win-stay/lose-shift: z = {a:.2f}\n  H3b, worse than NOVA: z = {b:.2f}\n  H3c, NOVA's lead is larger after a loss: {mc:+.4f} per choice, z = {c:.2f} ({m} people)\n       described, NOVA's lead per choice: after a loss {lead(lost):+.4f} (stayed {lead(lost & stay):+.4f}, left {lead(lost & ~stay):+.4f}), after the other outcomes {lead(~lost):+.4f}\n  H4, the loss tasks help after a loss: {g4:+.4f} per choice, z = {z4:.2f}")
    say("\nThe registered tests (both samples): " + ", ".join(f"{k} {'holds' if v else 'does not hold'}" for k, v in ok.items())); return ok

# ------------------------------------------------------------------ the rehearsal on made-up people
def rehearse():
    out = os.path.join(ROOT, "output", "p4", "score", "rehearsal"); shutil.rmtree(out, ignore_errors=True); os.makedirs(os.path.join(out, "weights")); t0 = time.time(); S_ = []; say = lambda s="": (S_.append(s), print(s, flush=True)); good = True
    def check(name, ok, detail): nonlocal good; good &= bool(ok); say(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    say(f"Paper 4: rehearsal of the registered scoring on made-up people, {time.strftime('%Y-%m-%d %H:%M')}. No person's data."); say("\nThe statistics"); rng = np.random.default_rng(97); n = 60; d = dict(person=np.repeat(np.arange(n), 5), score=np.ones((n * 5, 10)), n_options=2); skill = lambda: rng.normal(0, .02, (n, 1, 1)); lay = lambda p, sd=.3: (p + rng.normal(.5, sd, (n, 5, 10))).reshape(-1, 10)
    fa = np.mean([beats(lay(0), lay(skill()), d) > Z95 for _ in range(2000)]); check("z gives a false alarm about 5% of the time when nothing differs", .03 < fa < .075, f"{fa:.1%} of 2,000")
    def kept(i, part): own = np.random.default_rng([1, i]).gamma(4, 5, 60); return lower(part * own + np.random.default_rng([2, i]).normal(0, 3, 60), own, draws=1000, seed=i) > PART
    fa = np.mean([kept(i, PART) for i in range(1000)]); check("H1a gives a false alarm about 5% of the time when exactly 90% is kept", .03 < fa < .08, f"{fa:.1%} of 1,000"); pw = np.mean([kept(i, .97) for i in range(500)]); check("H1a sees 97%", pw > .8, f"{pw:.0%} of 500")
    pw = np.mean([beats(lay(.03), lay(skill()), d) > Z95 for _ in range(500)]); check("z sees a real difference", pw > .8, f"{pw:.0%} of 500"); one = np.ones(4); c = [closes(one, one - g, one - b, None) for g, b in ((.1, .4), (.2, .4), (.1, -.1))]; check("H6c counts a third of the distance", [x[1] for x in c] == [False, True, True], "a quarter: no; a half: yes; the rule is already better than the network: yes")
    say("\nThe networks, the rules and the standard models, few steps, on made-up people of every task"); mk = lambda t, n_, r: H.made_up(t, n_, np.random.default_rng([97, r, len(t)]), True)[0]; data = {t: (mk(t, 24, 0), mk(t, 12, 1)) for t in TASKS}; test = {t: mk(t, 24, 2) for t in TASKS}; steps = 150
    jobs = [(t, "ceiling", h, 0, steps, out) for t in TASKS for h in (16, 64)] + [(t, "standard", H.OF[t][-1] + ", six kinds", 0, 600, out) for t in TASKS]
    with mp.get_context("spawn").Pool(min(len(jobs), CORES), initializer=E.ready, initargs=(data,)) as P: list(P.imap_unordered(E.long_fit, jobs))
    freeze(out, out, data, 100, 100, 1, [0]); P = prints(out); check("every frozen file has its own fingerprint", len(set(P.values())) == len(P) > 25, f"{len(P)} files"); say("\nStep 1, the people of the training tasks\n"); ok1 = step_people(out, test, say); say("\nStep 2, the IGT\n")
    n, T = 120, 100; r = np.random.default_rng(5); ch = np.zeros((n, T), int); win, loss = np.zeros((n, T)), np.zeros((n, T)); nova, wsls = np.zeros((n, T)), np.zeros((n, T)); Q = np.zeros((n, 4)); a = np.arange(n)
    for t in range(T):          # players with a value and a pull to stay; "NOVA" is their own rule here, win-stay/lose-shift a crude one
        z = 2 * Q + (0 if t == 0 else 1.2 * (np.arange(4) == ch[:, t - 1:t])); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > r.random((n, 1))).argmax(1), 3); w = np.where(j < 2, 100., 50.); l = np.where(j == 0, 250. * (r.random(n) < .5), np.where(j == 1, 1250. * (r.random(n) < .1), np.where(j == 2, 50. * (r.random(n) < .5), 250. * (r.random(n) < .1)))); nova[:, t] = np.log(p[a, j]); s_ = np.where(ch[:, t - 1] == j, .6, .4 / 3) if t else np.full(n, .25); wsls[:, t] = np.log(s_); ch[:, t], win[:, t], loss[:, t] = j, w, l; Q[a, j] += .3 * ((w - l) / 200 - Q[a, j])
    ok2 = step_igt(out, (np.array(["one"] * 60 + ["two"] * 60), ch, win, loss, nova[:, 1:], wsls[:, 1:]), say); say(""); want = {"H1a", "H1b", "H2", "H6a", "H6b", "H6c", "H3a", "H3b", "H3c", "H4"}; check("every hypothesis gets an answer", set(ok1) | set(ok2) == want, ", ".join(sorted(set(ok1) | set(ok2)))); check("the made-up IGT players' own rule beats the network", ok2["H3b"], "H3b holds, as it must here")
    fake = np.random.default_rng(1).normal(size=(200, 99)) * .1; w = np.random.default_rng(2).random((200, 99)) < .15; z = h3(fake - .05 * w + np.random.default_rng(3).normal(0, .05, (200, 99)), fake - 1, fake, w)[2]; check("H3c sees a lead that is only after a loss", z > 5, f"z = {z:.1f}")
    st = np.random.default_rng(4).random((200, 99)) < .27; more = np.where(st, .27, -.27 ** 2 / .73) * w; z = h3(fake - more, fake - 1, fake, w)[2]; old = h3(fake - more, fake - 1, fake, w & st)[2]; check("H3c is not fooled by a lead that is won on the stays and lost on the leaves", abs(z) < 2.6 and old > 5, f"z = {z:.1f}; a test of the stays alone would say z = {old:.1f}")
    say(f"\n{(time.time() - t0) / 60:.0f} minutes. " + ("THE REHEARSAL PASSED. The answers above are about made-up people with badly trained models; they mean nothing" if good else "THE REHEARSAL FAILED")); return S_, good

def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; base = os.path.join(ROOT, "output", "p4"); old, out, res = os.path.join(base, "explore"), os.path.join(base, "frozen"), os.path.join(base, "score"); os.makedirs(res, exist_ok=True); setf = os.path.join(base, "registered.json"); S_ = []; say = lambda s="": (S_.append(s), print(s, flush=True))
    if what == "rehearse": s, ok = rehearse(); open(os.path.join(res, "rehearsal.txt"), "w").write("\n".join(s) + "\n"); sys.exit(not ok)
    if what not in ("freeze", "settings", "validation", "test", "igt"): sys.exit("Say rehearse, freeze, settings, validation, test or igt.")
    url = next((a for a in sys.argv[2:] if re.search(r"osf\.io/[a-z0-9]{5}", a.lower())), None)
    if what in ("test", "igt"):
        if "--registered" not in sys.argv or not url: sys.exit("Test people and the IGT are read only after the registration: add --registered https://osf.io/XXXXX")
        f = os.path.join(res, {"test": "1_test_people.txt", "igt": "2_igt.txt"}[what])
        if os.path.exists(f): sys.exit(f"{os.path.relpath(f, ROOT)} exists. Every step is scored once.")
        if what == "igt" and not os.path.exists(os.path.join(res, "1_test_people.txt")): sys.exit("The test people come first.")
    if what == "freeze" and os.path.exists(os.path.join(res, "1_test_people.txt")): sys.exit("The test people are scored. Nothing is trained again.")
    T = load("p4tasks", "93_p4_tasks.py")
    if what == "freeze": freeze(out, old, {t: (T.load(t, "train"), T.load(t, "validation")) for t in TASKS}); print("->", os.path.relpath(out, ROOT)); return
    if what == "settings": S = settings(out); json.dump(S, open(setf, "w"), indent=1); print(json.dumps({k: v for k, v in S.items() if k != "frozen files"}, indent=1)); print("->", os.path.relpath(setf, ROOT)); return
    S = json.load(open(setf)); now = prints(out); bad = [f for f, h in S["frozen files"].items() if now.get(f) != h]
    if bad: sys.exit(f"These frozen files are not the ones in registered.json: {', '.join(bad)}")
    say(f"Paper 4, {'the registered scoring, ' + url if what in ('test', 'igt') else 'VALIDATION people in the place of the test people: a test of the script, not a result'}, {time.strftime('%Y-%m-%d %H:%M')}\nFingerprint of all frozen files: {S['FINGERPRINT OF ALL FROZEN FILES']}\n")
    if what == "validation": step_people(out, {t: T.load(t, "validation") for t in TASKS}, say); f = os.path.join(res, "0_validation.txt")
    elif what == "test": step_people(out, {t: T.load(t, "test", allow_test=True) for t in TASKS}, say)
    else: step_igt(out, igt_people(os.path.join(ROOT, "data-raw", "p4_igt.csv")), say)
    open(f, "w").write("\n".join(S_) + "\n"); print("->", os.path.relpath(f, ROOT))
if __name__ == "__main__": main()
