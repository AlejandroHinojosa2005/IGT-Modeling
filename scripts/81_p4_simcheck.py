#!/usr/bin/env python3
"""Paper 4: does the network find the right rule? A check on simulated players, at the size of the real data sets. Written December 22, 2026.

No person's choice is read here. Simulated players, whose rule we know, play the training tasks of paper 4. The network of script 80 is trained
on their choices, and we look at what it says they do. The registration reads the network only for data sets that pass this check.

The players (the twelve styles of script 78, at the group's average settings; script 78 says what each does), and four controls. Five styles were set by
guess for the IGT and choose almost by chance in these tasks, so there would be nothing to find. Here value counts more: two times for the averager,
three for extremes, five for the scientist and the rememberer. The reactor stays after 80% of wins and leaves after 70% of losses; 'no learning' repeats itself more
  random                 picks by chance. Nothing should open
  planner                (Horizon task only) a scientist that explores more when more choices are left. The input 'choices left' should open
  loss attender          (Two-armed task only) an averager that is lifted by a loss for some trials: all its choices follow the values more closely
                         (plan: loss attention). One global variable, fed by losses, should open
  averagers who differ   averagers with settings that differ from player to player. What do differences between people look like in a network
                         that knows only one rule? (described; no pass or fail)
The tasks (sizes: 60% of the people for training, 20% for validation)
  Bahrami      4 options, payoffs drift, 150 trials, no losses; 579 + 193 people, three payoff schedules
  Restless     the same, 200 trials, one schedule; 142 + 47 people (Witte et al.: 236 people passed their checks in session 1)
  Two-armed    2 options, 30 games of 10, wins and losses, each arm steady or drifting; 142 + 47 people
  Horizon      2 options, 80 games: 4 forced picks, then 1 or 6 free ones; the player knows how many; 142 + 47 people
  Together     one network trained on all four tasks
The payoffs are made here after the papers' descriptions. They are not the real schedules.
Each network is also scored, without more training, on the tasks it never saw, and on the same players in the Iowa Gambling Task.

The rule, set before the full run. Four prices beta x two starts. The price: the largest beta that keeps 98% of what the best one can predict (both
starts together). It was 95% first; in a trial run with the loss attender, 95% chose a price at which the network predicted well but hid the effect of
losses in the value. 'Open' means more than 0.1 nats per trial go through. At that price, a style passes if, in both starts,
  1  the network finds at least 90% of what can be predicted: (chance - network) / (chance - the players' own rule), on validation players
  2  nothing is invented: no more option variables open than the rule has, no global variable unless the rule has one, and no input that cannot matter
     (losses where there are none; choices left, except for the planner)
  3  for two controls, the thing we put in is found: 'choices left' for the planner, a global variable for the loss attender
Styles whose own rule predicts less than 0.01 nats per choice are not judged. A data set passes if the random players open nothing and at least 80% of
the judged players pass.

  ~/.venvs/p4/bin/python scripts/81_p4_simcheck.py quick     # a test: 3 players, 1 price, 1 start, few steps; saved apart
  ~/.venvs/p4/bin/python scripts/81_p4_simcheck.py           # the full check, overnight. If it stops, run it again: finished networks are kept
Writes output/p4/simcheck/: summary.txt, networks.csv, and the weights in weights/. Needs jax and numpy, scripts 78 and 80, and a C compiler for one check.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"                          # one core for each network
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, hashlib, importlib.util, json, multiprocessing as mp, time, zlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
C78 = load("carnival3", "78_carnival3.py")
SEED = 20261222; BETAS = [3e-4, 1e-3, 3e-3, 1e-2]; STARTS = [0, 1]; STEPS = 3000; OPEN = .1
# most option variables and global variables that the rule has
LIMIT = {"averager": (1, 0), "win counter": (2, 0), "NOVA": (3, 0), "NOVA + habit": (4, 0), "loss reactor": (4, 0), "explorer": (2, 0), "forgetter": (2, 0), "reactor": (1, 0), "scientist": (2, 1),
         "rememberer": (4, 0), "extremes": (3, 0), "no learning": (1, 0), "random": (0, 0), "planner": (2, 2), "loss attender": (1, 1), "averagers who differ": (4, 2)}
PLAYERS = list(LIMIT); ONLY = {"planner": "Horizon", "loss attender": "Two-armed"}; TASKS = ["Bahrami", "Restless", "Two-armed", "Horizon"]; SETS = TASKS + ["Together"]
SIZE = {"Bahrami": (579, 193), "Restless": (142, 47), "Two-armed": (142, 47), "Horizon": (142, 47), "IGT": (0, 193)}
IN = ["chosen", "gain", "loss", "left", "h1", "h2", "h3", "h4", "g1", "g2"]; GIN = ["gain", "loss", "left", "h1", "h2", "h3", "h4", "g1", "g2"]

# ------------------------------------------------------------------ the tasks. One row is one game. Outcomes in the players' unit (100 points of a bandit = 2)
def task(name, people, rng):
    """x: outcomes (rows x trials x options); deck: 1 = x holds each option's own cards in order; forced: option or -1; left: choices left after the trial; on: 1 = a real trial."""
    per = {"Two-armed": 30, "Horizon": 80}.get(name, 1); n = people * per; T = {"Bahrami": 150, "Restless": 200, "IGT": 100}.get(name, 10); K = 2 if per > 1 else 4; forced = np.full((n, T), -1); left = np.zeros((n, T)); on = np.ones((n, T))
    if name in ("Bahrami", "Restless"): S = np.stack([C78.drifting(T, np.random.default_rng([SEED, T, i]))["cards"] for i in range(3 if name == "Bahrami" else 1)]); x = S[np.arange(n) % len(S)]
    elif name == "IGT": x = np.stack([C78.decks(C78.IGT, T, rng)["cards"] for _ in range(n)])
    elif name == "Two-armed":
        move = rng.integers(0, 2, (n, 1, 2)); m = rng.normal(0, 10, (n, 1, 2)) + np.cumsum(rng.normal(0, 4, (n, T, 2)) * move, 1); x = np.round(np.clip(m + rng.normal(0, 3, (n, T, 2)), -40, 40)) / 20
    else:
        base = rng.choice([40, 60], n); other = base + rng.choice([4, 8, 12, 20, 30], n) * rng.choice([-1, 1], n); m = np.stack([base, other], 1); flip = rng.random(n) < .5; m[flip] = m[flip][:, ::-1]
        x = np.round(np.clip(m[:, None] + rng.normal(0, 8, (n, T, 2)), 1, 100)) / 50; long_ = np.tile(np.arange(per) % 2, people); first = rng.integers(0, 2, n); ones = rng.choice([1, 2], n)      # one option shown once or twice, the other the rest
        order = rng.permuted(np.tile(np.arange(4), (n, 1)), axis=1); forced[:, :4] = np.where(order < ones[:, None], first[:, None], 1 - first[:, None]); free = np.where(long_, 6, 1); left = np.clip(free[:, None] - np.maximum(np.arange(T) - 3, 0), 0, 6); on = (np.arange(T) < 4 + free[:, None]) * 1.
    return dict(name=name, per=per, n=n, T=T, K=K, x=x, deck=name == "IGT", forced=forced, left=left, on=on)

# ------------------------------------------------------------------ the players: the styles of script 78, for any number of options, many players at once
def sg(v): return np.where(v > 1e-6, 1., np.where(v < -1e-6, -1., 0.))
def bend(v, a): return sg(v) * np.maximum(np.abs(v), 1e-6) ** a
def settings(base, z):
    """Natural settings, one row for each z (the group's average is z = 0), with the changes named at the top."""
    r = C78.SN.index(base); p = C78.natural(r, z); names = [q[0] for q in C78.STYLES[r][2]]
    more = {"averager": 2, "extremes": 3, "scientist": 5, "rememberer": 5}.get(base)
    if more: i = names.index("c"); p[:, i] = np.log(more * (3 ** p[:, i] - 1) + 1) / np.log(3)
    if base == "reactor": p[:] = [.8, .7]
    if base == "no learning": p[:, 1:] = [1, 0, 0, 0]
    return names, p
def play(style, w, rng, given=None):
    """Returns choices, outcomes and the log-probability of each choice under the player's own rule. given = (choices, outcomes) scores those instead."""
    n, T, K = w["n"], w["T"], w["K"]; base = {"planner": "scientist", "averagers who differ": "averager", "loss attender": "averager"}.get(style, style); g = {}
    if style != "random": k = len(C78.MU[C78.SN.index(base)]); z = np.repeat(rng.standard_normal((n // w["per"], k)), w["per"], 0) if style == "averagers who differ" else np.zeros((n, k)); names, q = settings(base, z); g = dict(zip(names, q.T[..., None]))
    Z = lambda v=0.: np.zeros((n, K)) + v; C = 3 ** g.get("c", g.get("beta", 0)) - 1; Ev, EF, PS, PW, PL, N, Q, m, worst, best = Z(g["Q0"] if base.startswith("NOVA") else 0), Z(), Z(), Z(), Z(), Z(), Z(), Z(g.get("Q0", 0)), Z(), Z(); v = Z(1.); Ex = Z(g["phi"] if base == "explorer" else 0)
    ch, xo, lp, U = np.zeros((n, T), int), np.zeros((n, T)), np.zeros((n, T)), np.zeros((n, T)); a = np.arange(n); taken = np.zeros((n, K), int); keep = 3 ** -g.get("Kprime", 0); lift = np.zeros((n, 1))
    for t in range(T):
        if style == "loss attender": V = C * (.5 + 4 * lift) * Q
        elif base == "averager": V = C * Q
        elif base == "extremes": V = C * (Q + g["wWorst"] * worst + g["wBest"] * best)
        elif base == "win counter": V = EF * g["betaF"] + PS * g["betaP"]
        elif base in ("NOVA", "NOVA + habit"): V = Ev + EF * g["betaF"] + PS * g["betaP"] + N * g.get("betaH", 0) / 100
        elif base == "loss reactor": V = Ev + EF * g["betaF"] + PW * g["betaPw"] + PL * g["betaPl"]
        elif base in ("explorer", "forgetter"): V = C * (Q + Ex)
        elif style == "planner": h = (w["left"][:, t - 1:t] if t else w["left"][:, :1]) / 6; V = C * (1.2 - h) * m + (g["bU"] + 2 * h) * np.sqrt(v)                         # one choice left: value; many: the unknown
        elif base == "scientist": V = C * m + g["bU"] * np.sqrt(v) + g["bT"] * m / np.sqrt(v.sum(1, keepdims=True))
        elif base == "rememberer":
            f = (t - np.arange(t)[None] + 0.) ** -g["d"]; w0 = (t + 1.) ** -g["d"]; hit = ch[:, :t, None] == np.arange(K); V = C * (w0 * g["Q0"] + ((f * U[:, :t])[..., None] * hit).sum(1)) / (w0 + (f[..., None] * hit).sum(1))
        elif base == "no learning": V = PS * g["betaP"]
        elif base == "reactor":
            if t == 0: V = Z()
            else: stay = np.where(xo[:, t-1:t] >= -1e-6, g["stay_win"], 1 - g["leave_loss"]); V = np.log(np.where(np.arange(K) == ch[:, t-1:t], stay, (1 - stay) / (K - 1)))
        else: V = Z()
        p = np.exp(V - V.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = given[0][:, t] if given else np.where(w["forced"][:, t] >= 0, w["forced"][:, t], np.minimum((rng.random((n, 1)) > np.cumsum(p, 1)).sum(1), K - 1)); lp[:, t] = np.log(p[a, j])
        o = given[1][:, t] if given else w["x"][a, taken[a, j] if w["deck"] else t, j]; taken[a, j] += 1; ch[:, t], xo[:, t] = j, o; o = o[:, None]; me = np.arange(K) == j[:, None]; s = sg(o); win = s >= 0; u = bend(o, g["alpha"]) * np.where(s < 0, g.get("lambda", 1), 1) if "alpha" in g else 0 * o; U[:, t] = u[:, 0]
        if "Arew" in g:
            A, B = np.where(win, g["Arew"], g["Apun"]), np.where(win, g["Apun"], g["Arew"]); EF = np.where(me, EF + A * (s - EF), EF + B * (-s / (K - 1) - EF))
            if "alpha" in g: Ev = np.where(me, Ev + A * (u - Ev), Ev * g.get("D", 1))
        lift = np.where(s < 0, 1, .7 * lift)
        PS = np.where(me, keep, PS * keep); PW = np.where(me, keep * win, PW * keep); PL = np.where(me, keep * ~win, PL * keep); N = N + me
        if base in ("explorer", "forgetter"): dl, ae = (g["Delta"], g["aE"]) if base == "explorer" else (1 - g["lambda"], 1 - g["lambda"]); Q = Q * dl + me * bend(o, g["theta"]); Ex = np.where(me, 0, Ex + ae * (g["phi"] - Ex))
        if base in ("averager", "extremes"): worst, best = worst * g.get("fade", 0), best * g.get("fade", 0); Q = Q + me * g["A"] * (u - Q); worst = np.where(me, np.minimum(worst, u), worst); best = np.where(me, np.maximum(best, u), best)
        if base == "scientist": k = me * v / (v + g["s2"]); m = m + k * (u - m); v = v * (1 - k) + g["q"]
    return ch, xo, lp
def data(style, name, part):
    """The network's view of one group of players (part 0: training, 1: validation), and the loss of the players' own rule."""
    rng = np.random.default_rng([SEED, part, zlib.crc32(style.encode()), zlib.crc32(name.encode())]); w = task(name, SIZE[name][part], rng); ch, x, lp = play(style, w, rng); x = x / 2; score = w["on"] * (w["forced"] < 0); reset = np.zeros((w["n"], w["T"])); reset[:, 0] = 1; f = lambda v: np.asarray(v, np.float32)
    return dict(choice=ch.astype(np.int32), gain=f(np.maximum(x, 0) * w["on"]), loss=f(np.maximum(-x, 0) * w["on"]), left=f(w["left"] / 6), reset=f(reset), score=f(score), seen=f(w["on"]), n_options=w["K"], batch=64 if w["per"] == 1 else 960), float(-(lp * score).sum() / score.sum())
def check_players():
    """The players here and in script 78 must give the same log-probability to the same choices (4 options, all twelve styles)."""
    worst = 0.
    for r, style in enumerate(C78.SN):
        for name in ("Bahrami", "IGT"):
            rng = np.random.default_rng([5, r]); w = task(name, 6, rng); ch, x, _ = play(style, w, rng); x = x.astype(np.float32); lp = play(style, w, rng, (ch, x))[2]; c = C78.canon(r, settings(style, np.zeros((1, len(C78.MU[r]))))[1])
            for i in range(6): worst = max(worst, abs(lp[i].sum() - C78.loglik(r, c, x[i], ch[i], np.zeros(w["T"], int), [w["T"]])[0, 0]))
    return worst

# ------------------------------------------------------------------ one network
_N = None
def net():
    global _N
    if _N is None: _N = load("p4_network", "80_p4_network.py")
    return _N
def one(job):
    style, where, beta, start, steps, out = job; t0 = time.time(); name = f"{style}|{where}|{beta:g}|{start}"; f = os.path.join(out, "weights", name.replace("|", "_").replace(" ", "-") + ".npz"); r = f[:-3] + "json"
    if os.path.exists(r): return json.load(open(r))
    N = net(); own = TASKS if where == "Together" else [where]; tr = [data(style, t, 0)[0] for t in own]; va = {t: data(style, t, 1) for t in own}
    p, hist = N.train(tr, [va[t][0] for t in own], beta, seed=start, steps=steps * (2 if where == "Together" else 1), warmup=steps // 4, every=steps // 2)
    for t in TASKS + ["IGT"]:
        if t not in va and style not in ONLY: va[t] = data(style, t, 1)
    ok = {t: [np.log(d["n_options"]), truth, N.loss_of(p, d)] for t, (d, truth) in va.items()}; I = [np.mean([N.information(p, va[t][0])[k] for t in own], 0) for k in range(4)]                  # chance, own rule, network
    res = dict(player=style, trained_on=where, beta=beta, start=start, loss=ok, before=hist[-2][2] if len(hist) > 1 else None, h=I[0].tolist(), g=I[1].tolist(), into_h=I[2].tolist(), into_g=I[3].tolist(), minutes=(time.time() - t0) / 60)
    import jax; np.savez(f, **{jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_flatten_with_path(p)[0]}); open(r + ".tmp", "w").write(json.dumps(res)); os.replace(r + ".tmp", r); return res

# ------------------------------------------------------------------ the summary
def share(l): return (l[0] - l[2]) / (l[0] - l[1]) if l[0] - l[1] > 1e-9 else np.nan
def reading(q):
    """What one network says: open option variables, open global variables, open inputs, and what was invented."""
    h = [i for i in range(4) if q["h"][i] > OPEN]; g = [i for i in range(2) if q["g"][i] > OPEN]; into = sorted({IN[k] for i in h for k in range(10) if q["into_h"][i][k] > OPEN} | {GIN[k] for i in g for k in range(9) if q["into_g"][i][k] > OPEN}, key=IN.index); lh, lg = LIMIT[q["player"]]; bad = []
    if len(h) > lh: bad.append(f"{len(h)} option variables (rule: {lh})")
    if len(g) > lg: bad.append(f"{len(g)} global variables (rule: {lg})")
    if "loss" in into and q["trained_on"] in ("Bahrami", "Restless", "Horizon"): bad.append("losses")
    if "left" in into and q["player"] != "planner": bad.append("choices left")
    if q["player"] == "planner" and "left" not in into: bad.append("MISSED: choices left")
    if q["player"] == "loss attender" and not g: bad.append("MISSED: the global variable")
    return len(h), len(g), [i for i in into if i in IN[:4]], bad
def gain(q): own = TASKS if q["trained_on"] == "Together" else [q["trained_on"]]; return np.mean([q["loss"][t][0] - q["loss"][t][2] for t in own]), np.mean([q["loss"][t][0] - q["loss"][t][1] for t in own])
def summary(R, betas, starts, note):
    S = [note, ""]; verdict = {}; best = {}
    for where in [s for s in SETS if any(q["trained_on"] == s for q in R)]:
        S += [f"=== {where}", f"{'player':22s}{'can be':>9s}{'price':>8s}{'found, %':>11s}{'variables':>11s}{'global':>8s}  inputs that open"]; S.append(f"{'':22s}{'predicted':>9s}{'':>8s}{'by start':>11s}{'(rule)':>11s}"); passed = []; judged = []; rnd = None
        for style in PLAYERS:
            M = {b: [q for q in R if q["player"] == style and q["trained_on"] == where and q["beta"] == b] for b in betas}; M = {b: v for b, v in M.items() if len(v) == len(starts)}
            if not M: continue
            G = {b: np.mean([gain(q)[0] for q in v]) for b, v in M.items()}; top = max(G.values()); b = max(b for b in G if G[b] >= .98 * top) if top > .001 else max(G); qs = M[b]; best[style, where] = qs; can = gain(qs[0])[1]; sh = [100 * gain(q)[0] / can if can > 1e-9 else np.nan for q in qs]; rd = [reading(q) for q in qs]; bad = sorted({x for r in rd for x in r[3]})
            if style == "random": ok = not any(r[0] + r[1] for r in rd); rnd = ok; tag = "PASS" if ok else "FAIL"
            elif style == "averagers who differ": tag = "described"
            elif can < .01: tag = "too little to predict: not judged"
            else: ok = min(sh) >= 90 and not bad; judged.append(ok); tag = "PASS" if ok else "FAIL"
            S.append(f"{style:22s}{can:9.3f}{b:8g}{('-' if style == 'random' else ' '.join(f'{x:.0f}' for x in sh)):>11s}{'/'.join(str(r[0]) for r in rd) + f' ({LIMIT[style][0]})':>11s}{'/'.join(str(r[1]) for r in rd):>8s}  {' | '.join(', '.join(r[2]) or 'none' for r in rd)}  {tag}" + (f": {'; '.join(bad)}" if bad and tag != "described" else ""))
        done = rnd is not None and len(judged) >= 5; ok = bool(rnd) and np.mean(judged) >= .8 if done else None; verdict[where] = ok; S += [f"{where}: {sum(judged)} of {len(judged)} judged players pass; random players open {'nothing' if rnd else 'something' if rnd is not None else '(not run)'}. " + ("not enough players to judge" if ok is None else "THE DATA SET PASSES" if ok else "THE DATA SET DOES NOT PASS"), ""]
    S += ["=== The same players in a task the network never saw (% of what can be predicted; average of the starts at the chosen price)", f"{'player':22s}{'trained on':12s}" + "".join(f"{t:>11s}" for t in TASKS + ["IGT"])]
    def cell(qs, where, t):
        l = qs[0]["loss"][t]; star = "*" if t == where or (where == "Together" and t != "IGT") else " "
        return (f"{100 * np.mean([share(q['loss'][t]) for q in qs]):.0f}" if l[0] - l[1] >= .01 else ".") + star
    for (style, where), qs in best.items():
        if style != "random" and style not in ONLY: S.append(f"{style:22s}{where:12s}" + "".join(f"{cell(qs, where, t):>11s}" for t in TASKS + ["IGT"]))
    S += ["* trained on this task. '.': too little to predict (less than 0.01 nats per choice). Below 0: worse than chance."]
    return "\n".join(S), verdict
def main():
    quick = "quick" in sys.argv[1:]; out = os.path.join(ROOT, "output", "p4", "simcheck_quick" if quick else "simcheck"); os.makedirs(os.path.join(out, "weights"), exist_ok=True); cores = max(1, (os.cpu_count() or 2) - 2) if (os.cpu_count() or 2) > 3 else os.cpu_count(); t0 = time.time()
    w = check_players(); print(f"The players here and in script 78 agree: largest difference {w:.1e} in log-probability", flush=True)
    if w > .01: sys.exit("They do not agree. Nothing was run.")
    tag = " ".join(hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:12] for f in ("78_carnival3.py", "80_p4_network.py", "81_p4_simcheck.py")); seen = os.path.join(out, "scripts.txt")
    if os.path.exists(seen) and open(seen).read().strip() != tag: sys.exit(f"The scripts have changed since the networks in {os.path.relpath(out, ROOT)} were trained. Rename that folder, then run this again.")
    open(seen, "w").write(tag + "\n")
    betas, starts, steps = ([3e-3], [0], 600) if quick else (BETAS, STARTS, STEPS); who = ["averager", "random", "planner"] if quick else PLAYERS
    jobs = [(s, where, b, st, steps, out) for st in starts for b in betas for where in reversed(SETS) for s in who if ONLY.get(s, where) == where]; R = []; print(f"{len(jobs)} networks on {cores} cores", flush=True)
    with mp.get_context("spawn").Pool(cores, maxtasksperchild=4) as P:
        for i, q in enumerate(P.imap_unordered(one, jobs), 1):
            R.append(q); el = (time.time() - t0) / 60
            if i % (1 if quick else 10) == 0 or i == len(jobs): print(f"  {i}/{len(jobs)} networks, {el:.0f} minutes, about {el / i * (len(jobs) - i):.0f} left; last: {q['player']}, {q['trained_on']}, price {q['beta']:g}: " + (f"{100 * gain(q)[0] / gain(q)[1]:.0f}% found" if gain(q)[1] > .001 else "nothing to find"), flush=True)
    note = f"Paper 4, the check on simulated players ({'QUICK TEST, not a result' if quick else 'full run'}), {time.strftime('%Y-%m-%d %H:%M')}. {len(jobs)} networks, {steps} steps each (twice that for Together), {(time.time() - t0) / 3600:.1f} hours.\nThe players here and in script 78 differ by at most {w:.1e} in log-probability. The rules for passing are at the top of scripts/81_p4_simcheck.py."
    s, v = summary(R, betas, starts, note); open(os.path.join(out, "summary.txt"), "w").write(s + "\n"); print("\n" + s)
    with open(os.path.join(out, "networks.csv"), "w", newline="") as h:
        c = csv.writer(h); c.writerow(["player", "trained_on", "beta", "start", "minutes"] + [f"{t}_{k}" for t in TASKS + ["IGT"] for k in ("chance", "own_rule", "network")] + [f"info_h{i+1}" for i in range(4)] + ["info_g1", "info_g2"])
        for q in sorted(R, key=lambda q: (SETS.index(q["trained_on"]), PLAYERS.index(q["player"]), q["beta"], q["start"])): c.writerow([q["player"], q["trained_on"], q["beta"], q["start"], round(q["minutes"], 2)] + [round(x, 5) if x is not None else "" for t in TASKS + ["IGT"] for x in q["loss"].get(t, [None] * 3)] + [round(x, 4) for x in q["h"] + q["g"]])
if __name__ == "__main__": main()
