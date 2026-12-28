#!/usr/bin/env python3
"""Paper 4: was the test between one network for all games and a network for each game fair? Written December 27, 2026, after job 12 and before the registration.

In job 12 the network of one game was trained for 3,000 steps on that game. The network of all games got 6,000 steps, but it takes the six games in turn, so only 1,000 steps for each. It also has to
hold six games with the same number of units. It came out 2% to 12% behind (H1a would fail in five of six games). Before that is read as "people use different rules in different games", the network of
all games must get the same practice. This also settles two values that the plan still calls proposed: the number of steps, and whether a price below 0.0003 is needed (the rule chose the lowest price
of the list, so the best one may lie lower).
  all, 3,000 each     one network for all games, 18,000 steps, prices 0.0003 and 0.0001, three starts
  all, wide           the same with more room: 6 numbers for each option instead of 4, 3 for the task instead of 2, and hidden layers of 16 instead of 8; price 0.0003, two starts
  own, 9,000          a network for each game, three times as long, price 0.0003, two starts: were 3,000 steps enough?
  own, lower price    a network for each game, 3,000 steps, price 0.0001, two starts
Training people to fit, validation people to judge; test people are not read. Job 12's networks and models stand beside them.
What follows from it, set before the run:
  - if longer training moves the validation loss of the network of all games by more than 0.002 nats per choice on average, the registered networks get the longer training
  - if own networks gain more than 0.002 from 9,000 steps, they get 9,000 (and the network of all games as many for each game)
  - if the lower price predicts better by more than 2% of what can be predicted, 0.0001 joins the list of prices
  - H1a is then written with the numbers of the fair comparison

  ~/.venvs/p4/bin/python scripts/108_p4_fair_training.py          # some hours; if it stops, run it again: finished networks are kept
Writes output/p4/fair/. Needs scripts 80, 93, 95 and 97, and the weights of job 12.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "output", "p4", "fair"); OLD = os.path.join(ROOT, "output", "p4", "explore"); CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); QUICK = float(os.environ.get("P4_STEPS_SHARE", 1))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
S7 = load("p4score", "97_p4_score.py"); E, M, H, N = S7.E, S7.M, S7.H, S7.N; TASKS = E.TASKS; WIDE = dict(D=6, E=3, hidden=16)
KINDS = {"all, 3,000 each": ("together", 18000, 3e-4, (0, 1, 2), {}), "all, 3,000 each, price 0.0001": ("together", 18000, 1e-4, (0, 1, 2), {}), "all, wide": ("together", 18000, 3e-4, (0, 1), WIDE), "own, 9,000": ("own", 9000, 3e-4, (0, 1), {}), "own, price 0.0001": ("own", 3000, 1e-4, (0, 1), {})}
def path(kind, task, start): return os.path.join(OUT, "weights", f"{kind}_{task}_{start}".replace(" ", "-").replace(",", "") + ".pkl")
def job(a):
    kind, task, start = a; f = path(kind, task, start); t0 = time.time()
    if os.path.exists(f): return a, 0.
    who, steps, price, _, more = KINDS[kind]; steps = max(20, int(steps * QUICK)); own = list(TASKS) if who == "together" else [task]; p, _ = N.train([E.slim(E.F[t][0]) for t in own], [E.slim(E.F[t][1]) for t in own], price, seed=start, steps=steps, warmup=steps // 4, every=steps, **more)
    r = {t: E.net_losses(p, E.F[t][1])[0] for t in own}; E.jax.clear_caches(); pickle.dump(dict(p=E.host(p), L=r), open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); return a, (time.time() - t0) / 60
def main():
    os.makedirs(os.path.join(OUT, "weights"), exist_ok=True); T = load("p4tasks", "93_p4_tasks.py"); data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in TASKS}; t0 = time.time(); slow = ("four-losses", "restless", "bahrami", "horizon", "fan", "two-armed")
    jobs = [(k, "together", s) for k in ("all, wide", "all, 3,000 each", "all, 3,000 each, price 0.0001") for s in KINDS[k][3]] + [(k, t, s) for t in slow for k in ("own, 9,000", "own, price 0.0001") for s in KINDS[k][3]]; print(f"{len(jobs)} networks on {CORES} cores", flush=True)
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=E.ready, initargs=(data,)) as P:
        for i, (a, m) in enumerate(P.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {a[0]}, {a[1]}, start {a[2]}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4: was the test between one network for all games and one for each game fair? {'QUICK TEST, not a result. ' if QUICK < 1 else ''}{time.strftime('%Y-%m-%d %H:%M')}. Judged on validation people; test people were not read.\nLoss of a choice: the average over the starts, as in the registered scoring.\n")
    old = lambda t, who, b: np.mean([S7.get(S7.weights(OLD, who, "network", b, s))["of"][t]["L"].astype(float) for s in E.STARTS if os.path.exists(S7.weights(OLD, who, "network", b, s))], 0); new = lambda t, k: np.mean([pickle.load(open(path(k, "together" if KINDS[k][0] == "together" else t, s), "rb"))["L"][t].astype(float) for s in KINDS[k][3]], 0); base = 3e-4 if os.path.exists(S7.weights(OLD, "together", "network", 3e-4, 0)) else min(b for b in E.BETAS if os.path.exists(S7.weights(OLD, "together", "network", b, 0)))
    L = {t: {"own, job 12": old(t, t, base), **{k: new(t, k) for k in KINDS if KINDS[k][0] == "own"}, "all, job 12": old(t, "together", base), **{k: new(t, k) for k in KINDS if KINDS[k][0] == "together"}} for t in TASKS}; names = list(L[TASKS[0]]); ch = {t: np.log(data[t][1]["n_options"]) * data[t][1]["score"].sum() for t in TASKS}; n = {t: data[t][1]["score"].sum() for t in TASKS}
    std = {t: M.losses(H.MODELS[H.OF[t][-1] + ", six kinds"][0], S7.best_start(OLD, t, "standard", H.OF[t][-1] + ", six kinds"), data[t][1]).astype(float) for t in TASKS}; ceil = {t: min((M.losses(M.gru_run, S7.best_start(OLD, t, "ceiling", h), data[t][1]).astype(float) for h in (16, 64)), key=lambda l: l.sum()) for t in TASKS}; top = {t: min([l.sum() for l in L[t].values()] + [ceil[t].sum(), std[t].sum()]) for t in TASKS}; w = lambda x: f"{x:>12s}"
    say(f"Loss per choice\n  {'':34s}" + "".join(w(t) for t in TASKS) + w("average")); [say(f"  {k:34s}" + "".join(w(f"{L[t][k].sum() / n[t]:.4f}") for t in TASKS) + w(f"{np.mean([L[t][k].sum() / n[t] for t in TASKS]):.4f}")) for k in names]; say(f"  {'standard model, six kinds':34s}" + "".join(w(f"{std[t].sum() / n[t]:.4f}") for t in TASKS)); say(f"  {'ceiling':34s}" + "".join(w(f"{ceil[t].sum() / n[t]:.4f}") for t in TASKS))
    say(f"\nShare of what the best model here predicts above chance\n  {'':34s}" + "".join(w(t) for t in TASKS) + w("average")); [say(f"  {k:34s}" + "".join(w(f"{(ch[t] - L[t][k].sum()) / (ch[t] - top[t]):.1%}") for t in TASKS) + w(f"{np.mean([(ch[t] - L[t][k].sum()) / (ch[t] - top[t]) for t in TASKS]):.1%}")) for k in names]
    say("\nThe network of all games against the game's own: nats per choice (lower limit; H1a asked for more than -0.0100), and the share of the own network's prediction that it keeps (lower limit)")
    for own, al in (("own, job 12", "all, job 12"), ("own, job 12", "all, 3,000 each"), ("own, job 12", "all, wide"), ("own, 9,000", "all, 3,000 each"), ("own, 9,000", "all, wide")):
        say(f"  {al} against {own}")
        for t in TASKS: d = data[t][1]; a, lo = S7.h1a(L[t][own], L[t][al], d); s, sl = S7.keeps(L[t][al], L[t][own], d); say(f"    {t:13s}{a:+.4f} ({lo:+.4f}){s:9.1%} ({sl:.1%});  own is better with z = {S7.beats(L[t][al], L[t][own], d):.1f};  all against the standard model with six kinds: z = {S7.beats(std[t], L[t][al], d):.1f}")
    say("\nThe game's own network against the standard model with six kinds: z (nats per choice)"); [say(f"  {k:34s}" + "".join(w(f"{S7.beats(std[t], L[t][k], data[t][1]):.1f} ({(std[t].sum() - L[t][k].sum()) / n[t]:+.3f})").rjust(16) for t in TASKS)) for k in ("own, job 12", "own, 9,000")]
    m = lambda k: np.mean([L[t][k].sum() / n[t] for t in TASKS]); share = lambda k: np.mean([(ch[t] - L[t][k].sum()) / (ch[t] - top[t]) for t in TASKS]); say("\nThe rules set before the run"); g = m("all, job 12") - m("all, 3,000 each"); say(f"  Longer training for the network of all games: {g:+.4f} nats per choice better -> {'the registered networks get the longer training' if g > .002 else 'the training of job 12 stays'}"); g = m("own, job 12") - m("own, 9,000"); say(f"  Own networks with 9,000 steps: {g:+.4f} better -> {'they get 9,000' if g > .002 else '3,000 steps are enough'}"); g = max(share("own, price 0.0001") - share("own, job 12"), share("all, 3,000 each, price 0.0001") - share("all, 3,000 each")); say(f"  Price 0.0001: {g:+.1%} of what can be predicted -> {'it joins the list' if g > .02 else 'the list of prices stays'}"); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(S) + "\n"); print("-> output/p4/fair/summary.txt")
if __name__ == "__main__": main()
