#!/usr/bin/env python3
"""Paper 4: is there one rule for all games? Written December 27, 2026, after job 12 and before the registration.

Job 12 searched a smallest rule for each game on its own. The six rules look alike (all six have the bend, five of six the speeds and the gears), but they are six lists. Here the search is made once,
for all six games together: every game keeps its own numbers, the parts are the same. It starts with four copies and all parts, takes away the part that is missed least on average over the games, fits
again, and goes on until no part is left. The common rule is the last one on this way that keeps 99.5% of what the best one on the way predicts, on average over the games (job 12's bar).
The parts are script 95's, without "told" (only the horizon game tells the player how many choices are left), and with one more, "route" (script 104): when you leave an option, a pull to where you went the
last times you left it. A route needs more than two options, so in the games with two options this part does nothing.
Fixed before the run:
  - the bar for each game in the registration (H6a) is the lower limit of the share found here, less two points, rounded down to a whole percent
  - a part of the common rule counts as present in a game if taking it away costs z > 1.645 and at least a quarter of a percent of what can be predicted there; otherwise the game does without it
  - the common rule is called one rule for all games only if, on average, it is no more than one point behind the rules that were made for each game alone
Training people to fit, validation people to judge, so the numbers are a little too good; test people are not read.

  ~/.venvs/p4/bin/python scripts/109_p4_one_rule.py check      # made-up players only: does the search find parts that are needed in some games, and nothing where nothing is?
  ~/.venvs/p4/bin/python scripts/109_p4_one_rule.py            # the six games, about an hour on 16 cores; if it stops, run it again: finished rounds are kept
Writes output/p4/one_rule/check.txt and summary.txt. Needs scripts 86, 91, 93, 94, 95 and 104, and the weights of job 12.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "output", "p4", "one_rule"); OLD = os.path.join(ROOT, "output", "p4", "explore", "weights"); CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2)))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
E = load("p4explore", "95_p4_explore.py"); R = load("p4routes", "104_p4_routes.py"); M, H = E.M, E.H; F = {}; SHARED = tuple(os.environ["P4_PARTS"].split(",")) if "P4_PARTS" in os.environ else tuple(p for p in E.PARTS if p != "told") + ("route",)          # P4_PARTS: for tests of this script only
def with_parts(p, names, K): p = E.with_parts(p, [n for n in names if n != "route"], K); return {**p, "route": R.NEW["route"](K)} if "route" in names and K > 2 and "route" not in p else p
def without(p, name): return {k: v for k, v in p.items() if k != "route"} if name == "route" else E.without(p, name)
def run(p, d, K): return R.run(p, d, K) if "route" in p else E.run(p, d, K)
def ready(data): F.update(data)
def job(a):
    """Fits one model again from where it stands (p), or from new starts (p is None: four copies, then the parts), and gives its numbers and its losses on validation people."""
    game, names, p, steps, seeds = a; tr, va = F[game]; K = tr["n_options"]; again = lambda p: M.fit(run, lambda k: H.shaken(p, k), tr, va, steps, .02, seeds)[1]
    if p is None: p = E.fresh(4, (), tr, va, steps, seeds); p = again(with_parts(p, names, K)); p = again(p)
    else: p = again(p)
    l = np.asarray(M.losses(run, p, va), float); E.jax.clear_caches(); return E.host(p), l
def chance(d): return np.log(d["n_options"]) * d["score"].sum()
def last_good(s): m = max(s); return max(i for i, x in enumerate(s) if x >= m - (1 - E.SMALL) * abs(m))          # the last model on the way that keeps 99.5% of the best one
def search(data, top, P, steps, seeds, keep=None, log=print):
    """The way from all parts to none, the same part leaving every game. top: the loss of the best model of each game."""
    G = list(data); share = lambda L: np.mean([(chance(data[g][1]) - L[g].sum()) / (chance(data[g][1]) - top[g]) for g in G]); way = pickle.load(open(keep, "rb")) if keep and os.path.exists(keep) else []; t0 = time.time()
    if not way: r = P.map(job, [(g, SHARED, None, steps, seeds) for g in G], 1); way = [dict(parts=SHARED, p={g: x[0] for g, x in zip(G, r)}, L={g: x[1] for g, x in zip(G, r)}, gone=None)]
    while way[-1]["parts"]:
        now = way[-1]; todo = [(g, n) for n in now["parts"] for g in G if n != "route" or "route" in now["p"][g]]; r = dict(zip(todo, P.map(job, [(g, None, without(now["p"][g], n), steps, seeds) for g, n in todo], 1))); after = {n: {g: r.get((g, n), (now["p"][g], now["L"][g])) for g in G} for n in now["parts"]}
        gone = max(after, key=lambda n: share({g: x[1] for g, x in after[n].items()})); way.append(dict(parts=tuple(n for n in now["parts"] if n != gone), p={g: x[0] for g, x in after[gone].items()}, L={g: x[1] for g, x in after[gone].items()}, gone=gone, cost={n: {g: x[1] for g, x in after[n].items()} for n in after})); log(f"  {len(way[-1]['parts'])} parts left, without {gone}: {share(way[-1]['L']):.2%} on average; {(time.time() - t0) / 60:.0f} minutes", flush=True)
        if keep: pickle.dump(way, open(keep + ".tmp", "wb")); os.replace(keep + ".tmp", keep)
    s = [share(w["L"]) for w in way]; return way, s, last_good(s)
def check(say, sizes=(400, 150), steps=1000):
    ok = True; rng = np.random.default_rng(109); short = lambda kind: tuple(E.mixed(kind, n, rng)[0] for n in sizes); long_ = lambda routes: tuple(R.made_up(n, rng, routes, False) for n in (300, 100)); sets = {"two games and routes": ({"settles, two speeds": short("two speeds, settles"), "lapses and a side": short("lapses and a side"), "routes": long_(True)}, {"settling", "lapses", "side", "route"}), "nothing to find": ({"one copy": short("one copy"), "one copy again": short("one copy"), "no routes": long_(False)}, set())}
    say(f"Check on made-up players (no person's data): {sizes[0]} players to learn from, {sizes[1]} to judge.")
    for name, (data, need) in sets.items():
        with mp.get_context("spawn").Pool(min(CORES, 3 * len(SHARED)), initializer=ready, initargs=(data,)) as P: way, _, _ = search(data, {g: 0. for g in data}, P, steps, 1); top = {g: min(w["L"][g].sum() for w in way) for g in data}; share = [np.mean([(chance(data[g][1]) - w["L"][g].sum()) / (chance(data[g][1]) - top[g]) for g in data]) for w in way]; i = last_good(share)
        found = set(way[i]["parts"]); good = need <= found and len(found - need - {"speeds"}) <= 1; ok &= good; say(f"{'PASS' if good else 'FAIL'}  {name}: needed {', '.join(sorted(need)) or 'no part'}; found {', '.join(way[i]['parts']) or 'no part'}; it keeps {share[i]:.1%}, all parts {share[0]:.1%}, none {share[-1]:.1%}. Order: {', '.join(w['gone'] for w in way[1:])}")
    say("PASS: every needed part is kept, and at most one other (speeds may stay: the first game has it, but the bend can take its place)."); return ok
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in E.TASKS}; steps, seeds = int(os.environ.get("P4_STEPS", 2000)), int(os.environ.get("P4_SEEDS", 2)); old = lambda n: pickle.load(open(os.path.join(OLD, n.replace(" ", "-").replace("'", "") + ".pkl"), "rb")); has = lambda n: os.path.exists(os.path.join(OLD, n.replace(" ", "-").replace("'", "") + ".pkl")); low = lambda q: min(q, key=lambda l: l.sum())
    say(f"One rule for all games? Training people to fit, validation people to judge; test people were not read. {steps} steps, {seeds} starts.{' QUICK TEST, not a result.' if steps < 2000 else ''}\n"); net, six, own, own_parts, ceil = {}, {}, {}, {}, {}
    for t in E.TASKS: L = lambda n: old(n)["of"][t]["L"].astype(float); net[t] = low([L(f"{t}_network_{b}_{s}") for b in E.BETAS for s in E.STARTS if has(f"{t}_network_{b}_{s}")]); k = H.OF[t][-1] + ", six kinds"; six[t] = low([L(f"{t}_standard_{k}_{s}") for s in E.STARTS if has(f"{t}_standard_{k}_{s}")]); ceil[t] = low([L(f"{t}_ceiling_{h}_{s}") for h in (16, 64) for s in E.STARTS if has(f"{t}_ceiling_{h}_{s}")]); r = old(f"{t}_rule"); own[t], own_parts[t] = np.asarray(r["Lm"][r["copies"]], float), r["parts"]
    top = {t: min(net[t].sum(), ceil[t].sum(), six[t].sum(), own[t].sum()) for t in E.TASKS}
    with mp.get_context("spawn").Pool(CORES, initializer=ready, initargs=(data,)) as P: way, _, _ = search(data, top, P, steps, seeds, os.path.join(OUT, f"way_{steps}.pkl"))
    best = {t: low([net[t], ceil[t], six[t], own[t]] + [w["L"][t] for w in way]) for t in E.TASKS}; g = lambda t, l: (chance(data[t][1]) - l.sum()) / (chance(data[t][1]) - best[t].sum()); s = [np.mean([g(t, w["L"][t]) for t in E.TASKS]) for w in way]; i = last_good(s); W = way[i]; row = lambda name, f: say(f"  {name:34s}" + "".join(f"{f(t):>13s}" for t in E.TASKS))
    say("The way from all parts to none: what left, and the share of the best model that stays"); row("", str); [say(f"  {'all parts' if w['gone'] is None else '- ' + w['gone']:34s}" + "".join(f"{g(t, w['L'][t]):>13.1%}" for t in E.TASKS) + f"{x:>13.2%}" + ("   <- the common rule" if j == i else "")) for j, (w, x) in enumerate(zip(way, s))]
    say(f"\nTHE COMMON RULE: four copies + {', '.join(W['parts']) or 'nothing'}"); row("", str); row("numbers", lambda t: str(E.nums(W["p"][t]))); row("share of the best model", lambda t: f"{g(t, W['L'][t]):.1%}"); row("  lower limit", lambda t: f"{M.share(W['L'][t], best[t], data[t][1])[1]:.1%}"); row("the game's own smallest rule", lambda t: f"{g(t, own[t]):.1%}"); row("standard model, six kinds", lambda t: f"{g(t, six[t]):.1%}"); row("our network, best price", lambda t: f"{g(t, net[t]):.1%}"); row("ceiling", lambda t: f"{g(t, ceil[t]):.1%}"); row("beats the six kinds with z =", lambda t: f"{M.zscore(six[t], W['L'][t], data[t][1]):.1f}"); row("beats the own smallest rule, z =", lambda t: f"{M.zscore(own[t], W['L'][t], data[t][1]):.1f}"); row("BAR FOR H6a", lambda t: f"{np.floor(100 * M.share(W['L'][t], best[t], data[t][1])[1] - 2):.0f}%")
    gap = np.mean([g(t, own[t]) for t in E.TASKS]) - np.mean([g(t, W["L"][t]) for t in E.TASKS]); say(f"\n  On average {gap:+.1%} behind the rules that were made for each game alone (limit +1.0%): {'ONE RULE FOR ALL GAMES' if gap <= .01 else 'NOT one rule for all games'}")
    if W["parts"]:
        c = way[i + 1]["cost"]; say("\nWhich part is needed where? What a game loses, in percent of what can be predicted, when the part leaves the common rule and the rest is fitted again (z). * = needed there")
        row("", str)
        for n in sorted(W["parts"], key=lambda n: -np.mean([g(t, W["L"][t]) - g(t, c[n][t]) for t in E.TASKS])):
            def cell(t):
                if n == "route" and data[t][1]["n_options"] == 2: return "-"
                a, z = g(t, W["L"][t]) - g(t, c[n][t]), M.zscore(c[n][t], W["L"][t], data[t][1]); return f"{100 * a:.1f} ({z:.1f}){'*' if z > 1.645 and a >= R.BAR else ' '}"
            row(n, cell)
    sg = lambda v: 1 / (1 + np.exp(-np.asarray(v, float))); show = lambda k, i_, f=float: lambda t: f"{f(np.asarray(W['p'][t][k]).reshape(-1)[i_]):.2f}" if k in W["p"][t] else "-"; say("\nNumbers that can be read across games"); row("", str); [row(*x) for x in (("momentum: pull to stay", show("stay_pull", 0)), ("momentum: speed", show("stay_pace", 0, sg)), ("gears: pull in the second gear", show("gear_pull", 0)), ("gears: chance to go in", show("gear_move", 0, sg)), ("gears: chance to come out", show("gear_move", 1, sg)), ("route: pull", show("route", 0)), ("route: speed", show("route", 1, sg)))]
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "games"
    if what not in ("check", "games"): sys.exit("Say check, or nothing for the six games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4, exploration: one rule for all games, {what}, {time.strftime('%Y-%m-%d %H:%M')}"); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> output/p4/one_rule/{name}"); sys.exit(ok is False)
if __name__ == "__main__": main()
