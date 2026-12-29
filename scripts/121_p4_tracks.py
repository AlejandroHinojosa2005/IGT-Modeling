#!/usr/bin/env python3
"""Paper 4, exploration: does our written rule leave the same tracks as people? Written December 28, 2026, before the registration.

Eckstein et al. (2026, Nature Human Behaviour, doi 10.1038/s41562-025-02324-0) looked at 862 people in a drifting game with four options. People repeat one option for long (AAAA) and go through all four
in a row (ABCD). They let each model play the game alone and counted the same things. Only a network with its own memory came close; no rule of the usual kind did.
Here our frozen models play Bahrami's game and the restless game alone, with the payoffs that the validation people had, and the same things are counted:
  repeats   the mean length of a run of one option (a single choice is a run of 1)
  cycles    four choices in a row that hit each option once, for every 100 choices (every place in the row is a possible start)
  packing   how much shorter the choices get when they are packed (LZW), against random choices of the same number; higher = more order
  return    after a run and one choice elsewhere, how often the next choice goes back, by the length of the run (described; Kasenberg et al., 2026, saw it rise and then fall)
The models are the frozen files of job 23, made for predicting the next choice. None was fitted to these counts.
Fixed before the run: a model SHOWS a pattern if its mean is inside the 95% interval of the people's mean, or within 15% of it (the network of Eckstein et al. missed people's cycles by 14%: 4.62 against 5.37).
  The rule LEAVES PEOPLE'S TRACKS if the rule with three kinds of player shows repeats and cycles in both games. If it does not, paper 4 may not say that a written rule does what only their network did.
Training people are not used, test people and the IGT are not read, the data of Eckstein et al. are not downloaded. No frozen file is changed.

  ~/.venvs/p4/bin/python scripts/121_p4_tracks.py check      # the counts on choices with a known answer, and: no model sees the future
  ~/.venvs/p4/bin/python scripts/121_p4_tracks.py games      # the two games. If it stops, run it again: finished models are kept
Writes output/p4/tracks/. Needs scripts 80, 86, 93, 94, 95, 104, 109 and 113 and the frozen files of job 23.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import functools, glob, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); QUICK = os.environ.get("P4_QUICK") == "1"; OUT = os.path.join(ROOT, "output", "p4", "tracks_quick" if QUICK else "tracks"); FROZEN = os.path.join(ROOT, "output", "p4", "frozen", "weights")
CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); get = lambda f: pickle.load(open(f, "rb"))
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
X = load("p4small", "113_p4_small_rule.py"); O = X.O; E, H, N = O.E, O.H, O.E.N; jax, jnp = E.jax, E.jnp; GAMES = ("bahrami", "restless"); PLAYERS = 200 if QUICK else 1900; BLOCKS = 1 if QUICK else 4; F = {}
MODELS = {"the standard model, six kinds": "std", "our rule": "one", "our rule, three kinds of player": "three", "our rule without momentum": "no momentum", "our rule without routes": "no route", "our network": "net"}
def digits(double): jax.config.update("jax_enable_x64", double)          # as in script 97: rules with 64-bit numbers, the others with 32
def model(t, key):
    """A function (numbers, choices so far) -> log-chance of every option at every choice, and its numbers."""
    digits(key not in ("std", "net"))
    if key == "std": s = get(os.path.join(FROZEN, f"{t}_standard.pkl")); return H.MODELS[s["name"]][0], s["p"]
    if key == "net": return (lambda q, d, K: jax.nn.logsumexp(jnp.stack([N.run(p, d, K, jax.random.PRNGKey(0), False)[0] for p in q]), 0) - np.log(len(q))), [get(f)["p"] for f in sorted(glob.glob(os.path.join(FROZEN, f"{t}_network_*.pkl")))]
    return X.runner(3 if key == "three" else 1), get(os.path.join(FROZEN, f"{t}_rules.pkl"))["p"][key]

# ------------------------------------------------------------------ the model plays alone
def empty(n, T): f = np.zeros((n, T), np.float32); r = f.copy(); r[:, 0] = 1; return {k: jnp.asarray(v) for k, v in dict(choice=np.zeros((n, T), np.int32), gain=f, loss=f, left=f, reset=r, score=f + 1, seen=f + 1).items()}
def play(run, p, pay, seed):
    """pay: rows x trials x options, what each option would pay. At every trial the model sees the choices and outcomes before it, gives its chances, and one option is drawn."""
    n, T, K = pay.shape; p = jax.tree_util.tree_map(jnp.asarray, p); pay = jnp.asarray(pay, jnp.float32)
    @jax.jit
    def go(p, key):
        def one(t, s): ch, gain = s; lp = run(p, dict(empty(n, T), choice=ch, gain=gain), K)[:, t]; c = jax.random.categorical(jax.random.fold_in(key, t), lp).astype(jnp.int32); return ch.at[:, t].set(c), gain.at[:, t].set(pay[jnp.arange(n), t, c])
        return jax.lax.fori_loop(0, T, one, (jnp.zeros((n, T), jnp.int32), jnp.zeros((n, T), jnp.float32)))[0]
    return np.asarray(go(p, jax.random.PRNGKey(seed)))

# ------------------------------------------------------------------ what is counted, for one row of choices
RUNS = ((1, 1), (2, 3), (4, 6), (7, 999)); NAMES = ("repeats", "cycles", "packing") + tuple(f"return after {a}" + ("" if a == b else f" to {b}" if b < 999 else " or more") for a, b in RUNS)
def packed(s):
    book = {(k,): k for k in range(4)}; w, n = (), 0
    for c in s:
        if w + (c,) in book: w += (c,)
        else: n += 1; book[w + (c,)] = len(book); w = (c,)
    return n + 1
@functools.lru_cache(None)
def by_chance(T): r = np.random.default_rng(121); return float(np.mean([packed(r.integers(0, 4, T).tolist()) for _ in range(300)]))
def count(s):
    s = np.asarray(s); T = len(s); cut = np.flatnonzero(np.diff(s)) + 1; start = np.r_[0, cut]; size = np.diff(np.r_[start, T]); who = s[start]; ring = np.mean([len(set(s[i:i + 4].tolist())) == 4 for i in range(T - 3)]) * 100
    back = []; i = np.arange(len(size) - 2); once = size[1:-1] == 1; went = who[2:] == who[:-2]
    for a, b in RUNS: ok = (size[:-2] >= a) & (size[:-2] <= b) & once; back.append(went[ok].mean() if ok.any() else np.nan)          # one choice elsewhere, then: back, or on to a third option
    return [size.mean(), ring, by_chance(T) / packed(s.tolist()), *back]
def table(rows): return np.array([count(s) for s in rows], float)

# ------------------------------------------------------------------ the games
def payoffs(T, t, d):
    """What each option would have paid the validation people, scaled as the models know it. Checked against the outcomes that they got."""
    if t == "bahrami": R = T.read(T.find("bahrami_navajas_2020/**/DataAllSubjectsRewards.csv")[0], "id", T.people("bahrami", "validation"), ["choice", "reward", "reward_c1", "reward_c2", "reward_c3", "reward_c4"]); A = np.array([R[i] for i in sorted(R)], float); c = A[..., 0] - 1; pay = A[..., 2:]
    else: R = T.read(T.find("witte_2025/**/data/finalRestlessSession1.csv")[0], "ID", T.people("witte", "validation"), ["trial", "chosen", "reward", "reward1", "reward2", "reward3", "reward4"]); A = np.array([sorted(R[i]) for i in sorted(R)], float); c = A[..., 1]; pay = A[..., 3:]
    keep = (~np.isnan(c)).mean(1) >= .8; pay = (pay[keep] / d["size"]).astype(np.float32); got = np.take_along_axis(pay, d["choice"][..., None], -1)[..., 0]; on = d["seen"] > 0
    if pay.shape[:2] != d["choice"].shape or np.abs(got - d["gain"])[on].max() > 1e-4: sys.exit(f"{t}: the payoffs do not fit the outcomes that people got.")
    return pay
def ready(pay): F.update(pay)
def path(t, key, b): return os.path.join(OUT, "players", f"{t}_{key.replace(' ', '-')}_{b}.npy")
def job(a):
    t, key, b = a; f = path(t, key, b); t0 = time.time()
    if not os.path.exists(f): run, p = model(t, key); pay = F[t]; m = max(1, PLAYERS // len(pay) // BLOCKS); np.save(f + ".tmp.npy", play(run, p, np.repeat(pay, m, 0), 121 + b).astype(np.int8)); os.replace(f + ".tmp.npy", f); jax.clear_caches()
    return a, (time.time() - t0) / 60
def games(say):
    T = load("p4tasks", "93_p4_tasks.py"); D = {t: T.load(t, "validation") for t in GAMES}; pay = {t: payoffs(T, t, D[t]) for t in GAMES}; os.makedirs(os.path.join(OUT, "players"), exist_ok=True); jobs = [(t, k, b) for b in range(BLOCKS) for t in GAMES for k in ("three", "net", "one", "no momentum", "no route", "std")]; t0 = time.time()
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(pay,)) as P:
        for i, (a, m) in enumerate(P.imap_unordered(job, jobs, 1), 1): print(f"  {i}/{len(jobs)} {' '.join(map(str, a))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    say(f"Paper 4: whose tracks? Frozen models play alone, with the payoffs of the validation people. {'QUICK TEST, not a result. ' if QUICK else ''}{time.strftime('%Y-%m-%d %H:%M')}. Test people were not read."); shows = {}
    for t in GAMES:
        d = D[t]; real = table([c[on > 0] for c, on in zip(d["choice"], d["seen"])]); n = len(real); mean = np.nanmean(real, 0); se = np.nanstd(real, 0, ddof=1) / np.sqrt((~np.isnan(real)).sum(0)); lo, hi = mean - 1.96 * se, mean + 1.96 * se
        say(f"\n{t}: {n} people, {d['choice'].shape[1]} choices"); say(f"  {'':36s}" + "".join(f"{x:>18s}" for x in NAMES[:3]) + "   | " + "".join(f"{x.replace('return after ', 'back, run '):>21s}" for x in NAMES[3:])); say(f"  {'people':36s}" + "".join(f"{m:>18.2f}" for m in mean[:3]) + "   | " + "".join(f"{m:>21.0%}" for m in mean[3:])); say(f"  {'  95% interval':36s}" + "".join(f"{f'{a:.2f} to {b:.2f}':>18s}" for a, b in zip(lo[:3], hi[:3])))
        for name, k in MODELS.items():
            r = np.concatenate([table(np.load(path(t, k, b))) for b in range(BLOCKS)]); x = np.nanmean(r, 0); ok = [bool(lo[j] <= x[j] <= hi[j] or abs(x[j] - mean[j]) <= .15 * mean[j]) for j in range(3)]; shows[t, k] = ok; say(f"  {name:36s}" + "".join(f"{f'{x[j]:.2f} ' + ('shows' if ok[j] else 'no'):>18s}" for j in range(3)) + "   | " + "".join(f"{m:>21.0%}" for m in x[3:]))
    say("\n  shows: inside the 95% interval of the people's mean, or within 15% of it"); yes = all(shows[t, "three"][j] for t in GAMES for j in (0, 1)); say(f"\nTHE RULE (three kinds of player) {'LEAVES PEOPLE’S TRACKS' if yes else 'DOES NOT LEAVE PEOPLE’S TRACKS'}: " + "; ".join(f"{t}: repeats {'yes' if shows[t, 'three'][0] else 'no'}, cycles {'yes' if shows[t, 'three'][1] else 'no'}" for t in GAMES))
    say("The standard model: " + "; ".join(f"{t}: repeats {'yes' if shows[t, 'std'][0] else 'no'}, cycles {'yes' if shows[t, 'std'][1] else 'no'}" for t in GAMES))
def check(say):
    good = True; rng = np.random.default_rng(121)
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    c = count([0, 0, 0, 1, 0, 2, 3, 1, 1, 1]); line(abs(c[0] - 10 / 6) < 1e-9 and abs(c[1] - 100 * 2 / 7) < 1e-9 and c[4] == 1 and c[3] == 0, "a row counted by hand (AAABACDBBB): runs of 1.67, 2 cycles in 7 places, back after the run of three")
    r = table(rng.integers(0, 4, (2000, 150))); line(abs(r[:, 0].mean() - 4 / 3) < .02 and abs(r[:, 1].mean() - 9.375) < .3 and abs(r[:, 2].mean() - 1) < .01, f"random choices: runs {r[:, 0].mean():.2f} (known: 1.33), cycles {r[:, 1].mean():.2f} (known: 9.38), packing {r[:, 2].mean():.2f} (known: 1)")
    def sticky(p, d, K): last = jnp.concatenate([jnp.zeros_like(d["choice"][:, :1]), d["choice"][:, :-1]], 1); return jnp.log(jnp.where(jax.nn.one_hot(last, K) > 0, p, (1 - p) / (K - 1)))
    digits(False); pay = np.full((1000, 150, 4), .9, np.float32); s = play(sticky, jnp.array(.8), pay, 1); again = (np.diff(s, axis=1) == 0).mean(); line(abs(again - .8) < .01, f"a player who stays 80% of the time, playing alone, stays {again:.1%}")
    for t in GAMES:
        for name, k in MODELS.items():
            run, p = model(t, k); p = jax.tree_util.tree_map(jnp.asarray, p); T = 40; a = dict(empty(6, T), choice=jnp.asarray(rng.integers(0, 4, (6, T)), jnp.int32), gain=jnp.asarray(rng.uniform(.3, 1.7, (6, T)), jnp.float32)); b = dict(a, choice=a["choice"].at[:, 20:].set(0), gain=a["gain"].at[:, 20:].set(0.)); x, y = np.asarray(run(p, a, 4)), np.asarray(run(p, b, 4)); gap = np.abs(x[:, :21] - y[:, :21]).max(); one = np.abs(np.exp(x).sum(-1) - 1).max(); line(gap < 1e-5 and one < 1e-4, f"{t}, {name}: what comes later does not change its chances (difference {gap:.0e}), and they sum to 1")
        jax.clear_caches()
    say("\n" + ("ALL CHECKS PASSED" if good else "A CHECK FAILED: do not use the result of the games")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "games"): sys.exit("Say check or games.")
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = dict(check=check, games=games)[what](say); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); name = "check.txt" if what == "check" else "summary.txt"; open(os.path.join(OUT, name), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(os.path.join(OUT, name), ROOT)}"); sys.exit(ok is False)
if __name__ == "__main__": main()
