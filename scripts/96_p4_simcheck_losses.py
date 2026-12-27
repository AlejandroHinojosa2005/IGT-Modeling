#!/usr/bin/env python3
"""Paper 4: the check on simulated players for the one game that script 81 does not have: four options, where each pick can bring a win, a loss, both or nothing (Aylward et al., 2019;
Mkrtchian et al., 2023). Written December 27, 2026. No person's choice is read.

Everything is script 81's: the players, the network, the prices, the two starts, and the rule for passing (find at least 90%, invent nothing). New here:
  the game       200 choices. Each option has a chance of a win and a chance of a loss; both drift from trial to trial, apart from each other. Three schedules. A win is +1, a loss is -1,
                 both together are 0 for the player, but the network is shown a win and a loss
  the sizes      as in the data: 187 rows to learn from, 63 to judge (Aylward: 79 and 27 people, two rows each; Mkrtchian: 29 and 9)
  loss attender  plays this game too: one global variable, fed by losses, should open
  wins and losses apart    the best model of Aylward et al.: one value learned from wins, one from losses, fading, 15% random choices. At most two option variables
Each network is also scored, without more training, on the same player in the Iowa Gambling Task (simulated).

  ~/.venvs/p4/bin/python scripts/96_p4_simcheck_losses.py quick     # a test, few networks and steps; saved apart
  ~/.venvs/p4/bin/python scripts/96_p4_simcheck_losses.py           # the full check, some hours. If it stops, run it again: finished networks are kept
Writes output/p4/simcheck_losses/: summary.txt and the weights. Needs scripts 78, 80 and 81.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import hashlib, importlib.util, multiprocessing as mp, time, zlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); GAME = "Four losses"
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
C = load("p4simcheck", "81_p4_simcheck.py"); old_task, old_play = C.task, C.play
def schedule(T, rng, K=4):
    """Chances of a win and of a loss for each option: random walks between .02 and .75, on average near .3 as in the data."""
    q = np.zeros((T, 2, K)); x = rng.uniform(.05, .55, (2, K))
    for t in range(T): q[t] = x; x = x + rng.normal(0, .03, x.shape); x = np.where(x < .02, .04 - x, np.where(x > .75, 1.5 - x, x))
    return q
def task(name, people, rng):
    if name != GAME: return old_task(name, people, rng)
    T, K, n = 200, 4, people; q = np.stack([schedule(T, np.random.default_rng([C.SEED, 96, i])) for i in range(3)])[np.arange(n) % 3]; u = rng.random((n, T, 2, K)) < q; win, loss = u[:, :, 0] * 1., u[:, :, 1] * 1.
    return dict(name=name, per=1, n=n, T=T, K=K, x=win - loss, win=win, loss=loss, deck=False, forced=np.full((n, T), -1), left=np.zeros((n, T)), on=np.ones((n, T)))
def play(style, w, rng, given=None):
    if style != "wins and losses apart": return old_play(style, w, rng, given)
    n, T, K = w["n"], w["T"], w["K"]; W, L = np.zeros((n, K)), np.zeros((n, K)); a = np.arange(n); ch, xo, lp = np.zeros((n, T), int), np.zeros((n, T)), np.zeros((n, T))
    for t in range(T):
        V = W + L; p = np.exp(V - V.max(1, keepdims=True)); p = .85 * p / p.sum(1, keepdims=True) + .15 / K; j = np.minimum((rng.random((n, 1)) > np.cumsum(p, 1)).sum(1), K - 1); lp[:, t] = np.log(p[a, j]); ch[:, t], xo[:, t] = j, w["x"][a, t, j]
        w0, l0 = W[a, j].copy(), L[a, j].copy(); W *= .75; L *= .75; W[a, j] = w0 + .3 * (6 * w["win"][a, t, j] - w0); L[a, j] = l0 + .5 * (-4 * w["loss"][a, t, j] - l0)
    return ch, xo, lp
def data(style, name, part):
    """As in script 81; but in this game the network is shown wins and losses apart."""
    rng = np.random.default_rng([C.SEED, part, zlib.crc32(style.encode()), zlib.crc32(name.encode())]); w = task(name, C.SIZE[name][part], rng); ch, x, lp = play(style, w, rng); f = lambda v: np.asarray(v, np.float32); reset = np.zeros((w["n"], w["T"])); reset[:, 0] = 1
    if name == GAME: a = np.arange(w["n"])[:, None], np.arange(w["T"])[None], ch; gain, loss = w["win"][a] / 2, w["loss"][a] / 2
    else: gain, loss = np.maximum(x / 2, 0), np.maximum(-x / 2, 0)
    return dict(choice=ch.astype(np.int32), gain=f(gain), loss=f(loss), left=f(w["left"]), reset=f(reset), score=f(w["on"]), seen=f(w["on"]), n_options=w["K"], batch=64), float(-(lp * w["on"]).sum() / w["on"].sum())
C.task, C.play, C.data = task, play, data; C.TASKS, C.SETS = [GAME], [GAME]; C.SIZE = {**C.SIZE, GAME: (187, 63)}; C.LIMIT = {**{k: v for k, v in C.LIMIT.items() if k != "planner"}, "wins and losses apart": (2, 0)}; C.PLAYERS = list(C.LIMIT); C.ONLY = {"loss attender": GAME, "wins and losses apart": GAME}
def one(job): return C.one(job)

def main():
    quick = "quick" in sys.argv[1:]; out = os.path.join(ROOT, "output", "p4", "simcheck_losses_quick" if quick else "simcheck_losses"); os.makedirs(os.path.join(out, "weights"), exist_ok=True); cores = max(2, (os.cpu_count() or 2) - 2); t0 = time.time()
    tag = " ".join(hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:12] for f in ("78_carnival3.py", "80_p4_network.py", "81_p4_simcheck.py", "96_p4_simcheck_losses.py")); seen = os.path.join(out, "scripts.txt")
    if os.path.exists(seen) and open(seen).read().strip() != tag: sys.exit(f"The scripts have changed since the networks in {os.path.relpath(out, ROOT)} were trained. Rename that folder, then run this again.")
    open(seen, "w").write(tag + "\n"); d, _ = data("random", GAME, 0); print(f"The game: a win in {np.mean(d['gain'] > 0):.0%} of random picks, a loss in {np.mean(d['loss'] > 0):.0%} (in the data 23 to 31% and 28 to 32%)", flush=True)
    betas, starts, steps = ([3e-3], [0], 400) if quick else (C.BETAS, C.STARTS, C.STEPS); who = ["averager", "random", "wins and losses apart", "loss attender"] if quick else C.PLAYERS; jobs = [(s, GAME, b, st, steps, out) for st in starts for b in betas for s in who]; R = []; print(f"{len(jobs)} networks on {cores} cores", flush=True)
    with mp.get_context("spawn").Pool(min(cores, len(jobs))) as P:
        for i, q in enumerate(P.imap_unordered(one, jobs), 1): R.append(q); el = (time.time() - t0) / 60; g = C.gain(q); print(f"  {i}/{len(jobs)} networks, {el:.0f} minutes, about {el / i * (len(jobs) - i):.0f} left; last: {q['player']}, price {q['beta']:g}: " + (f"{100 * g[0] / g[1]:.0f}% found" if g[1] > .001 else "nothing to find"), flush=True)
    note = f"Paper 4, the check on simulated players in the game with four options, wins and losses ({'QUICK TEST, not a result' if quick else 'full run'}), {time.strftime('%Y-%m-%d %H:%M')}. {len(jobs)} networks, {steps} steps each, {(time.time() - t0) / 3600:.1f} hours. The rules for passing are at the top of scripts/81_p4_simcheck.py."
    s, _ = C.summary(R, betas, starts, note); open(os.path.join(out, "summary.txt"), "w").write(s + "\n"); print("\n" + s)
if __name__ == "__main__": main()
