#!/usr/bin/env python3
"""Do picks made for you build habit? How many people would settle it (exploratory; simulated players only).

Written December 22, 2026, after script 74's results. Game: script 74's "force the favorite" (the game picks the player's
favorite deck on trials 31-40, 81-90, 131-140 and 181-190). Two kinds of simulated NOVA + habit players: for one, forced picks
count toward habit and perseverance; for the other they leave no trace. Each player is read back twice, once under each rule
(script 74's reader; the same players' choices, marginal likelihoods over the group prior). evidence = log marginal
likelihood under the player's own rule minus under the other rule. people_80: people needed for a one-sided test at .05 on
the mean evidence to come out right with 80% power, and people_95 with 95% power.
Usage, from the project folder:  ~/.venvs/datacheck/bin/python scripts/75_forced_power.py [players]
Writes output/carnival2_forced_power.txt.
"""
import importlib.util, multiprocessing as mp, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("c2", os.path.join(HERE, "74_carnival2.py")); c = importlib.util.module_from_spec(s); sys.modules["c2"] = c; s.loader.exec_module(c)

SRC = open(os.path.join(HERE, "74_carnival2.c")).read()
LOOP = "      for (int d=0; d<4; d++) for (int k=0;k<n;k++) PS[d][k]*=kp[k];"
END = "      H[j]+=0.01f;\n"
def build_nohabit():
    """The same C function with one change: a forced pick leaves perseverance and habit as they were."""
    import hashlib, platform, subprocess, tempfile
    assert SRC.count(LOOP) == 1 and SRC.count(END) == 1
    t = SRC.replace(LOOP, "      if (!forced[t]) {\n" + LOOP).replace(END, END + "      }\n")
    b = os.path.join(tempfile.gettempdir(), f"carnival2_nohabit_{hashlib.sha256(t.encode()).hexdigest()[:12]}_{platform.machine()}")
    if not os.path.exists(b + ".so"):
        open(b + ".c", "w").write(t)
        for extra in (["-march=native"], ["-mcpu=native"], []):
            if subprocess.run(["cc", "-O3", "-ffast-math", "-shared", "-fPIC", *extra, b + ".c", "-o", b + ".tmp", "-lm"], capture_output=True).returncode == 0: break
        os.replace(b + ".tmp", b + ".so")
    return b + ".so"
def use(lib):
    import ctypes; c._L = ctypes.CDLL(lib)
def one(job):
    i, gi, builds = job; m = c.MODELS[c.MAIN]; z = np.random.default_rng([7501, i]).standard_normal(9); c9 = c.canon(m, c.natural(m, z[None]))[:, 0]
    game, lp = c.play(np.random.default_rng([7501, i, gi]), c.GAMES[gi], c9, 0, nohabit=not builds); out = []
    for lib in (c.build(), build_nohabit()): use(lib); out.append(c.read_back(game, c.MAIN)[3]); own = c.loglik(c9[:, None], game, 0)[:, 0]; out.append(own)
    # the reader with the player's own rule must give the simulator's own log-probability
    err = np.abs(out[1 if builds else 3] - np.cumsum(lp)[np.array(c.CP) - 1]).max()
    return gi, builds, (out[0] - out[2]) * (1 if builds else -1), err
def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; c.build(); build_nohabit(); t0 = time.time()
    G = [i for i, g in enumerate(c.GAMES) if g[1] == "force the favorite"]; jobs = [(i, g, b) for g in G for b in (True, False) for i in range(N)]
    with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 2) if "all" not in sys.argv else os.cpu_count(), c.init, (7501, 60_000, 15_000)) as P: R = P.map(one, jobs, chunksize=4)
    S = [f"Do picks made for you build habit? {N} simulated players of each kind per game; {time.strftime('%Y-%m-%d %H:%M')}",
         f"check: the reader with the player's own rule gives the simulator's log-probability (largest difference {max(r[3] for r in R):.4f})"]
    for g in G:
        for k, t in enumerate(c.CP):
            for b in (True, False):
                e = np.array([r[2][k] for r in R if r[0] == g and r[1] == b]); m, s = e.mean(), e.std(ddof=1)
                n = lambda q: f"{np.ceil(((1.645 + q) * s / m) ** 2):.0f}" if m > 0 else "never"
                S.append(f"  {c.GN[g]:30s} {t:3d} trials  truth: {'they build habit' if b else 'they leave no habit':20s} evidence per person {m:+.3f} (sd {s:.2f}), right for {100*(e>0).mean():.0f}% of people; people_80 {n(.842)}, people_95 {n(1.645)}")
    S.append(f"done in {(time.time()-t0)/60:.1f} min"); print("\n".join(S))
    try: open(os.path.join(c.ROOT, "output", "carnival2_forced_power.txt"), "w").write("\n".join(S) + "\n")
    except OSError as e: print("(not saved:", e, ")")
if __name__ == "__main__": main()
