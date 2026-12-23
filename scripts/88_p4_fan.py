#!/usr/bin/env python3
"""Paper 4, exploration: the first look at people. Fan et al.'s two-armed bandit, with losses. Written December 23, 2026, before it was run.

Everything is learned from training people (591) and judged on validation people (197). Test people stay closed. This is exploration: it finds what to
register, it does not test anything. Because the settings of the models are also chosen on the validation people, their scores are a little too good.

  1  how well can Fan's players be predicted? By simple rules (win-stay/lose-shift; Gershman's hybrid, the model that Fan et al. used), by 1 to 4 copies of the one rule
     (script 86), by our network at four prices x three starts (script 80), and by an unrestricted network, the ceiling (script 86)
  2  the floor: bits that a player must have carried to each choice. Own shares are counted within the four pairs of labels (steady or fluctuating) that the
     screen shows, because a taste for one label is not memory
  3  enough: the bits that our network carries, at each price
  4  what the network keeps, and what it updates it with
Two limits, known before the run. Our network and the copies do not see the labels on the screen; the hybrid and the ceiling do. And the network has no code for
each person yet, so differences between people count as noise.

  ~/.venvs/p4/bin/python scripts/88_p4_fan.py quick     # a test, few steps, saved apart
  ~/.venvs/p4/bin/python scripts/88_p4_fan.py           # the full run. If it stops, run it again: finished networks are kept
Writes output/p4/fan/: summary.txt and the weights. Needs scripts 80, 84 (locked split), 86, 87.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import hashlib, importlib.util, json, multiprocessing as mp, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BITS = 1 / np.log(2)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
BETAS, STARTS, STEPS, OPEN, KEEP = [3e-4, 1e-3, 3e-3, 1e-2], [0, 1, 2], 3000, .1, .98; D = {}
IN = ["chosen", "gain", "loss", "left", "h1", "h2", "h3", "h4", "g1", "g2"]; GIN = ["gain", "loss", "left", "h1", "h2", "h3", "h4", "g1", "g2"]
def slim(d): return {k: d[k] for k in ("choice", "gain", "loss", "left", "reset", "score", "seen", "n_options", "batch")}

# ------------------------------------------------------------------ jobs that run side by side
def ready(tr, va): D.update(tr=tr, va=va)
def save(f, p, info):
    import jax; np.savez(f + ".npz", **{jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_flatten_with_path(p)[0]}); open(f + ".tmp", "w").write(json.dumps(info)); os.replace(f + ".tmp", f + ".json")
def job(a):
    """kind, setting, start, steps, folder -> trains one model, saves it, returns its name and minutes. Losses on validation people are saved per row of the data, without ids."""
    kind, x, start, steps, out = a; name = f"{kind}_{x:g}_{start}"; f = os.path.join(out, "weights", name); t0 = time.time()
    if os.path.exists(f + ".json"): return name, 0.
    import jax; tr, va = D["tr"], D["va"]
    if kind == "network":
        N = load("p4net", "80_p4_network.py"); p, hist = N.train([slim(tr)], [slim(va)], x, seed=start, steps=steps, warmup=steps // 4, every=steps // 2); K = va["n_options"]; L, Z = [], []
        for a_ in range(0, len(va["choice"]), 3840):
            b = N.take(slim(va), slice(a_, a_ + 3840)); L.append(-np.take_along_axis(np.asarray(N.run(p, b, K, jax.random.PRNGKey(0), False)[0]), np.asarray(b["choice"])[..., None], -1)[..., 0])
            Z.append(np.mean([-np.take_along_axis(np.asarray(N.run(p, b, K, jax.random.PRNGKey(100 + s), True)[0]), np.asarray(b["choice"])[..., None], -1)[..., 0] for s in range(8)], 0))          # with its noise: what the limited memory really predicts
        I = N.information(p, slim(va)); info = dict(h=I[0].tolist(), g=I[1].tolist(), into_h=I[2].tolist(), into_g=I[3].tolist(), carried=float(K * I[0].sum() + I[1].sum()), before=hist[-2][2][0], after=hist[-1][2][0]); L, Z = np.concatenate(L), np.concatenate(Z)
    else:
        M = load("p4measures", "86_p4_measures.py"); run = M.trace_run if kind == "copies" else M.gru_run; go = (lambda s: M.fit(run, lambda k: M.trace_init(jax.random.fold_in(k, start), int(x)), tr, va, s, .02, 1)) if kind == "copies" else (lambda s: M.fit(run, lambda k: M.gru_init(jax.random.fold_in(k, start), va["n_options"], int(x), va["screen"].shape[-1]), tr, va, s, 3e-3, 1))
        p = go(steps)[1]; L = M.losses(run, p, va); Z = L; info = dict(copies=[dict(fed=w, chosen=c, other=o) for w, c, o in zip(np.asarray(p["w"]).tolist(), np.asarray(jax.nn.sigmoid(p["chosen"])).tolist(), np.asarray(jax.nn.sigmoid(p["other"])).tolist())]) if kind == "copies" else {}
    np.savez(f + "_loss.npz", L=L.astype(np.float32), Z=Z.astype(np.float32)); info["minutes"] = (time.time() - t0) / 60; save(f, p, info); return name, info["minutes"]

# ------------------------------------------------------------------ the simple rules
def logistic(X, y, steps=30):
    b = np.zeros(X.shape[1])
    for _ in range(steps): q = 1 / (1 + np.exp(-X @ b)); b += np.linalg.solve((X * (q * (1 - q))[:, None]).T @ X + 1e-6 * np.eye(len(b)), X.T @ (y - q))
    return b
def features(d):
    """Win-stay/lose-shift, and Gershman's hybrid: a Kalman filter that knows each arm's label (mean 0, variance 100, noise 1, drift 4 a trial), then value, uncertainty, value/total uncertainty."""
    y = (d["gain"] - d["loss"]) * d["size"]; n, T = y.shape; m, v = np.zeros((n, 2)), np.full((n, 2), 100.); r = np.arange(n); W, G = np.zeros((n, T, 4)), np.zeros((n, T, 4)); drift = 4 * d["screen"][:, 0]
    for t in range(T):
        if t: v = v + drift; c = d["choice"][:, t - 1]; side = 2 * c - 1; W[:, t, 1:] = np.stack([side * (y[:, t - 1] > 0), side * (y[:, t - 1] < 0), side * (y[:, t - 1] == 0)], 1)
        G[:, t, 1:] = np.stack([(m[:, 1] - m[:, 0]) / 10, (np.sqrt(v[:, 1]) - np.sqrt(v[:, 0])) / 10, (m[:, 1] - m[:, 0]) / np.sqrt(v.sum(1))], 1); c = d["choice"][:, t]; k = v[r, c] / (v[r, c] + 1); m[r, c] += k * (y[:, t] - m[r, c]); v[r, c] *= 1 - k
    W[..., 0] = G[..., 0] = 1; return W, G
def simple(tr, va):
    out = {}
    for name, A, B in zip(("win-stay/lose-shift", "Gershman's hybrid"), features(tr), features(va)): b = logistic(A.reshape(-1, 4), tr["choice"].ravel().astype(float)); z = B @ b; out[name] = np.logaddexp(0, np.where(va["choice"] == 1, -z, z)), b
    return out

def main():
    quick = "quick" in sys.argv[1:]; out = os.path.join(ROOT, "output", "p4", "fan_quick" if quick else "fan"); os.makedirs(os.path.join(out, "weights"), exist_ok=True); t0 = time.time(); S = []
    def say(s=""): S.append(s); print(s, flush=True)
    M, data = load("p4measures", "86_p4_measures.py"), load("p4data", "87_p4_data.py"); tag = " ".join(hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:12] for f in ("80_p4_network.py", "86_p4_measures.py", "87_p4_data.py", "88_p4_fan.py")); seen = os.path.join(out, "scripts.txt")
    if os.path.exists(seen) and open(seen).read().strip() != tag: sys.exit(f"The scripts have changed since the models in {os.path.relpath(out, ROOT)} were trained. Rename that folder, then run this again.")
    open(seen, "w").write(tag + "\n"); tr, va = data.fan("train"), data.fan("validation"); n = va["person"].max() + 1; B, st, steps = ([1e-3, 1e-2], [0], 300) if quick else (BETAS, STARTS, STEPS)
    jobs = [("network", b, s, steps, out) for s in st for b in B] + [("ceiling", h, s, steps * 2, out) for s in st for h in (16, 64)] + [("copies", m, s, steps, out) for s in st for m in (4, 3, 2, 1)]; cores = min(len(jobs), max(1, (os.cpu_count() or 2) - 2)); print(f"{len(jobs)} models on {cores} cores", flush=True)
    with mp.get_context("spawn").Pool(cores, initializer=ready, initargs=(tr, va)) as P:
        for i, (name, m) in enumerate(P.imap_unordered(job, jobs), 1): print(f"  {i}/{len(jobs)} {name}: {m:.1f} minutes", flush=True)
    get = lambda k, x, s: (np.load(os.path.join(out, "weights", f"{k}_{x:g}_{s}_loss.npz")), json.load(open(os.path.join(out, "weights", f"{k}_{x:g}_{s}.json")))); L = {}; INFO = {}
    for k, x, s, *_ in jobs: a, b = get(k, x, s); L[k, x, s] = a["L"].astype(float); INFO[k, x, s] = dict(b, Z=a["Z"].astype(float))
    pick = lambda k, x: min((q for q in L if q[0] == k and q[1] == x), key=lambda q: L[q].mean()); H = simple(tr, va); chance = np.log(2); best = min(L, key=lambda q: L[q].mean()); top = L[best]
    say(f"Paper 4, exploration: Fan et al., {'QUICK TEST, not a result' if quick else 'full run'}, {time.strftime('%Y-%m-%d %H:%M')}. {tr['person'].max() + 1} people to learn from, {n} validation people to judge ({va['choice'].size} choices). Test people were not read.")
    say(f"Best model on the validation people: {best[0]} {best[1]:g}. Chance is {chance:.4f} nats per choice.\n"); say(f"{'model':32s} {'loss':>7s} {'got right':>10s} {'share of best (90% interval)':>30s} {'z: best beats it':>17s} {'floor, bits (SE)':>18s}")
    def line(name, l): a, lo, hi = M.share(l, top, va); f = M.mean_se(M.floor(l, va, va["cue"])); say(f"{name:32s} {l.mean():7.4f} {np.mean(l < chance - 1e-6) + .5 * np.mean(np.abs(l - chance) <= 1e-6):9.1%} {f'{100 * a:.1f}% ({100 * lo:.1f}-{100 * hi:.1f})':>30s} {M.zscore(l, top, va) if l is not top else 0:17.1f} {f'{f[0]:.3f} ({f[1]:.3f})':>18s}")
    for k, (l, _) in H.items(): line(k, l)
    for m in (1, 2, 3, 4): line(f"the one rule, {m} cop" + ("y" if m == 1 else "ies"), L[pick("copies", m)])
    for b in B: line(f"our network, price {b:g}", L[pick("network", b)])
    for h in (16, 64): line(f"ceiling, {h} units", L[pick("ceiling", h)])
    f = M.floor(top, va, va["cue"]); say(f"\nThe floor. A player carried at least {f.mean():.3f} bits about the past to each choice, on average (SE {f.std(ddof=1) / np.sqrt(n):.3f}); for the middle half of the players {np.quantile(f, .25):.2f} to {np.quantile(f, .75):.2f}. A choice between two options holds at most 1 bit.")
    say("\nEnough: what our network carries. The least memory that predicts as well lies between the two numbers of a row."); say(f"{'price':>8s} {'start':>6s} {'floor':>7s} {'enough':>7s} {'share of best':>14s}   open variables (bits for one option)         updated with"); mean = {}
    for b in B:
        for s in st:
            q = INFO["network", b, s]; z = q["Z"]; h = [i for i in range(4) if q["h"][i] > OPEN]; g = [i for i in range(2) if q["g"][i] > OPEN]; into = sorted({IN[k] for i in h for k in range(10) if q["into_h"][i][k] > OPEN} | {GIN[k] for i in g for k in range(9) if q["into_g"][i][k] > OPEN}, key=IN.index)
            opened = ", ".join([f"h{i + 1} {BITS * q['h'][i]:.2f}" for i in h] + [f"g{i + 1} {BITS * q['g'][i]:.2f}" for i in g]) or "none"
            say(f"{b:8g} {s:6d} {M.floor(z, va, va['cue']).mean():7.3f} {BITS * q['carried']:7.3f} {(chance - z.mean()) / (chance - top.mean()):14.1%}   {opened:44s} {', '.join(into) or 'nothing'}")
        mean[b] = np.mean([L["network", b, s].mean() for s in st])
    keep = {b: (chance - m) / (chance - min(mean.values())) for b, m in mean.items()}; b = max(x for x in B if keep[x] >= KEEP); say(f"\nThe price that the plan would choose (the largest that keeps {KEEP:.0%} of the best network): {b:g}. Shares: " + ", ".join(f"{x:g}: {k:.1%}" for x, k in keep.items()))
    say("\nThe one rule, best fit with each number of copies. Fed: for being chosen, for each unit of gain, for each unit of loss, for won against lost. Speeds: when chosen, when not"); [say(f"  {m}: " + " | ".join(f"fed {', '.join(f'{x:+.2f}' for x in c['fed'])}; speeds {c['chosen']:.2f}, {c['other']:.2f}" for c in INFO[pick('copies', m)]["copies"])) for m in (1, 2, 3, 4)]
    say("\nThe hybrid's weights: side {:+.2f}, value {:+.2f}, uncertainty {:+.2f}, value/total uncertainty {:+.2f}".format(*H["Gershman's hybrid"][1])); say("\nShare of best by the labels on the screen: " + "; ".join(f"{t}: " + ", ".join(f"{name} {(chance - l[va['cue'] == c].mean()) / (chance - top[va['cue'] == c].mean()):.0%}" for name, l in (("4 copies", L[pick('copies', 4)]), ("network", L[pick('network', b)]), ("hybrid", H["Gershman's hybrid"][0])))
        for c, t in enumerate(("fluctuating/steady", "steady/fluctuating", "both fluctuating", "both steady")))); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n")
if __name__ == "__main__": main()
