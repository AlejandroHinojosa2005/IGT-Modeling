#!/usr/bin/env python3
"""Paper 4, H1b: the standard model of each training task, written from the papers, so that the network has something serious to beat. Written December 27, 2026.

  drifting games without losses (bahrami, restless)   a Kalman filter: a mean and an uncertainty for each option; an option that is not chosen drifts back to a center and grows
                                                      uncertain (Daw et al., 2006). Choices: softmax of the means. "+": with a bonus for uncertainty and for staying (Chakroun et al., 2020)
  two-armed games (two-armed, fan)                    Gershman's hybrid: a Kalman filter that knows from the label which options drift; choices follow the difference in value, the difference
                                                      in uncertainty, and value divided by total uncertainty; and a side
  horizon                                             Wilson et al.'s model: the average outcome of each option, a bonus for the option seen less often, a side, and noise; each has its own
                                                      setting for each number of choices left. On the first free choice this is Wilson et al. (2014); the later choices are our extension
  four options with wins and losses (four-losses)     separate values for wins and for losses, each with its own sensitivity and learning speed; options not chosen fade; some choices are random
                                                      (Seymour et al., 2012; Aylward et al., 2019, whose best model had this fading: "bandit4arm_lapse_decay")
  all                                                 last outcome only: stays or leaves by what the last pick brought (win-stay/lose-shift with sizes)
Every model has one setting for all people, as the network has. "kinds": the same model with six settings side by side, each a kind of player; within a row of the data the model learns
from the earlier choices which kind it sees. That is fairer to a model that was made to be fitted to each person. Where a row is one short game there is little to learn it from.

  ~/.venvs/p4/bin/python scripts/94_p4_models.py         # check on made-up players, written here a second time in plain numpy: does each model find its own rule? A few minutes
Writes output/p4/models_check.txt. Needs script 86.
"""
import os, sys
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, multiprocessing as mp, time
import numpy as np
import jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
M = sys.modules.get("p4measures") or load("p4measures", "86_p4_measures.py"); sg, ex = jax.nn.sigmoid, jnp.exp; seq = lambda d, *k: tuple(jnp.moveaxis(d[q], 0, 1) for q in k); done = lambda s: jnp.moveaxis(jax.nn.log_softmax(s), 0, 1); J = jnp.array

def last_run(p, d, K):
    """Last outcome only."""
    B = d["choice"].shape[0]
    def go(s, t): ch, gain, loss, reset, seen = t; s = jnp.where(reset[:, None] > 0, 0., s); y = gain - loss; new = jax.nn.one_hot(ch, K) * (jnp.stack([jnp.ones(B), gain, loss, jnp.sign(y)], -1) @ p["w"])[:, None]; return jnp.where(seen[:, None] > 0, new, s), s
    return done(jax.lax.scan(go, jnp.zeros((B, K)), seq(d, "choice", "gain", "loss", "reset", "seen"))[1])
def last_start(k): return dict(w=.1 * jax.random.normal(k, (4,)))
def kalman_run(p, d, K):
    B = d["choice"].shape[0]; keep, s2, q = sg(p["keep"]), ex(p["s2"]), ex(p["q"]); more = "bonus" in p
    def go(s, t):
        m, v, last = s; ch, gain, loss, reset, seen = t; r = reset[:, None] > 0; m, v, last = jnp.where(r, p["m0"], m), jnp.where(r, ex(p["v0"]), v), jnp.where(r, 0., last); score = ex(p["b"]) * m
        if more: score = score + p["bonus"] * jnp.sqrt(v) + p["stay"] * last
        one = jax.nn.one_hot(ch, K); k = v / (v + s2); on = one * seen[:, None]; m2 = m + on * k * ((gain - loss)[:, None] - m); v2 = v * (1 - on * k); return (keep * m2 + (1 - keep) * p["center"], keep ** 2 * v2 + q, jnp.where(seen[:, None] > 0, one, last)), score          # time passes also when nothing was chosen
    return done(jax.lax.scan(go, (jnp.zeros((B, K)), jnp.ones((B, K)), jnp.zeros((B, K))), seq(d, "choice", "gain", "loss", "reset", "seen"))[1])
def kalman_start(k): return dict(m0=J(1.), v0=J(-1.), keep=J(3.), center=J(1.), s2=J(-3.), q=J(-4.), b=J(1.5))
def kalman_plus_start(k): return dict(kalman_start(k), bonus=J(0.), stay=J(0.))
def hybrid_run(p, d, K):
    """d["screen"]: is option 1, is option 2 one that drifts? Known from the label."""
    B = d["choice"].shape[0]; s2, q = ex(p["s2"]), ex(p["q"]); m0 = p["m0"]
    def go(s, t):
        m, v = s; ch, gain, loss, reset, seen, drifts = t; r = reset[:, None] > 0; m, v = jnp.where(r, m0, m), jnp.where(r, ex(p["v0"]), v); sd = jnp.sqrt(v); score = p["value"] * m + p["unsure"] * sd + p["ratio"] * m / jnp.sqrt(v.sum(1, keepdims=True)) + p["side"] * jnp.arange(K)
        on = jax.nn.one_hot(ch, K) * seen[:, None]; k = v / (v + s2); return (m + on * k * ((gain - loss)[:, None] - m), v * (1 - on * k) + q * drifts), score
    return done(jax.lax.scan(go, (jnp.zeros((B, K)), jnp.ones((B, K))), seq(d, "choice", "gain", "loss", "reset", "seen", "screen"))[1])
def hybrid_start(k): return dict(m0=J(0.), v0=J(0.), s2=J(-3.), q=J(-2.), value=J(1.), unsure=J(0.), ratio=J(1.), side=J(0.))
def wilson_run(p, d, K):
    """d["screen"]: choices left at this choice (sixths), and is it a long game? Seven situations: short; long with 6, 5 ... 1 left."""
    left = jnp.round(6 * d["screen"][..., 0]).astype(int); at = jnp.where(d["screen"][..., 1] > .5, 1 + jnp.clip(6 - left, 0, 5), 0); B = d["choice"].shape[0]
    def go(s, t):
        tot, n = s; ch, gain, loss, reset, seen, i = t; r = reset[:, None] > 0; tot, n = jnp.where(r, 0., tot), jnp.where(r, 0., n); mean = tot / jnp.maximum(n, 1.); less = jnp.sign(n[:, ::-1] - n) / 2          # the option seen less often: +1/2 against -1/2
        score = ex(p["b"][i])[:, None] * mean + p["info"][i][:, None] * less + p["side"][i][:, None] * jnp.arange(K); on = jax.nn.one_hot(ch, K) * seen[:, None]; return (tot + on * (gain - loss)[:, None], n + on), score
    return done(jax.lax.scan(go, (jnp.zeros((B, K)), jnp.zeros((B, K))), seq(d, "choice", "gain", "loss", "reset", "seen") + (jnp.moveaxis(at, 0, 1),))[1])
def wilson_start(k): return dict(b=jnp.full(7, 1.5), info=jnp.zeros(7), side=jnp.zeros(7))
def winloss_run(p, d, K):
    B = d["choice"].shape[0]; ar, al, fade = sg(p["fast_win"]), sg(p["fast_loss"]), sg(p["fade"])
    def go(s, t):
        w, l = s; ch, gain, loss, reset, seen = t; r = reset[:, None] > 0; w, l = jnp.where(r, 0., w), jnp.where(r, 0., l); one = jax.nn.one_hot(ch, K); f = lambda x, a, y: jnp.where(one > 0, x + a * (y[:, None] - x), (1 - fade) * x); q = seen[:, None] > 0
        return (jnp.where(q, f(w, ar, p["win"] * gain), w), jnp.where(q, f(l, al, p["lose"] * loss), l)), w + l
    lp = done(jax.lax.scan(go, (jnp.zeros((B, K)), jnp.zeros((B, K))), seq(d, "choice", "gain", "loss", "reset", "seen"))[1]); e = sg(p["lapse"]); return jnp.logaddexp(lp + jnp.log1p(-e), jnp.log(e / K))
def winloss_start(k): return dict(win=J(2.), lose=J(-2.), fast_win=J(-.5), fast_loss=J(-.5), fade=J(-1.), lapse=J(-3.))

def kinds(run, start, n=6, size=.7):
    """The same model with n settings side by side; the row's earlier choices tell which one fits."""
    def run_(p, d, K):
        lp = jax.vmap(lambda q: run(q, d, K))(p["each"]); l = jnp.take_along_axis(lp, d["choice"][None, ..., None], -1)[..., 0] * d["score"]; before = jnp.concatenate([jnp.zeros_like(l[..., :1]), jnp.cumsum(l, -1)[..., :-1]], -1)
        w = jax.nn.log_softmax(jax.nn.log_softmax(p["share"])[:, None, None] + before, 0); return jax.nn.logsumexp(w[..., None] + lp, 0)
    def start_(k): q = jax.vmap(start)(jax.random.split(k, n)); l, t = jax.tree_util.tree_flatten(q); return dict(share=jnp.zeros(n), each=jax.tree_util.tree_unflatten(t, [x + size * jax.random.normal(r, x.shape) for x, r in zip(l, jax.random.split(jax.random.fold_in(k, 1), len(l)))]))
    return run_, start_
BASE = {"last outcome only": (last_run, last_start), "Kalman filter": (kalman_run, kalman_start), "Kalman filter +": (kalman_run, kalman_plus_start), "Gershman's hybrid": (hybrid_run, hybrid_start), "Wilson's model": (wilson_run, wilson_start), "wins and losses apart": (winloss_run, winloss_start)}
MODELS = {**BASE, **{k + ", six kinds": kinds(*v) for k, v in BASE.items() if k != "last outcome only"}}
OF = {"bahrami": ["Kalman filter", "Kalman filter +"], "restless": ["Kalman filter", "Kalman filter +"], "two-armed": ["Gershman's hybrid"], "fan": ["Gershman's hybrid"], "horizon": ["Wilson's model"], "four-losses": ["wins and losses apart"]}
def models_of(task): return ["last outcome only"] + OF[task] + [k + ", six kinds" for k in OF[task]]
def fit(name, tr, va, steps=2000, seeds=3): run, start = MODELS[name]; q = lambda k: shaken(start(k), k); return M.fit(run, q, tr, va, steps, .02, seeds)[1]
def shaken(p, key, size=.1): l, t = jax.tree_util.tree_flatten(p); return jax.tree_util.tree_unflatten(t, [x + size * jax.random.normal(k, x.shape) for x, k in zip(l, jax.random.split(key, len(l)))])

# ------------------------------------------------------------------ made-up players, in plain numpy
def pick(z, rng): p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return p
def made_up(task, people, rng, vary=False):
    """People who follow the standard rule of the task. vary: every person has an own setting."""
    per = {"two-armed": 30, "fan": 30, "horizon": 80}.get(task, 1); n = people * per; T = {"bahrami": 150, "restless": 200, "four-losses": 200}.get(task, 10); K = 2 if per > 1 else 4; r = np.arange(n); ch, G, L, P = np.zeros((n, T), np.int32), np.zeros((n, T)), np.zeros((n, T)), np.zeros((n, T, K)); left, on, score = np.zeros((n, T)), np.ones((n, T)), np.ones((n, T)); scr = None
    z = lambda sd: np.repeat(rng.normal(0, sd, people) if vary else np.zeros(people), per)[:, None]
    if task in ("bahrami", "restless"):
        mu = rng.uniform(20, 80, (n, K)); m, v = np.full((n, K), 50.), np.full((n, K), 100.); last = np.zeros((n, K)); a, b, c = z(.3), z(1.), z(.5)
        for t in range(T):
            p = pick(.15 * np.exp(a) * m + (.1 + .1 * b) * np.sqrt(v) + (.5 + c) * last, rng); j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), K - 1); o = np.clip(np.round(mu[r, j] + rng.normal(0, 4, n)), 1, 100); ch[:, t], G[:, t], P[:, t] = j, o, p; k = v[r, j] / (v[r, j] + 16); m[r, j] += k * (o - m[r, j]); v[r, j] *= 1 - k; m = .98 * m + 1; v = .98 ** 2 * v + 8; last[:] = 0; last[r, j] = 1; mu = np.clip(.98 * mu + 1 + rng.normal(0, 2.8, mu.shape), 1, 100)
    elif task in ("two-armed", "fan"):
        c0 = 0. if task == "fan" else 50.; mu = c0 + rng.normal(0, 10, (n, K)); drift = (rng.random((n, K)) < .5) * 1.; m, v = np.full((n, K), c0), np.full((n, K), 100.); a, b = z(.3), z(.5); scr = np.repeat(drift[:, None], T, 1)
        for t in range(T): p = pick(.1 * np.exp(a) * m + (.1 + .1 * b) * np.sqrt(v) + 1.0 * m / np.sqrt(v.sum(1, keepdims=True)) + .2 * np.arange(K), rng); j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), K - 1); o = np.round(mu[r, j] + rng.normal(0, 2, n)); ch[:, t], P[:, t] = j, p; G[:, t], L[:, t] = np.maximum(o, 0), np.maximum(-o, 0); k = v[r, j] / (v[r, j] + 4); m[r, j] += k * (o - m[r, j]); v[r, j] *= 1 - k; v = v + 16 * drift; mu = mu + 4 * drift * rng.normal(size=mu.shape)
    elif task == "horizon":
        H = np.tile([5, 10], n)[:n]; mu = rng.uniform(35, 65, (n, 1)) + np.array([[0, 1]]) * rng.choice([-20, -8, 8, 20], (n, 1)); ones = rng.integers(1, 4, n); order = rng.permuted(np.tile(np.arange(4), (n, 1)), axis=1); tot, cnt = np.zeros((n, K)), np.zeros((n, K)); a, b = z(.3), z(.5); t_ = np.arange(T)[None]; on = (t_ < H[:, None]) * 1.; score = on * (t_ >= 4); free = (H - 4)[:, None]; left = np.clip(free - np.maximum(t_ - 3, 0), 0, 6) / 6; before = np.clip(free - np.maximum(t_ - 4, 0), 0, 6) * on; scr = np.stack([before / 6, np.repeat(H[:, None] == 10, T, 1)], -1)
        for t in range(T):
            h = before[:, t:t + 1] / 6; p = pick((.25 - .12 * h) * np.exp(a) * tot / np.maximum(cnt, 1) + (-.3 + 1.5 * h + b) * np.sign(cnt[:, ::-1] - cnt) / 2, rng); j = np.where(order[:, t] < ones, 0, 1) if t < 4 else np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), K - 1); o = np.round(np.clip(mu[r, j] + rng.normal(0, 8, n), 1, 100)); ch[:, t], P[:, t] = j, p; G[:, t] = o * on[:, t]; tot[r, j] += o * on[:, t]; cnt[r, j] += on[:, t]
        ch = np.where(on > 0, ch, 0).astype(np.int32)
    else:
        q = rng.uniform(.1, .6, (n, 2, K)); W, X = np.zeros((n, K)), np.zeros((n, K)); a, b = z(.4), z(.8)
        for t in range(T): p = .85 * pick(W + X, rng) + .15 / K; j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), K - 1); w, l = (rng.random(n) < q[r, 0, j]) * 1., (rng.random(n) < q[r, 1, j]) * 1.; ch[:, t], G[:, t], L[:, t], P[:, t] = j, w, l, p; W0, X0 = W[r, j].copy(), X[r, j].copy(); W *= .7; X *= .7; W[r, j] = W0 + .3 * ((5 * np.exp(a[:, 0])) * w - W0); X[r, j] = X0 + 1 / (1 + np.exp(-b[:, 0])) * (-4 * l - X0); q = np.clip(q + rng.normal(0, .025, q.shape), .02, .9)
    s = np.sqrt((G[on > 0] ** 2 + L[on > 0] ** 2).mean()); f = lambda x: np.asarray(x, np.float32); reset = np.zeros((n, T)); reset[:, 0] = 1; d = dict(choice=ch, gain=f(G / s), loss=f(L / s), left=f(left), reset=f(reset), score=f(score), seen=f(on), n_options=K, batch=960 if per > 1 else 64, person=np.repeat(np.arange(people), per), cue=np.zeros((n, T), int))
    if scr is not None: d["screen"] = f(scr)
    return d, P
SIZES = {"bahrami": (300, 100, 100), "restless": (143, 48, 100), "two-armed": (143, 48, 100), "horizon": (143, 48, 100), "fan": (300, 100, 100), "four-losses": (180, 60, 100)}
def one(a):
    task, vary, name = a; rng = np.random.default_rng([94, list(OF).index(task), vary]); x, y, w = SIZES[task]; tr, va, (te, P) = made_up(task, x, rng, vary)[0], made_up(task, y, rng, vary)[0], made_up(task, w, rng, vary); true = -np.log(np.take_along_axis(P, te["choice"][..., None], -1)[..., 0]) * te["score"]; ch = np.log(te["n_options"]) * te["score"].sum()
    p = fit(name, tr, va, 1500, 2); l = M.losses(MODELS[name][0], p, te); return task, vary, name, (ch - l.sum()) / (ch - true.sum()), ch / te["score"].sum() - true.sum() / te["score"].sum()
def main():
    t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = True; jobs = [(t, v, n) for t in OF for v in (False, True) for n in models_of(t)]; got = {}
    with mp.get_context("spawn").Pool(min(len(jobs), max(2, (os.cpu_count() or 2) - 2))) as P:
        for i, (t, v, n, s, can) in enumerate(P.imap_unordered(one, jobs), 1): got[t, v, n] = s, can; print(f"  {i}/{len(jobs)} {t}, {n}: {s:.1%}", flush=True)
    say(f"Paper 4: does each standard model find its own rule? Made-up players, {time.strftime('%Y-%m-%d %H:%M')}. No person's data. Share of what the players' own rule predicts above chance."); say("Everyone the same: the model must find at least 98%. Everyone different: described; here the version with six kinds should do better in the long games.\n")
    for t in OF:
        say(f"{t} ({got[t, False, 'last outcome only'][1]:.3f} nats per choice to find)"); full = OF[t][-1]
        for n in models_of(t): a, b = got[t, False, n][0], got[t, True, n][0]; must = n == full; good = a >= .98; ok &= good or not must; say(f"    {n:38s} everyone the same {a:6.1%}   everyone different {b:6.1%}   " + ("PASS" if good else "FAIL" if must else "") * must)
    say(f"\n{(time.time() - t0) / 60:.0f} minutes. " + ("ALL CHECKS PASSED" if ok else "SOMETHING FAILED: do not use a model that fails")); out = os.path.join(ROOT, "output", "p4"); os.makedirs(out, exist_ok=True); open(os.path.join(out, "models_check.txt"), "w").write("\n".join(S) + "\n"); sys.exit(not ok)
if __name__ == "__main__": main()
