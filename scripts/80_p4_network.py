#!/usr/bin/env python3
"""Paper 4: the option-wise DisRNN, one learner for any number of options. Written December 22, 2026.

A disentangled recurrent network (after Miller et al., 2023) with one change: every option has its own small state, and one update
rule is shared by all options. So the same network plays 2 or 4 options, and naming the options in another order only renames the
predictions. (Miller et al.'s released code gives each option its own rules; this is new code, in plain JAX.)

  state          h: D numbers for each option.  g: E numbers for the whole task (the global state)
  choice         score of option k = S(h_k, g), one rule S for all options; p = softmax(scores)
  after a trial  each number i of h_k moves toward a target:  h <- (1 - w) h + w u,  where (u, w) = U_i(was k chosen, gain, loss, choices
                 left, h_k, g); U_i is a small network, shared by all options. g moves the same way, from the outcome, the state of the
                 chosen option and g itself
  bottlenecks    every number of h and g, and every input of every U_i, is multiplied by m and gets noise of size s before it is used. That
                 costs information: KL = (m x)^2/2 + (s^2 - 1)/2 - log s. A bottleneck that is not worth its price closes (m = 0, s = 1)
  loss           minus the log-probability of the choices, per choice, + beta x information, per trial (averaged over options)
What stays open is what the network says people carry from trial to trial, and what they update it with.

Data are a dict of arrays, people x trials: choice (0..K-1), gain and loss (both >= 0, scaled), left (choices left, scaled; 0 if not told),
reset (1 = new options from this trial on), score (1 = count this choice; 0 for forced, missed and padded trials), seen (1 = the outcome was
shown and is learned from); n_options; and, if wanted, batch = rows in one training step
(64 if not given; more where a row is one short game and not a whole person).

Changed December 29, 2026, before the registration (Alejandro found it): a trial on which nothing was seen (a missed choice, an empty trial at the
end of a short game) now leaves h and g exactly as they were, and has no price. Before, they still went through the bottleneck (times m, plus
noise in training), and such trials counted in the average price. Games without such trials are not affected.

  ~/.venvs/p4/bin/python scripts/80_p4_network.py          # the checks, then a timing test (made-up players only; about 2 minutes)
Writes output/p4/network_check.txt. Needs jax and numpy.
"""
import functools, os, platform, sys, time
import numpy as np
import jax, jax.numpy as jnp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS = dict(D=4, E=2, hidden=8, lr=5e-3, batch=64, steps=3000, warmup=750)
IN = ["chosen", "gain", "loss", "left"]                                   # inputs of an option's update, before h and g
GIN = ["gain", "loss", "left"]                                            # inputs of the global update, before the chosen option's h and g

# ------------------------------------------------------------------ the network
def init(key, D=4, E=2, hidden=8, **_):
    k = iter(jax.random.split(key, 20)); H = hidden
    def net(n, a, b): return dict(w1=jax.random.normal(next(k), (n, a, H)) / np.sqrt(a), b1=jnp.zeros((n, H)), w2=jax.random.normal(next(k), (n, H, H)) / np.sqrt(H), b2=jnp.zeros((n, H)),
                                  w3=.1 * jax.random.normal(next(k), (n, H, b)), b3=jnp.zeros((n, b)))
    open_ = lambda *s: dict(m=jnp.ones(s), s=jnp.full(s, -3.0))                 # bottlenecks start open: noise exp(-3)
    return dict(h0=jnp.zeros(D), g0=jnp.zeros(E), U=net(D, 4 + D + E, 2), V=net(E, 3 + D + E, 2), S=net(1, D + E, 1),
                bh=open_(D), bg=open_(E), bU=open_(D, 4 + D + E), bV=open_(E, 3 + D + E))
def mlp(p, x):                                                            # x: ... x n x a, one network for each of n
    a = jnp.tanh(jnp.einsum("...na,nah->...nh", x, p["w1"]) + p["b1"]); a = jnp.tanh(jnp.einsum("...na,nah->...nh", a, p["w2"]) + p["b2"]); return jnp.einsum("...na,nah->...nh", a, p["w3"]) + p["b3"]
def squeeze(b, x, key, noise):
    """The value after the bottleneck, and the information it costs (nats)."""
    s = jnp.exp(b["s"]); y = b["m"] * x; kl = .5 * (y ** 2 + s ** 2 - 1) - b["s"]
    return (y + s * jax.random.normal(key, x.shape) if noise else y), kl
def step(p, state, inp, key, noise):
    """One trial for one batch: scores before the choice, then the update. state: h (B x K x D), g (B x E)."""
    h, g = state; ch, gain, loss, left, reset, seen = inp; B, K, D = h.shape; k = jax.random.split(key, 4) if noise else [None] * 4
    h = jnp.where(reset[:, None, None] > 0, p["h0"], h); g = jnp.where(reset[:, None] > 0, p["g0"], g)
    was_h, was_g = h, g; h, klh = squeeze(p["bh"], h, k[0], noise); g, klg = squeeze(p["bg"], g, k[1], noise)
    gk = jnp.broadcast_to(g[:, None], (B, K, g.shape[-1])); scores = mlp(p["S"], jnp.concatenate([h, gk], -1)[..., None, :])[..., 0, 0]
    one = jax.nn.one_hot(ch, K); f = lambda v: jnp.broadcast_to(v[:, None], (B, K))
    x = jnp.concatenate([jnp.stack([one, f(gain), f(loss), f(left)], -1), h, gk], -1); x, klU = squeeze(p["bU"], jnp.broadcast_to(x[..., None, :], x.shape[:-1] + (D, x.shape[-1])), k[2], noise)
    o = mlp(p["U"], x); w = jax.nn.sigmoid(o[..., 1]); hn = (1 - w) * h + w * o[..., 0]
    hc = jnp.einsum("bk,bkd->bd", one, h); y = jnp.concatenate([jnp.stack([gain, loss, left], -1), hc, g], -1); y, klV = squeeze(p["bV"], jnp.broadcast_to(y[:, None], (B, g.shape[-1], y.shape[-1])), k[3], noise)
    o = mlp(p["V"], y); w = jax.nn.sigmoid(o[..., 1]); gn = (1 - w) * g + w * o[..., 0]
    sn = seen[:, None]; hn = jnp.where(sn[..., None] > 0, hn, was_h); gn = jnp.where(sn > 0, gn, was_g)          # nothing seen: nothing changes
    return (hn, gn), (scores, (klh.mean(1), klg, klU.mean(1), klV), (h, g))
def counts(d):
    """1 for every trial on which something was seen or is predicted; 0 for missed and empty trials."""
    return jnp.maximum(d["seen"], d["score"]) if "score" in d else d["seen"]
@functools.partial(jax.jit, static_argnums=(2, 4))
def run(p, d, K, key, noise):
    """All trials. Returns log-probabilities (B x T x K), information per bottleneck (averaged over the trials that count and people), the states."""
    B, T = d["choice"].shape; s0 = (jnp.broadcast_to(p["h0"], (B, K, len(p["h0"]))), jnp.broadcast_to(p["g0"], (B, len(p["g0"])))); keys = jax.random.split(key, T)
    seq = tuple(jnp.moveaxis(d[k], 0, 1) for k in ("choice", "gain", "loss", "left", "reset", "seen"))
    _, (sc, kl, st) = jax.lax.scan(lambda s, a: step(p, s, a[0], a[1], noise), s0, (seq, keys))
    on = jnp.moveaxis(counts(d), 0, 1) > 0; mean = lambda k: jnp.where(on.reshape(on.shape + (1,) * (k.ndim - 2)), k, 0.).sum((0, 1)) / on.sum()
    return jnp.moveaxis(jax.nn.log_softmax(sc), 0, 1), [mean(k) for k in kl], [jnp.moveaxis(s, 0, 1) for s in st]
def objective(p, d, K, key, beta):
    lp, kl, _ = run(p, d, K, key, True); ll = jnp.take_along_axis(lp, d["choice"][..., None], -1)[..., 0]
    return -(ll * d["score"]).sum() / d["score"].sum() + beta * sum(k.sum() for k in kl)

# ------------------------------------------------------------------ training
@functools.partial(jax.jit, static_argnums=(4,))
def adam(p, m, v, d, K, key, beta, lr, i):
    l, g = jax.value_and_grad(objective)(p, d, K, key, beta); n = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(g))); c = jnp.minimum(1., 1. / (n + 1e-9)); tm = jax.tree_util.tree_map
    g = tm(lambda x: x * c, g); m = tm(lambda a, b: .9 * a + .1 * b, m, g); v = tm(lambda a, b: .999 * a + .001 * b * b, v, g)
    return tm(lambda x, a, b: x - lr * (a / (1 - .9 ** i)) / (jnp.sqrt(b / (1 - .999 ** i)) + 1e-8), p, m, v), m, v, l
def take(d, idx): return {k: jnp.asarray(v[idx]) for k, v in d.items() if k not in ("n_options", "batch")}
def loss_of(p, d, size=256):
    """Minus the log-probability per scored choice, without noise."""
    s = n = 0.; size = max(size, 4 * d.get("batch", 1))
    for a in range(0, len(d["choice"]), size):
        b = take(d, slice(a, a + size)); lp, _, _ = run(p, b, d["n_options"], jax.random.PRNGKey(0), False); s += float((jnp.take_along_axis(lp, b["choice"][..., None], -1)[..., 0] * b["score"]).sum()); n += float(b["score"].sum())
    return -s / n
def train(train_sets, valid_sets, beta, seed=0, log=None, every=500, **over):
    """Train on one or more tasks at once (each step takes one task in turn). beta rises from 0 over the warmup. Keeps the weights at the last step, as Miller et al. do: early
    weights predict as well but have not closed their bottlenecks yet."""
    o = {**SETTINGS, **over}; key = jax.random.PRNGKey(seed); key, k = jax.random.split(key); p = init(k, **o); z = jax.tree_util.tree_map(jnp.zeros_like, p); m, v = z, z; rng = np.random.default_rng([80, seed]); hist = []
    for i in range(1, o["steps"] + 1):
        d = train_sets[i % len(train_sets)]; idx = np.sort(rng.choice(len(d["choice"]), min(d.get("batch", o["batch"]), len(d["choice"])), replace=False)); key, k = jax.random.split(key)
        lr = o["lr"] * min(1., 4 * (1 - (i - 1) / o["steps"]))                                      # full speed for three quarters, then down to zero
        p, m, v, l = adam(p, m, v, take(d, idx), d["n_options"], k, beta * min(1., i / o["warmup"]), lr, float(i))
        if i % every == 0 or i == o["steps"]:
            hist.append((i, float(l), [loss_of(p, s) for s in valid_sets]))
            if log: log(f"  step {i}: objective {hist[-1][1]:.4f}, validation loss " + ", ".join(f"{x:.4f}" for x in hist[-1][2]))
    return p, hist
def information(p, d, size=256):
    """Information through every bottleneck on data, in nats per trial: h (D), g (E), inputs of the option updates (D x inputs), of the global updates (E x inputs)."""
    out, n = None, 0; size = max(size, 4 * d.get("batch", 1))
    for a in range(0, len(d["choice"]), size): b = take(d, slice(a, a + size)); _, kl, _ = run(p, b, d["n_options"], jax.random.PRNGKey(0), False); w = float((counts(b) > 0).sum()); out = [np.asarray(k) * w for k in kl] if out is None else [x + np.asarray(k) * w for x, k in zip(out, kl)]; n += w
    return [x / n for x in out]

# ------------------------------------------------------------------ checks and timing, on made-up players
def toy(n, T, K, rng, rate=.3, beta=5.):
    """Delta-rule players with one setting: a value for each option, learned from a drifting payoff."""
    ch, gain, lp = np.zeros((n, T), np.int32), np.zeros((n, T), np.float32), 0.
    for i in range(n):
        Q = np.full(K, .5); m = rng.uniform(.2, .8, K)
        for t in range(T): q = np.exp(beta * (Q - Q.max())); q /= q.sum(); j = rng.choice(K, p=q); lp += np.log(q[j]); r = np.clip(m[j] + .05 * rng.normal(), 0, 1); ch[i, t], gain[i, t] = j, r; Q[j] += rate * (r - Q[j]); m = np.clip(.98 * m + .01 + .03 * rng.normal(size=K), 0, 1)
    one = np.ones((n, T), np.float32); reset = np.zeros((n, T), np.float32); reset[:, 0] = 1
    return dict(choice=ch, gain=gain, loss=0 * gain, left=0 * gain, reset=reset, score=one, seen=one, n_options=K), -lp / (n * T)
def main():
    S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4 network check, {time.strftime('%Y-%m-%d %H:%M')}; jax {jax.__version__}, {platform.platform()}, {os.cpu_count()} cores")
    rng = np.random.default_rng(1); d4, _ = toy(24, 40, 4, rng); d2, _ = toy(24, 40, 2, rng); p = init(jax.random.PRNGKey(3)); p = jax.tree_util.tree_map(lambda x: x + .3 * jax.random.normal(jax.random.PRNGKey(x.size), x.shape), p); f = lambda d: np.asarray(run(p, take(d, slice(None)), d["n_options"], jax.random.PRNGKey(0), False)[0]); ok = True
    def check(name, good, detail): nonlocal ok; ok &= bool(good); say(f"  {'PASS' if good else 'FAIL'}  {name}: {detail}")
    a = f(d4); perm = np.array([2, 0, 3, 1]); b = f({**d4, "choice": np.argsort(perm)[d4["choice"]].astype(np.int32)}); check("other names for the options", np.abs(a[..., perm] - b).max() < 1e-4, f"largest change {np.abs(a[..., perm] - b).max():.1e}")
    a2 = f(d2); check("the same weights play 2 and 4 options", a2.shape[-1] == 2 and np.allclose(np.exp(a2).sum(-1), 1, atol=1e-5), f"shapes {a2.shape} and {a.shape}")
    cut = {k: (v[:, :25] if k != "n_options" else v) for k, v in d4.items()}; check("later trials do not change earlier predictions", np.abs(f(cut) - a[:, :25]).max() < 1e-5, f"largest change {np.abs(f(cut) - a[:, :25]).max():.1e}")
    r = {k: (np.concatenate([v, v], 1) if k != "n_options" else v) for k, v in d4.items()}; check("a reset forgets everything", np.abs(f(r)[:, 40:] - a).max() < 1e-5, f"largest change {np.abs(f(r)[:, 40:] - a).max():.1e}")
    h = {**d4, "seen": np.where(np.arange(40) == 10, 0, 1)[None].repeat(24, 0).astype(np.float32)}; g_ = {**h, "gain": np.where(np.arange(40) == 10, 9., h["gain"]).astype(np.float32)}; check("a hidden outcome changes nothing", np.abs(f(h) - f(g_)).max() < 1e-6, f"largest change {np.abs(f(h) - f(g_)).max():.1e}")
    gap = lambda v, x: np.insert(v, [12, 12, 30], x, 1); hole = {k: (gap(v, 0) if k != "n_options" else v) for k, v in d4.items()}; fh = np.delete(f(hole), [12, 13, 32], 1); check("a missed trial changes nothing", np.abs(fh - a).max() < 1e-5, f"largest change {np.abs(fh - a).max():.1e}")
    pad = {k: (np.concatenate([v, 0 * v], 1) if k != "n_options" else v) for k, v in d4.items()}; dif = max(np.abs(x - y).max() for x, y in zip(information(p, pad), information(p, d4))); check("empty trials at the end have no price", dif < 1e-4, f"largest change {dif:.1e} nats")
    q = {**p, "bh": dict(m=0 * p["bh"]["m"], s=0 * p["bh"]["s"]), "bg": dict(m=0 * p["bg"]["m"], s=0 * p["bg"]["s"])}; u = np.asarray(run(q, take(d4, slice(None)), 4, jax.random.PRNGKey(0), False)[0]); inf = information(q, d4); check("closed bottlenecks: equal chances, no information", np.abs(u + np.log(4)).max() < 1e-5 and abs(inf[0]).max() < 1e-6, f"largest information {abs(inf[0]).max():.1e}")
    say("\nA short training on delta-rule players (600 people, 150 trials, 4 options)"); tr, _ = toy(600, 150, 4, rng); va, truth = toy(200, 150, 4, rng); t0 = time.time(); pp, hist = train([tr], [va], beta=1e-3, steps=600, warmup=100, every=200, log=say); sec = (time.time() - t0) / 600
    share = (np.log(4) - hist[-1][2][0]) / (np.log(4) - truth); say(f"  chance {np.log(4):.4f}, the players' own rule {truth:.4f}: the network has found {100 * share:.0f}% of what can be predicted"); check("it learns", share > .7, f"{100 * share:.0f}% after 600 steps")
    say(f"\nTiming: {1000 * sec:.0f} milliseconds per training step (64 people x 150 trials) with one job running. {SETTINGS['steps']} steps: about {sec * SETTINGS['steps'] / 60:.0f} minutes for one network"); say("\n" + ("ALL CHECKS PASSED" if ok else "SOMETHING FAILED: do not use this network"))
    f = os.path.join(ROOT, "output", "p4", "network_check.txt"); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w").write("\n".join(S) + "\n"); sys.exit(not ok)
if __name__ == "__main__": main()
