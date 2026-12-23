#!/usr/bin/env python3
"""Paper 4: how much must any mind carry, and is one rule enough? The measures, and a check of them on made-up players. Written December 23, 2026.

  floor     bits of information about the past that a person must have carried to each choice, whatever the mind inside:
                floor = (entropy of the person's OWN choice shares, counted within each cue on the screen) - (a model's loss on that person's choices)
            The model must not have seen the person. Both errors push the floor down: shares counted from few choices look less varied than they are,
            and a model that is not perfect predicts too little. So a better model can only raise it. It needs the person's own shares: with the
            group's shares, a person who always likes the left side looks like a person with a memory (see the check).
  enough    bits that a learner which predicts this well carries through its bottlenecks (script 80). The least memory that can play like people lies
            between floor and enough
  one rule  the trace model: every option has m copies of   estimate <- estimate + speed x (what just happened - estimate)
            Each copy has four weights, which say what it is fed (I was chosen, the gain, the loss, won or lost), and two speeds (chosen, not chosen; an
            option that is not chosen is fed nothing). An option's score is the sum of its copies. 6 numbers for a copy, m = 1 to 4
  ceiling   a standard recurrent network (GRU, 32 units) that may treat every option in its own way and remember anything
  share     (chance - model) / (chance - best model), in loss per choice, with an interval from 2,000 samples of the people
            how good is the compression? A high share does NOT show that the rule is right: in short games, wrong rules reach 95 to 99% (see the check)
  z         the summed difference between two models over its standard error, people as the units. Is something missing from the rule? If the ceiling
            beats the copies (z > 1.645), yes, however high the share is

  ~/.venvs/p4/bin/python scripts/86_p4_measures.py          # the check on made-up players; about 15 minutes. No person's data
Writes output/p4/measures_check.txt. Other scripts use the functions. Needs jax and numpy, and script 80.
"""
import functools, importlib.util, os, sys, time
import numpy as np
import jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BITS = 1 / np.log(2)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m

# ------------------------------------------------------------------ the one-rule model and the ceiling. Data as in script 80
def trace_init(key, m): a, b = jax.random.split(key); return dict(w=jax.random.normal(a, (m, 4)), chosen=jax.random.normal(b, (m,)), other=jnp.linspace(-3., 0., m))
def trace_run(p, d, K):
    f = lambda k: jnp.moveaxis(d[k], 0, 1); B = d["choice"].shape[0]; a, u = jax.nn.sigmoid(p["chosen"]), jax.nn.sigmoid(p["other"])
    def go(x, t):
        ch, gain, loss, reset, seen = t; x = jnp.where(reset[:, None, None] > 0, 0., x); one = jax.nn.one_hot(ch, K)[..., None]
        fed = jnp.stack([jnp.ones(B), gain, loss, jnp.sign(gain - loss)], -1) @ p["w"].T; new = x + one * a * (fed[:, None] - x) + (1 - one) * u * (0. - x)          # the rule, twice: fed what happened, or nothing
        return jnp.where(seen[:, None, None] > 0, new, x), x.sum(-1)
    _, s = jax.lax.scan(go, jnp.zeros((B, K, len(a))), tuple(f(k) for k in ("choice", "gain", "loss", "reset", "seen"))); return jnp.moveaxis(jax.nn.log_softmax(s), 0, 1)
def gru_init(key, K, hidden=32, extra=0):
    k = jax.random.split(key, 5); n = K + 2; g = lambda q, a, b: jax.random.normal(q, (a, b)) / np.sqrt(a); return dict(z=g(k[0], n + hidden, hidden), r=g(k[1], n + hidden, hidden), h=g(k[2], n + hidden, hidden), bz=jnp.zeros(hidden), br=jnp.zeros(hidden), bh=jnp.zeros(hidden), o=.1 * g(k[3], hidden + extra, 16), bo=jnp.zeros(16), q=.1 * g(k[4], 16, K), bq=jnp.zeros(K))
def gru_run(p, d, K):
    """d["screen"] (people x trials x numbers), if there: what is on the screen before the choice."""
    f = lambda k: jnp.moveaxis(d[k], 0, 1); B, T = d["choice"].shape; H = len(p["bz"]); scr = f("screen") if "screen" in d else jnp.zeros((T, B, 0))
    def go(s, t):
        ch, gain, loss, reset, seen, sc = t; s = jnp.where(reset[:, None] > 0, 0., s); out = jnp.tanh(jnp.concatenate([s, sc], -1) @ p["o"] + p["bo"]) @ p["q"] + p["bq"]
        x = jnp.concatenate([jax.nn.one_hot(ch, K), gain[:, None], loss[:, None]], -1); xs = jnp.concatenate([x, s], -1); z, r = jax.nn.sigmoid(xs @ p["z"] + p["bz"]), jax.nn.sigmoid(xs @ p["r"] + p["br"])
        new = (1 - z) * s + z * jnp.tanh(jnp.concatenate([x, r * s], -1) @ p["h"] + p["bh"]); return jnp.where(seen[:, None] > 0, new, s), out
    _, s = jax.lax.scan(go, jnp.zeros((B, H)), tuple(f(k) for k in ("choice", "gain", "loss", "reset", "seen")) + (scr,)); return jnp.moveaxis(jax.nn.log_softmax(s), 0, 1)

arrays = lambda d, idx: {k: jnp.asarray(v[idx]) for k, v in d.items() if isinstance(v, np.ndarray) and k not in ("person", "cue")}
@functools.partial(jax.jit, static_argnums=(0, 3))
def nll(run, p, d, K): return -jnp.take_along_axis(run(p, d, K), d["choice"][..., None], -1)[..., 0] * d["score"]
@functools.partial(jax.jit, static_argnums=(0, 5))
def adam(run, p, m, v, d, K, lr, i):
    l, g = jax.value_and_grad(lambda q: nll(run, q, d, K).sum() / d["score"].sum())(p); tm = jax.tree_util.tree_map; n = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(g))); g = tm(lambda x: x * jnp.minimum(1., 1. / (n + 1e-9)), g)
    m = tm(lambda a, b: .9 * a + .1 * b, m, g); v = tm(lambda a, b: .999 * a + .001 * b * b, v, g); return tm(lambda x, a, b: x - lr * (a / (1 - .9 ** i)) / (jnp.sqrt(b / (1 - .999 ** i)) + 1e-8), p, m, v), m, v, l
def losses(run, p, d, size=2048):
    """Loss of every choice (rows x trials), in nats; 0 where a choice is not scored."""
    return np.concatenate([np.asarray(nll(run, p, arrays(d, slice(a, a + size)), d["n_options"])) for a in range(0, len(d["choice"]), size)])
def mean_loss(run, p, d): return losses(run, p, d).sum() / d["score"].sum()
def fit(run, start, tr, va, steps, lr, seeds=3, every=100):
    """The best of several starts, judged on validation people; each start keeps its best moment."""
    best = (np.inf, None)
    for seed in range(seeds):
        p = start(jax.random.PRNGKey(seed)); z = jax.tree_util.tree_map(jnp.zeros_like, p); m, v = z, z; rng = np.random.default_rng([86, seed]); n = len(tr["choice"]); b = min(tr.get("batch", 64), n)
        for i in range(1, steps + 1):
            p, m, v, _ = adam(run, p, m, v, arrays(tr, np.sort(rng.choice(n, b, replace=False))), tr["n_options"], lr * min(1., 3 * (1 - (i - 1) / steps)), float(i))
            if i % every == 0 or i == steps:
                l = mean_loss(run, p, va)
                if l < best[0]: best = (l, p)
    return best
def fit_traces(tr, va, m, steps=2000, seeds=3): return fit(trace_run, lambda k: trace_init(k, m), tr, va, steps, .02, seeds)
def fit_gru(tr, va, steps=4000, seeds=3, hidden=32): e = tr["screen"].shape[-1] if "screen" in tr else 0; return fit(gru_run, lambda k: gru_init(k, tr["n_options"], hidden, e), tr, va, steps, 3e-3, seeds)

# ------------------------------------------------------------------ the measures
def per_person(x, d): return np.bincount(d["person"], x.sum(1), d["person"].max() + 1)
def own_entropy(d, cue=None):
    """Entropy (nats) of each person's own choice shares, counted within each cue. cue: rows x trials, whole numbers; None = no cue."""
    P, K = d["person"].max() + 1, d["n_options"]; cue = np.zeros_like(d["choice"]) if cue is None else cue; Q = cue.max() + 1; who = np.repeat(d["person"][:, None], cue.shape[1], 1); on = d["score"] > 0
    n = np.bincount((who[on] * Q + cue[on]) * K + d["choice"][on], minlength=P * Q * K).reshape(P, Q, K).astype(float); c = n.sum(-1); s = n / np.maximum(c[..., None], 1)
    return (c * -(s * np.log(np.maximum(s, 1e-300))).sum(-1)).sum(1) / c.sum(1)
def floor(loss, d, cue=None):
    """Bits per choice, one number for each person. loss: from losses()."""
    return BITS * (own_entropy(d, cue) - per_person(loss, d) / per_person(d["score"], d))
def mean_se(x): return x.mean(), x.std(ddof=1) / np.sqrt(len(x))
def share(model, best, d, chance=None, draws=2000, seed=86):
    """Share of what the best model predicts above chance, with a one-sided 95% bound on either side. People are resampled."""
    n = per_person(d["score"], d); a, b = per_person(model, d), per_person(best, d); c = n * np.log(d["n_options"]) if chance is None else per_person(chance, d); r = np.random.default_rng(seed).integers(0, len(n), (draws, len(n)))
    s = (c - a)[r].sum(1) / (c - b)[r].sum(1); return (c - a).sum() / (c - b).sum(), *np.quantile(s, [.05, .95])

def zscore(worse, better, d):
    """Paired, over people: is the second model better? (positive = yes)"""
    x = per_person(worse, d) - per_person(better, d); return x.sum() / (x.std(ddof=1) * np.sqrt(len(x)))

# ------------------------------------------------------------------ made-up players in two kinds of game
GAMES = {"short": dict(games=30, T=10, K=2, sizes=(150, 50, 100), text="30 games of 10 choices, two options, half of them drift (as in Fan et al. and in Witte et al.)"),
         "long": dict(games=1, T=150, K=4, sizes=(300, 100, 200), text="one game of 150 choices, four options that all drift (as in Bahrami & Navajas)")}
KINDS = {"one copy": "a value, speed .5", "three copies": "a value, a win count, and a wish to alternate", "slows down": "a value whose speed is 1/2, 1/3, 1/4 ... with every look at the option (not below .1)",
         "compares": "a value, and stays or leaves by how the outcome compares with its recent average over all options", "no memory": "each player has favorite places, and nothing is learned"}
RIGHT = ("one copy", "three copies"); WRONG = ("slows down", "compares")
def made_up(kind, people, rng, games=30, T=10, K=2, **_):
    n = people * games; mu = rng.normal(0, 1, (n, K)); drift = np.ones((n, K)) if T > 10 else rng.random((n, K)) < .5; Q = np.zeros((n, K)); W, C, N = Q.copy(), Q.copy(), Q.copy(); avg = np.zeros(n); r = np.arange(n); fav = np.repeat(rng.normal(0, 1.2, (people, K)), games, 0)
    ch, y, P = np.zeros((n, T), np.int32), np.zeros((n, T)), np.zeros((n, T, K)); stay = np.zeros((n, K))
    for t in range(T):
        z = {"one copy": 3 * Q, "slows down": 3 * Q, "three copies": 2 * Q + 1.5 * W - 1.2 * C, "compares": 2 * Q + stay, "no memory": fav}[kind]; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), K - 1)
        o = mu[r, j] + .1 * rng.normal(size=n); ch[:, t], y[:, t], P[:, t] = j, o, p; N[r, j] += 1; rate = np.maximum(1 / (N[r, j] + 1), .1) if kind == "slows down" else .5; Q[r, j] += rate * (o - Q[r, j])
        W *= .8; W[r, j] += .2 * np.sign(o); C *= .3; C[r, j] += .7; stay[:] = 0; stay[r, j] = 1.5 * (o - avg); avg += .3 * (o - avg); mu = mu * (.98 if T > 10 else 1) + .2 * drift * rng.normal(size=mu.shape)
    one = np.ones((n, T), np.float32); reset = 0 * one; reset[:, 0] = 1; s = np.sqrt((y ** 2).mean())
    return dict(choice=ch, gain=(np.maximum(y, 0) / s).astype(np.float32), loss=(np.maximum(-y, 0) / s).astype(np.float32), left=0 * one, reset=reset, score=one, seen=one, n_options=K, batch=640 if games > 1 else 64, person=np.repeat(np.arange(people), games)), P
def main():
    t0 = time.time(); S = []; ok = True; R = {}; H = lambda p: -(p * np.log(np.maximum(p, 1e-300))).sum(-1)
    def say(s=""): S.append(s); print(s, flush=True)
    def check(name, good, detail): nonlocal ok; ok &= bool(good); say(f"  {'PASS' if good else 'FAIL'}  {name}: {detail}")
    say(f"Paper 4, a check of the measures on made-up players, {time.strftime('%Y-%m-%d %H:%M')}. No person's data.")
    for g, G in GAMES.items():
        a, b, c = G["sizes"]; say(f"\nThe {g} game: {G['text']}. {a} players to learn from, {b} to choose with, {c} to test on")
        say(f"{'':13s} bits per choice                    share of what the player's own rule predicts, and z: does the ceiling (GRU) beat these copies?"); say(f"{'player':13s} {'truth':>6s} {'floor':>7s} {'by group':>9s}" + "".join(f"{f'{m} cop' + ('y' if m == 1 else 'ies'):>17s}" for m in (1, 2, 3, 4)) + f"{'ceiling':>10s}{'z, own rule against 4':>24s}")
        for i, kind in enumerate(KINDS):
            rng = np.random.default_rng([86, i, G["T"]]); tr, va, (te, P) = made_up(kind, a, rng, **G)[0], made_up(kind, b, rng, **G)[0], made_up(kind, c, rng, **G); true = -np.log(np.take_along_axis(P, te["choice"][..., None], -1)[..., 0]); long = g == "long"
            pm = np.stack([np.bincount(te["person"], P[..., k].mean(1)) for k in range(G["K"])], 1) / G["games"]; truth = BITS * (H(pm).mean() - H(P).mean()); T = [losses(trace_run, fit_traces(tr, va, m, 1200, 2)[1], te) for m in (1, 2, 3, 4)]; U = losses(gru_run, fit_gru(tr, va, 2500, 1)[1], te)
            best = min(T + [U], key=lambda l: l.mean()); f = mean_se(floor(best, te)); q = np.bincount(te["choice"].ravel()) / te["choice"].size; by = BITS * (H(q) - best.mean()); r = dict(truth=truth, floor=f, by=by)
            if kind != "no memory": r.update(share=[share(x, true, te) for x in T + [U]], z=[zscore(x, U, te) for x in T], own=[zscore(x, true, te) for x in T])
            R[g, kind] = r; say(f"{kind:13s} {truth:6.3f} {f[0]:7.3f} {by:9.3f}" + ("".join(f"{100 * x[0]:8.1f}% {z:6.1f} " for x, z in zip(r["share"], r["z"])) + f"{100 * r['share'][4][0]:9.1f}%{r['own'][3]:24.1f}" if "z" in r else "   nothing to find"))
    say(); [say(f"  {k}: {v}") for k, v in KINDS.items()]; say(); L = [r for (g, k), r in R.items() if k != "no memory"]; O = [r for (g, k), r in R.items() if k == "no memory"]
    check("the floor is never above the truth", all(r["floor"][0] - 2 * r["floor"][1] <= r["truth"] for r in R.values()), f"largest excess {max(r['floor'][0] - r['truth'] for r in R.values()):+.3f} bits"); check("the floor finds most of what is there", all(r["floor"][0] > .8 * r["truth"] for r in L), f"smallest share {min(r['floor'][0] / r['truth'] for r in L):.0%}")
    check("no memory, no floor", all(r["floor"][0] < .02 for r in O), ", ".join(f"{r['floor'][0]:+.3f}" for r in O) + " bits; with the group's shares it would be " + ", ".join(f"{r['by']:+.3f}" for r in O))
    check("the copies find a player who follows the rule", all(R[g, "one copy"]["share"][0][0] > .98 and R[g, "three copies"]["share"][2][0] > .98 for g in GAMES), "; ".join(f"{g}: one copy {R[g, 'one copy']['share'][0][0]:.1%}, three copies {R[g, 'three copies']['share'][2][0]:.1%}" for g in GAMES))
    check("no false alarm: the ceiling does not beat the right number of copies", all(R[g, "one copy"]["z"][0] < 1.645 and R[g, "three copies"]["z"][2] < 1.645 for g in GAMES), "; ".join(f"{g}: z {R[g, 'one copy']['z'][0]:.1f} and {R[g, 'three copies']['z'][2]:.1f}" for g in GAMES))
    say("\nCan the test say no? These two players break the one rule. Up to 4 copies:")
    for g in GAMES:
        for k in WRONG: r = R[g, k]; m = int(np.argmax([x[0] for x in r["share"][:4]])); say(f"  {g:5s} {k:11s} share {r['share'][m][0]:.1%}; the ceiling beats them with z = {min(r['z']):.1f} -> " + ("seen" if min(r["z"]) > 1.645 else "MISSED: with this game and this many people, a pass would not show that the rule is right"))
    say("\nWhat paper 5 could detect (80% power, one-sided 5%): " + "; ".join(f"{n} people, r = {2.4865 / np.sqrt(n - 3):.2f}" for n in (985, 175, 169, 47)) + f"; 44 against 88 people, d = {2.4865 * np.sqrt(1 / 44 + 1 / 88):.2f}"); say(f"\n{(time.time() - t0) / 60:.0f} minutes. " + ("ALL CHECKS PASSED" if ok else "SOMETHING FAILED"))
    out = os.path.join(ROOT, "output", "p4"); os.makedirs(out, exist_ok=True); open(os.path.join(out, "measures_check.txt"), "w").write("\n".join(S) + "\n"); sys.exit(not ok)
if __name__ == "__main__": main()
