#!/usr/bin/env python3
"""Paper 4, exploration: what kind of thing is momentum? Written December 27, 2026, before it was run. Two questions, in games that people have already played (training and validation people only).

  1  What feeds it? In the Horizon game the computer makes the first four picks. Their order is not the player's doing. If a person stays more after the computer repeated an option, the count holds what
     HAPPENED. If only own picks feed it, it is about what the person DID, or about a state that the person is in
       a  as an experiment: games in which both options were shown twice. The last pick is a repeat in some orders and not in others (1 1 2 2 has two repeats, 1 2 1 2 none). How often does the first
          own pick stay with the last one shown? Which option it is, how often it was shown and what it paid are balanced. A trace of past picks for each option (it is in the one rule too) could
          also make this difference; b takes that out
       b  as models: four copies of the one rule + side + the number of choices left, with momentum fed by own picks only, or by all picks
  2  Does it last? In Fan's game and Witte's two-armed game, new options come after every ten picks. If momentum is a state of the person, it goes on into the next game, with options never seen before
       a  is staying at the second pick of a game (the first at which one can stay) linked to staying in the second half of the game before, within a person? And to earlier games? Each person's mean and
          the mean of each game number are taken out first, so that neither a person's style nor a slow change over the session counts
       b  as models: momentum that starts anew in every game, or keeps a share of its count (carry: 0 = nothing, 1 = everything)
The models have one setting for everyone, are fitted to training people and judged on validation people; three starts. A part wins as in H6b: z > 1.645 and at least a quarter of a percent more of what
can be predicted.

  ~/.venvs/p4/bin/python scripts/106_p4_momentum_kind.py check      # made-up players: does each answer come out right?
  ~/.venvs/p4/bin/python scripts/106_p4_momentum_kind.py            # the people
Writes output/p4/momentum_kind/. Needs scripts 86, 93 and 95.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import importlib.util, itertools, multiprocessing as mp, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "output", "p4", "momentum_kind"); CORES = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); BAR = .0025
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
E = load("p4explore", "95_p4_explore.py"); M, jax, jnp = E.M, E.jax, E.jnp; sg = jax.nn.sigmoid; F = {}

# ------------------------------------------------------------------ the models: script 95's, plus a momentum that can be fed and carried over in other ways
def stays(d, K, pace, start, carry, every):
    """S before each pick, and the option picked last in this game. every: 1 = all picks count, 0 = own picks only."""
    f = lambda k: jnp.moveaxis(d[k], 0, 1); B = d["choice"].shape[0]; one = jnp.eye(K)
    def go(s, t):
        S, last = s; ch, reset, seen, own = t; r = reset > 0; S = jnp.where(r, carry * S + (1 - carry) * start, S); last = jnp.where(r[:, None], 0., last); me = one[ch]; on = (seen > 0) & (last.sum(-1) > 0) & ((own > 0) | (every > 0)); return (jnp.where(on, S + pace * ((me * last).sum(-1) - S), S), jnp.where(seen[:, None] > 0, me, last)), (S, last)
    _, (S, last) = jax.lax.scan(go, (jnp.full(B, start), jnp.zeros((B, K))), (f("choice"), f("reset"), f("seen"), f("score"))); return jnp.moveaxis(S, 0, 1), jnp.moveaxis(last, 0, 1)
def runner(every, keep):
    def run(p, d, K):
        q = {k: v for k, v in p.items() if k != "mo"}; lp = E.run(q, d, K)
        if "mo" not in p: return lp
        pull, pace, start, carry = p["mo"]; S, last = stays(d, K, sg(pace), sg(start), sg(carry) if keep else 0., every); return jax.nn.log_softmax(lp + pull * S[..., None] * last)
    return run
RUNS = {"own": runner(0, False), "all": runner(1, False), "carry": runner(0, True), "none": runner(0, False)}; START = jnp.array([0., -1.4, -3., -1.])
def job(a):
    task, kind, s, steps, parts = a; tr, va = F[task]; K = tr["n_options"]; run = RUNS[kind]; init = lambda k: {**E.with_parts(M.trace_init(jax.random.fold_in(k, s), 4), parts, K), **({} if kind == "none" else {"mo": START})}; p = M.fit(run, init, tr, va, steps, .02, 1)[1]; l = np.asarray(M.losses(run, p, va), float); jax.clear_caches(); return (task, kind), l, np.asarray(p["mo"], float) if "mo" in p else None
def contest(jobs, data):
    got = {}
    with mp.get_context("spawn").Pool(min(CORES, len(jobs)), initializer=ready, initargs=(data,)) as P:
        for i, (k, l, p) in enumerate(P.imap_unordered(job, jobs), 1):
            if k not in got or l.sum() < got[k][0].sum(): got[k] = (l, p)
            print(f"  {i}/{len(jobs)} models", flush=True)
    return got
def ready(data): F.update(data)
def line(name, a, b, d, say, w=None):
    """b against a (losses). w: only these choices."""
    w = np.ones(a.shape) if w is None else w; x = np.bincount(d["person"], ((a - b) * w).sum(1)); z = x.sum() / (x.std(ddof=1) * np.sqrt(len(x))); can = (np.log(d["n_options"]) * d["score"] * w).sum() - np.minimum((a * w).sum(), (b * w).sum()); win = bool(z > 1.645 and x.sum() >= BAR * can); say(f"    {name:66s}{x.sum():+9.1f}{z:7.1f}{100 * x.sum() / can:+9.2f}%{'   WINS' if win else ''}"); return z, win
def z_of(x): return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))

# ------------------------------------------------------------------ 1: what feeds it?
def forced(d, say):
    c, y, who = d["choice"][:, :4], d["gain"][:, :4] - d["loss"][:, :4], d["person"]; two = (c == 0).sum(1) == 2; rep = (c[:, 1:] == c[:, :-1]).sum(1); last = c[:, 3]; first = d["choice"][:, 4]; stay = first == last; diff = np.array([y[i][c[i] == last[i]].mean() - y[i][c[i] != last[i]].mean() if two[i] else 0 for i in range(len(c))]); n = who.max() + 1; m = {}
    say("  a  Both options shown twice. Repeats in the computer's four picks, and how often the first own pick stays with the last one shown")
    for k in (0, 1, 2): w = two & (rep == k); a, b = np.bincount(who[w], minlength=n), np.bincount(who[w], stay[w], n); m[k] = np.where(a > 0, b / np.maximum(a, 1), np.nan); say(f"     {k} repeats ({['1 2 1 2', '1 2 2 1', '1 1 2 2'][k]}): {int(w.sum()):6d} games, stays {stay[w].mean():.1%}; the last option had paid {diff[w].mean():+.3f} more than the other (should be about 0)")
    x = m[2] - m[0]; x = x[np.isfinite(x)]; z = z_of(x); say(f"     two repeats against none: {x.mean():+.1%} (SE {x.std(ddof=1) / np.sqrt(len(x)):.1%}), z {z:.1f}, {len(x)} people"); return x.mean(), z
def both(tr, va): n = tr["person"].max() + 1; return {k: (np.concatenate([tr[k], va[k] + (n if k == "person" else 0)]) if isinstance(tr[k], np.ndarray) else tr[k]) for k in ("choice", "gain", "loss", "person")}
def feeds(data, steps, starts, say):
    tr, va = data; say(f"\n1  What feeds momentum? Horizon game, {tr['person'].max() + 1} people to fit, {va['person'].max() + 1} to judge"); eff = forced(both(tr, va), say); got = contest([("horizon", k, s, steps, ("side", "told")) for k in ("none", "own", "all") for s in starts], {"horizon": data}); L = {k: got["horizon", k] for k in ("none", "own", "all")}; first = np.zeros(va["score"].shape); first[:, 4] = 1; later = 1 - first
    say(f"  b  Models{'':63s}{'gain':>9s}{'z':>7s}{'of what can be predicted':>26s}"); r = {"own": line("momentum fed by own picks, against none", L["none"][0], L["own"][0], va, say), "all": line("momentum fed by all picks, against none", L["none"][0], L["all"][0], va, say), "all over own": line("fed by all picks, against own picks only", L["own"][0], L["all"][0], va, say)}; r["first"] = line("the same, first own pick of a game only", L["own"][0], L["all"][0], va, say, first); line("the same, later picks", L["own"][0], L["all"][0], va, say, later)
    for k in ("own", "all"): p = L[k][1]; say(f"     fed by {k + ' picks:':12s} pull {p[0]:+.2f}, speed {float(sg(p[1])):.2f}, count at the start of a game {float(sg(p[2])):.2f}")
    return eff, r

# ------------------------------------------------------------------ 2: does it last?
def by_person(d, games=30, T=10):
    """One row for each person: all games one after the other, in the order they were played."""
    n = d["person"].max() + 1; assert (d["person"] == np.repeat(np.arange(n), games)).all(); r = {k: v.reshape(n, games * T, *v.shape[2:]) for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 2}; r["reset"] = np.tile(np.eye(T)[0], games)[None].repeat(n, 0).astype(np.float32); return dict(r, n_options=d["n_options"], batch=32, person=np.arange(n))
def link(d, say, games=30, T=10):
    c = d["choice"].reshape(-1, games, T); st = (c[..., 1:] == c[..., :-1]) * 1.; a, b = st[..., 4:].mean(-1), st[..., 0]; out = {}; say("  a  Link between staying in the second half of a game and staying at the second pick of a later game, within people")
    for k in (1, 2, 3, 5, 10): x, y = a[:, :-k], b[:, k:]; x = x - x.mean(0); y = y - y.mean(0); x = x - x.mean(1, keepdims=True); y = y - y.mean(1, keepdims=True); s = (x * y).sum(1); out[k] = ((x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum()), z_of(s)); say(f"     {k:2d} game{'s' if k > 1 else ' '} later: {out[k][0]:+.3f}, z {out[k][1]:.1f}")
    say("     (With the person's own mean taken out, no link at all gives a little below zero)"); return out
def lasts(name, data, steps, starts, say):
    tr, va = (by_person(d) for d in data); say(f"\n2  Does momentum go on into the next game? {name}: {len(tr['choice'])} people to fit, {len(va['choice'])} to judge, 30 games of 10 picks"); all_ = {"choice": np.concatenate([tr["choice"], va["choice"]])}; out = link(all_, say); got = contest([(name, k, s, steps, ("side", "lapses")) for k in ("none", "own", "carry") for s in starts], {name: (tr, va)}); L = {k: got[name, k] for k in ("none", "own", "carry")}
    say(f"  b  Models{'':63s}{'gain':>9s}{'z':>7s}{'of what can be predicted':>26s}"); r = {"own": line("momentum that starts anew in every game, against none", L["none"][0], L["own"][0], va, say), "carry": line("momentum that may go on, against starting anew", L["own"][0], L["carry"][0], va, say)}; p, q = L["own"][1], L["carry"][1]; say(f"     anew: pull {p[0]:+.2f}, speed {float(sg(p[1])):.2f}, start {float(sg(p[2])):.2f};   may go on: pull {q[0]:+.2f}, speed {float(sg(q[1])):.2f}, start {float(sg(q[2])):.2f}, carry {float(sg(q[3])):.2f}"); return out, r, float(sg(q[3]))

# ------------------------------------------------------------------ made-up players
def players(n, games, kind, rng, forced_=False, T=10):
    """Two options, new in every game; a value, and momentum of the given kind: none, own, all, carry."""
    N_ = n * games; ch, y = np.zeros((n, games, T), int), np.zeros((n, games, T)); S = np.full(n, .3); r = np.arange(n); orders = np.array(list(itertools.product((0, 1), repeat=4))); orders = orders[(orders.sum(1) > 0) & (orders.sum(1) < 4)]
    for g in range(games):
        mu = rng.normal(0, 1, (n, 2)); Q = np.zeros((n, 2)); last = np.zeros((n, 2)); S = S if kind == "carry" else np.full(n, .3); fo = orders[rng.integers(0, len(orders), n)]
        for t in range(T):
            z = 2 * Q + (0 if kind == "none" else 4 * (S - .3)[:, None] * last); p = 1 / (1 + np.exp(z[:, 0] - z[:, 1])); own = not (forced_ and t < 4); j = (rng.random(n) < p).astype(int) if own else fo[:, t]; o = mu[r, j] + .5 * rng.normal(size=n)
            if t and (own or kind == "all"): S = S + .3 * (last[r, j] - S)
            ch[:, g, t], y[:, g, t] = j, o; Q[r, j] += .5 * (o - Q[r, j]); last = np.eye(2)[j]
    f = lambda v: v.reshape(N_, T).astype(np.float32); one = np.ones((N_, T), np.float32); score = one.copy(); reset = 0 * one; reset[:, 0] = 1; left = 0 * one
    if forced_: score[:, :4] = 0
    s = np.sqrt((y ** 2).mean()); return dict(choice=ch.reshape(N_, T).astype(np.int32), gain=np.maximum(f(y), 0) / s, loss=np.maximum(-f(y), 0) / s, left=left, reset=reset, score=score, seen=one, n_options=2, batch=640, person=np.repeat(np.arange(n), games))
def check(say):
    ok = True; say("Check on made-up players (no person's data)"); st = 700
    def verdict(name, good): nonlocal ok; ok &= bool(good); say(f"  {'PASS' if good else 'FAIL'}  {name}")
    for kind, want in (("own", False), ("all", True)): say(f"\n--- players whose momentum is fed by {kind} picks"); rng = np.random.default_rng([106, len(kind)]); eff, r = feeds((players(100, 40, kind, rng, True), players(50, 40, kind, rng, True)), st, (0,), say); verdict("all picks win over own picks where all picks feed it, and only there", r["all over own"][1] == want)
    for kind, want in (("own", False), ("carry", True)): say(f"\n--- players whose momentum {'goes on' if want else 'starts anew'}"); rng = np.random.default_rng([107, len(kind)]); out, r, c = lasts("made-up", (players(150, 30, kind, rng), players(70, 30, kind, rng)), st, (0,), say); verdict("carrying over wins where it does, and only there", r["carry"][1] == want); verdict("the link with the next game shows it too", (out[1][1] > 3) == want)
    say("\n" + ("ALL CHECKS PASSED" if ok else "SOMETHING FAILED")); return ok
def main():
    os.makedirs(OUT, exist_ok=True); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4, exploration: what kind of thing is momentum? {time.strftime('%Y-%m-%d %H:%M')}")
    if "check" in sys.argv: ok = check(say); open(os.path.join(OUT, "check.txt"), "w").write("\n".join(S) + "\n"); sys.exit(not ok)
    T = load("p4tasks", "93_p4_tasks.py"); steps = int(os.environ.get("P4_STEPS", 3000)); starts = (0, 1, 2); get = lambda t: (T.load(t, "train"), T.load(t, "validation")); say("Test people were not read."); feeds(get("horizon"), steps, starts, say); [lasts(t, get(t), steps, starts, say) for t in ("two-armed", "fan")]; open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(S) + "\n"); print("-> output/p4/momentum_kind/summary.txt")
if __name__ == "__main__": main()
