#!/usr/bin/env python3
"""Paper 4, exploration: which part is missing from the one rule on Fan's players? Written December 27, 2026, after script 90 found that the four copies stop at 95% of the best
model there, with or without the screen labels and the three rivals, while our option-wise network (script 80) reaches 99%.

It starts with the four copies of   estimate <- estimate + speed x (what just happened - estimate)   and adds named parts, one at a time, always the best one, until no part helps.
  slowing     the speed changes with every look at the option                      comparing   fed how the outcome compares with the recent average
  replaying   the last three turns, kept as they were                              start       a new option does not start at the value that a forgotten option returns to
  shape       the outcome is bent before it is learned (small and large outcomes)  others      an option that was not chosen also learns from the outcome
  speeds      the speed depends on the outcome and on how surprising it is         looks       a liking or dislike for options seen often, or never
  bend        the score of an option is a bent function of its copies              settling    choices get clearer or noisier as the game goes on
  mood        choices get clearer or noisier after a good run                      lapses      some choices are made at random
A part is added if it predicts better than the model so far by z > 1.645 after Holm's correction over the parts still to be tried, and finds at least a quarter of a percent
more of what can be predicted (the rule of script 90). Then all parts together, and all but one: a part that others can replace shows up here.
Exploration: the parts are chosen on validation people, so the last model looks a little too good. What is found becomes a prediction for the test people.

  ~/.venvs/p4/bin/python scripts/91_p4_missing.py check    # made-up players only: does the search find the part that is really there, and nothing in players who follow the one rule?
  ~/.venvs/p4/bin/python scripts/91_p4_missing.py fan      # Fan's training and validation people. Test people stay closed
Writes output/p4/missing_check.txt and output/p4/missing_fan.txt. Needs scripts 86, 87, 90 and the locked split (84).
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, multiprocessing as mp, time
import numpy as np
import jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
M = load("p4measures", "86_p4_measures.py"); R = load("p4rivals", "90_p4_rivals.py"); sg = jax.nn.sigmoid; LAGS, GAIN = 3, .0025

# ------------------------------------------------------------------ the one rule with parts. Which parts are on is told by the numbers that p holds
def part(name, m=4):
    """The numbers of a part, switched off."""
    z = jnp.zeros
    return dict(slowing=dict(slow=z(m), fade=jnp.array(4.)), comparing=dict(versus=z(m), pace=jnp.array(0.)), replaying=dict(back=z((LAGS, 4))), start=dict(x0=z(m)), shape=dict(bent=z((m, 4))), others=dict(fed_other=z((m, 4))),
                speeds=dict(fast=z((m, 4))), looks=dict(seen_often=jnp.array(0.), never=jnp.array(0.)), bend=dict(A=z((m, 4)), a=z(4), v=z(4)), settling=dict(clear=jnp.array(0.)), mood=dict(glad=jnp.array(0.), glad_pace=jnp.array(0.)), lapses=dict(lapse=jnp.array(-4.)), none={})[name]
PARTS = ("slowing", "comparing", "replaying", "start", "shape", "others", "speeds", "looks", "bend", "settling", "mood", "lapses")
def run(p, d, K):
    B = d["choice"].shape[0]; m = len(p["chosen"]); f = lambda k: jnp.moveaxis(d[k], 0, 1); x0 = p["x0"] if "x0" in p else jnp.zeros(m)
    def go(s, t):
        x, n, looks, avg, glad, back = s; ch, gain, loss, reset, seen = t; r = reset > 0; x = jnp.where(r[:, None, None], x0, x); n, looks = [jnp.where(r[:, None], 0., v) for v in (n, looks)]; avg, glad = [jnp.where(r, 0., v) for v in (avg, glad)]; back = jnp.where(r[:, None, None, None], 0., back)
        score = x.sum(-1); clear = 0.
        if "back" in p: score = score + jnp.einsum("blkf,lf->bk", back, p["back"])
        if "never" in p: score = score + p["seen_often"] * jnp.log1p(looks) + p["never"] * (looks < .5)
        if "v" in p: score = score + jnp.tanh(x @ p["A"] + p["a"]) @ p["v"]
        if "clear" in p: clear = clear + p["clear"] * jnp.log1p(looks.sum(-1))
        if "glad" in p: clear = clear + p["glad"] * glad
        score = score * jnp.exp(jnp.broadcast_to(clear, (B,)))[:, None]
        one = jax.nn.one_hot(ch, K); y = gain - loss; now = jnp.stack([jnp.ones(B), gain, loss, jnp.sign(y)], -1); fed = now @ p["w"].T
        if "bent" in p: fed = fed + jnp.stack([jnp.tanh(gain), jnp.tanh(loss), jnp.tanh(3 * gain), jnp.tanh(3 * loss)], -1) @ p["bent"].T
        if "versus" in p: fed = fed + (y - avg)[:, None] * p["versus"]
        fed_other = now @ p["fed_other"].T if "fed_other" in p else jnp.zeros((B, m)); n2 = (sg(p["fade"]) if "fade" in p else 1.) * n + one; a, u = p["chosen"][None, None], p["other"][None, None]
        if "slow" in p: a = a + p["slow"] * jnp.log(jnp.maximum(n2, 1e-3))[..., None]
        if "fast" in p: a = a + (now[:, 1:] @ p["fast"][:, :3].T)[:, None] + p["fast"][:, 3] * jnp.abs(fed[:, None] - x)
        nx = x + one[..., None] * sg(a) * (fed[:, None] - x) + (1 - one)[..., None] * sg(u) * (fed_other[:, None] - x); nb = jnp.concatenate([(one[..., None] * now[:, None])[:, None], back[:, :-1]], 1); q = seen > 0; w = lambda i, j: jnp.where(q.reshape((-1,) + (1,) * (i.ndim - 1)), i, j)
        return (w(nx, x), w(n2, n), w(looks + one, looks), w(avg + (sg(p["pace"]) if "pace" in p else .5) * (y - avg), avg), w(glad + (sg(p["glad_pace"]) if "glad_pace" in p else .5) * (y - glad), glad), w(nb, back)), score
    s0 = (jnp.zeros((B, K, m)), jnp.zeros((B, K)), jnp.zeros((B, K)), jnp.zeros(B), jnp.zeros(B), jnp.zeros((B, LAGS, K, 4))); _, sc = jax.lax.scan(go, s0, tuple(f(k) for k in ("choice", "gain", "loss", "reset", "seen"))); lp = jnp.moveaxis(jax.nn.log_softmax(sc), 0, 1)
    return jnp.logaddexp(lp + jnp.log1p(-sg(p["lapse"])), jnp.log(sg(p["lapse"]) / K)) if "lapse" in p else lp
def with_parts(p, names): q = dict(p); [q.update({k: v for k, v in part(n, len(p["chosen"])).items() if k not in q}) for n in names]; return q
def without(p, name): off = part(name); return {k: v for k, v in p.items() if k not in off}
def refit(p, tr, va, steps, seeds): return M.fit(run, lambda k: R.shaken(p, k), tr, va, steps, .02, seeds)[1]

# ------------------------------------------------------------------ the search
def holm(z, n): return z > [1.645, 1.960, 2.128, 2.241, 2.326, 2.394, 2.450, 2.498, 2.539, 2.576, 2.609, 2.638][n - 1]          # one-sided 5% shared by n: the best of n parts must pass this
def search(base, tr, va, te, steps, seeds, chance, each=map, most=8, log=None):
    """Adds the best part again and again. each: map, or a pool's map. Returns the steps of the search and the last model."""
    have, p = [], base; now = M.losses(run, p, te); S = []
    while len(have) < most:
        todo = [n for n in ("none",) + PARTS if n not in have]; fits = list(each(fit_one, [(with_parts(p, [n]), steps, seeds) for n in todo])); L = {n: M.losses(run, q, te) for n, q in zip(todo, fits)}
        ref = L["none"] if L["none"].sum() < now.sum() else now; cand = {n: (M.zscore(ref, L[n], te), ref.sum() - L[n].sum()) for n in todo if n != "none"}; first = max(cand, key=lambda n: cand[n][1]); S.append((ref, cand, first))
        if log: log(have, ref, cand, first)
        if not (holm(cand[first][0], len(cand)) and cand[first][1] >= GAIN * (chance - now.sum())): break
        have.append(first); p = fits[todo.index(first)]; now = L[first]
    return have, p, now, S
F = {}
def ready(tr, va): F.update(tr=tr, va=va)
def fit_one(a): p, steps, seeds = a; return jax.tree_util.tree_map(np.asarray, refit(p, F["tr"], F["va"], steps, seeds))

# ------------------------------------------------------------------ the check on made-up players
KINDS = {"one copy": (), "three copies": (), "slows down": ("slowing", "speeds"), "compares": ("comparing",), "replays": ("replaying",), "two speeds": ("speeds",), "bent outcomes": ("shape",), "lapses": ("lapses",), "settles": ("settling",), "curious": ("looks",), "others learn": ("others",)}
def player(kind, people, rng, games=30, T=10, K=2, **_):
    """The kinds that scripts 86 and 90 do not have."""
    n = people * games; mu = rng.normal(0, 1, (n, K)); drift = rng.random((n, K)) < .5; Q = np.zeros((n, K)); N = Q.copy(); r = np.arange(n); ch, y, P = np.zeros((n, T), np.int32), np.zeros((n, T)), np.zeros((n, T, K))
    for t in range(T):
        z = dict(settles=Q * .8 * (1 + t)).get(kind, 3 * Q); z = z - 1.5 * np.log1p(N) + 1.5 * (N == 0) if kind == "curious" else z; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p = .85 * p + .15 / K if kind == "lapses" else p
        j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), K - 1); o = mu[r, j] + .1 * rng.normal(size=n); ch[:, t], y[:, t], P[:, t] = j, o, p; N[r, j] += 1; e = o - Q[r, j]
        if kind == "others learn": Q -= .4 * (o[:, None] + Q); Q[r, j] = Q[r, j] + .4 * (o + Q[r, j]); Q[r, j] += .4 * (o - Q[r, j])
        elif kind == "two speeds": Q[r, j] += np.where(e > 0, .8, .15) * e
        elif kind == "bent outcomes": Q[r, j] += .5 * (np.sign(o) * np.minimum(np.abs(o), .4) * 2 - Q[r, j])
        else: Q[r, j] += .5 * e
        mu = mu + .2 * drift * rng.normal(size=mu.shape)
    one = np.ones((n, T), np.float32); reset = 0 * one; reset[:, 0] = 1; s = np.sqrt((y ** 2).mean()); return dict(choice=ch, gain=(np.maximum(y, 0) / s).astype(np.float32), loss=(np.maximum(-y, 0) / s).astype(np.float32), left=0 * one, reset=reset, score=one, seen=one, n_options=K, batch=640, person=np.repeat(np.arange(people), games)), P
def one(a):
    i, kind, rep, steps, seeds, sizes = a; G = M.GAMES["short"]; rng = np.random.default_rng([91, i, rep]); x, y, w = sizes
    make = (lambda n: M.made_up(kind, n, rng, **G)) if kind in M.KINDS else (lambda n: R.replayer(n, rng, G["games"], G["T"], G["K"])) if kind == "replays" else (lambda n: player(kind, n, rng, **G))
    tr, va, (te, P) = make(x)[0], make(y)[0], make(w); ready(tr, va); ch = np.log(2) * te["choice"].size; true = -np.log(np.take_along_axis(P, te["choice"][..., None], -1)[..., 0]).sum(); base = jax.tree_util.tree_map(np.asarray, M.fit_traces(tr, va, 4, steps, seeds)[1]); have, p, now, S = search(base, tr, va, te, steps, seeds, ch)
    return kind, rep, (ch - S[0][0].sum()) / (ch - true), have, (ch - now.sum()) / (ch - true)
def check(reps=5, sizes=(591, 197, 197)):
    t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = True; jobs = [(i, k, r, 1200, 2, sizes) for r in range(reps) for i, k in enumerate(KINDS)]; got = {}; cores = os.cpu_count() or 2
    d = M.made_up("three copies", 20, np.random.default_rng(1), **M.GAMES["short"])[0]; p = M.trace_init(jax.random.PRNGKey(0), 4); q = with_parts(p, [n for n in PARTS if n != "lapses"]); same = max(np.abs(M.losses(run, v, d) - M.losses(M.trace_run, p, d)).max() for v in (p, q)); ok &= bool(same < 1e-5)
    with mp.get_context("spawn").Pool(min(len(jobs), max(2, cores - 2))) as P:
        for n, (k, r, a, have, b) in enumerate(P.imap_unordered(one, jobs), 1): got.setdefault(k, []).append((a, have, b)); print(f"  {n}/{len(jobs)} {k}: copies {a:.1%}, then {' + '.join(have) or 'nothing'} -> {b:.1%}", flush=True)
    say(f"Paper 4: does the search find the part that is missing? Made-up players of Fan's game, {sizes[0]} to learn from, {sizes[1]} to choose with, {sizes[2]} to test on, {reps} repeats, {time.strftime('%Y-%m-%d %H:%M')}. No person's data.")
    say(f"With every part switched off the model is the four copies: largest difference {same:.0e} -> {'PASS' if same < 1e-5 else 'FAIL'}\n"); say(f"{'player':15s}{'4 copies find':>14s}{'after the search':>18s}{'right part first':>18s}{'found at all':>14s}   parts added, each repeat")
    for k, right in KINDS.items():
        g = got[k]; a, b = np.median([x[0] for x in g]), np.median([x[2] for x in g]); first = np.mean([bool(x[1]) and x[1][0] in right for x in g]); found = np.mean([any(n in right for n in x[1]) for x in g]); none = np.mean([not x[1] for x in g])
        verdict = ("PASS" if none >= .8 else "FAIL") if not right else "PASS" if found >= .8 else "inside the rule already" if a >= .995 else "FAIL"; ok &= verdict != "FAIL"
        say(f"{k:15s}{a:14.1%}{b:18.1%}{('-' if not right else f'{first:.0%}'):>18s}{('-' if not right else f'{found:.0%}'):>14s}   {verdict}: " + " | ".join("+".join(x[1]) or "none" for x in g))
    say(f"\n{(time.time() - t0) / 60:.0f} minutes. " + ("ALL CHECKS PASSED" if ok else "NOT ALL PASSED: do not trust the search for the players that fail")); return S, ok

# ------------------------------------------------------------------ Fan's players
def ceiling(a): st, sd = a; p = M.fit_gru(F["tr"], F["va"], 2 * st, sd, 16)[1]; return jax.tree_util.tree_map(np.asarray, p)
def copies(a): st, sd, m = a; return jax.tree_util.tree_map(np.asarray, M.fit_traces(F["tr"], F["va"], m, st, sd)[1])
def fan(quick=False):
    t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); D = load("p4data", "87_p4_data.py"); keep = lambda d: {k: v for k, v in d.items() if k != "screen"}; tr, va = keep(D.fan("train")), keep(D.fan("validation")); n = va["person"].max() + 1; st, sd = (200, 1) if quick else (2000, 3); ch = np.log(2) * va["choice"].size; ready(tr, va)
    with mp.get_context("spawn").Pool(max(2, (os.cpu_count() or 2) - 2), initializer=ready, initargs=(tr, va)) as P:
        c = P.apply_async(ceiling, ((st, sd),)); base = P.apply(copies, ((st, sd, 4),)); top = M.losses(M.gru_run, c.get(), va); sh = lambda l: (ch - l.sum()) / (ch - top.sum())
        say(f"Paper 4, exploration: which part is missing from the one rule on Fan's players? {time.strftime('%Y-%m-%d %H:%M')}" + ("  QUICK TEST, not a result" if quick else "")); say(f"{tr['person'].max() + 1} people to learn from, {n} validation people to judge and to choose the parts. Test people were not read. Shares are of what the ceiling (GRU, 16 units) predicts above chance.\n")
        def log(have, ref, cand, first): say(f"The four copies{''.join(' + ' + h for h in have)}: {sh(ref):.1%}. Adding: " + ", ".join(f"{k} {100 * g / (ch - top.sum()):+.2f}% (z {z:.1f})" for k, (z, g) in sorted(cand.items(), key=lambda q: -q[1][1])))
        have, p, now, steps = search(base, tr, va, va, st, sd, ch, each=P.map, log=log); four = steps[0][0]
        full = P.apply(fit_one, ((with_parts(p, PARTS), 2 * st, sd),)); full = P.apply(fit_one, ((full, st, sd),)); less = P.map(fit_one, [(without(full, n_), st, sd) for n_ in PARTS]); Lf = M.losses(run, full, va); Ll = {n_: M.losses(run, q, va) for n_, q in zip(PARTS, less)}
    say(f"\n{'model':52s}{'loss':>8s}{'share of best (90% interval)':>32s}{'z: best beats it':>18s}")
    def line(name, l): a, lo, hi = M.share(l, top, va); say(f"{name:52s}{l.mean():8.4f}{f'{100 * a:.1f}% ({100 * lo:.1f}-{100 * hi:.1f})':>32s}{M.zscore(l, top, va) if l is not top else 0:18.1f}")
    line("ceiling", top); line("4 copies", four); line("4 copies + " + (" + ".join(have) or "nothing"), now); line("4 copies + all parts", Lf)
    say("\nAll parts but one. What is lost without it: " + ", ".join(f"{k} {100 * (l.sum() - Lf.sum()) / (ch - top.sum()):+.2f}% (z {M.zscore(l, Lf, va):.1f})" for k, l in sorted(Ll.items(), key=lambda q: -q[1].sum())))
    show = lambda q, ks: ", ".join(f"{k} {np.round(np.asarray(q[k], float), 2).tolist()}" for k in ks); say("\nThe last model of the search, its numbers: " + show(p, ("w",)) + "; speeds when chosen " + str(np.round(np.asarray(sg(p["chosen"]), float), 2).tolist()) + ", when not " + str(np.round(np.asarray(sg(p["other"]), float), 2).tolist()) + "".join("; " + h + ": " + show(p, part(h)) for h in have))
    # where do the four copies lose?
    gap = lambda l, w: 1000 * (l - top)[w].mean(); T = va["choice"].shape[1]; tt = np.tile(np.arange(T), (len(top), 1)); say("\nWhere the ceiling is better, in thousandths of a nat per choice (first the four copies, then the last model)"); say("  by choice within a game: " + ", ".join(f"{t + 1}: {gap(four, tt == t):.0f}/{gap(now, tt == t):.0f}" for t in range(T)))
    y = va["gain"] - va["loss"]; prev = np.concatenate([np.full((len(y), 1), np.nan), y[:, :-1]], 1); same = np.concatenate([np.zeros((len(y), 1), bool), va["choice"][:, 1:] == va["choice"][:, :-1]], 1)
    say("  by what came before: " + "; ".join(f"{a}, {b}: {gap(four, w & s):.0f}/{gap(now, w & s):.0f} ({(w & s).mean():.0%} of choices)" for a, w in (("after a gain", prev > 0), ("after a loss", prev < 0)) for b, s in (("stayed", same), ("switched", ~same))))
    q = lambda pr: np.concatenate([np.asarray(run(pr, M.arrays(va, slice(a, a + 2048)), 2)) for a in range(0, len(top), 2048)])[..., 1]; p4 = np.exp(q(base)); e = np.quantile(p4, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(e, p4, "right") - 1, 0, 9)
    say("  when the four copies say that the right option has this chance -> how often it was chosen: " + ", ".join(f"{p4[b == i].mean():.0%} -> {va['choice'][b == i].mean():.0%}" for i in range(10)))
    say(f"\n{(time.time() - t0) / 60:.0f} minutes."); return S

def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; more = sys.argv[2:]; out = os.path.join(ROOT, "output", "p4"); os.makedirs(out, exist_ok=True)
    if what == "check": reps = int(next((x for x in more if x.isdigit()), 5)); S, ok = check(reps); open(os.path.join(out, "missing_check.txt" if reps == 5 else "missing_check_part.txt"), "w").write("\n".join(S) + "\n"); sys.exit(not ok)
    if what == "fan": q = "quick" in more; S = fan(q); open(os.path.join(out, "missing_fan_quick.txt" if q else "missing_fan.txt"), "w").write("\n".join(S) + "\n"); return
    sys.exit("Say check or fan.")
if __name__ == "__main__": main()
