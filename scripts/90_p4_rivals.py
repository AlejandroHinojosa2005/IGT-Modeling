#!/usr/bin/env python3
"""Paper 4, H6b: is something missing from the one rule? Three rivals, a check that each one is caught, and the first look at Fan's players. Written December 23,
2026, after the first run on Fan (script 88) and before this one.

The one-rule model is script 86's: four copies of   estimate <- estimate + speed x (what just happened - estimate)   for every option. A rival is the same four copies plus
ONE part. With the part switched off (its numbers at zero) a rival is the four copies again.
  slowing     the speed of a copy changes with every look at the option: 1/2, 1/3, 1/4 ... is one of its settings. Looks may fade (one more number)
  comparing   a copy may also be fed how the outcome compares with the recent average over all options
  replaying   the last three turns are kept as they were (which option, gain, loss, won or lost) and each speaks for or against its option directly
And for data where the screen labels an option (Fan et al.: steady or fluctuating):
  labels      a liking for the label, and speeds that differ by label. This is no rival: it is the same rule, told a setting

Fair play: the four copies are fitted first. Then the copies and every rival start from that fit, with the same number of extra steps and starts, and the best moment is picked
on validation people. So a rival cannot win only because it was trained longer.
A rival wins if it predicts better by z > 1.645 after Holm's correction over the three AND finds at least a quarter of a percent more of what can be predicted: with many
choices a tiny gain has a large z. The bar was first half a percent. On made-up players of the short game that was too high, because there the missing part is worth only 0.5
to 0.8 percent in all. It was lowered on made-up players only, before any rival was fitted to a
person's choices.
The made-up samples are as large as the real ones: the plan asks for a test that can catch each rival at the task's own size.
Caught = the right rival wins in at least 80% of the repeats. No false alarm = a rival wins against players who follow the one rule in at most 10% of the repeats.

  ~/.venvs/p4/bin/python scripts/90_p4_rivals.py check     # made-up players only, 10 repeats: is each rival caught, and only there?
  ~/.venvs/p4/bin/python scripts/90_p4_rivals.py fan       # Fan's training and validation people. Test people stay closed
Writes output/p4/rivals_check.txt and output/p4/rivals_fan.txt. Needs scripts 86 and 87 and the locked split (84).
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, multiprocessing as mp, time
import numpy as np
import jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
M = load("p4measures", "86_p4_measures.py"); RIVALS = ("slowing", "comparing", "replaying"); GAIN = .0025; sg = jax.nn.sigmoid; LAGS = 3
GAMES = {g: dict(G, sizes=dict(short=(591, 197, 197), long=(579, 193, 193))[g]) for g, G in M.GAMES.items()}          # as many people as Fan et al. (short) and Bahrami & Navajas (long) give us

# ------------------------------------------------------------------ the copies with parts. Which parts are on is told by the numbers that p holds
def run(p, d, K):
    B = d["choice"].shape[0]; m = len(p["chosen"]); f = lambda k: jnp.moveaxis(d[k], 0, 1); lab = f("screen") if "like" in p else jnp.zeros((d["choice"].shape[1], B, K))
    def go(s, t):
        x, n, avg, back = s; ch, gain, loss, reset, seen, l = t; r = reset > 0; x = jnp.where(r[:, None, None], 0., x); n = jnp.where(r[:, None], 0., n); avg = jnp.where(r, 0., avg); back = jnp.where(r[:, None, None, None], 0., back)          # back: people x lags x options x what happened
        score = x.sum(-1)
        if "back" in p: score = score + jnp.einsum("blkf,lf->bk", back, p["back"])
        if "like" in p: score = score + p["like"] * l
        one = jax.nn.one_hot(ch, K); y = gain - loss; now = jnp.stack([jnp.ones(B), gain, loss, jnp.sign(y)], -1); fed = now @ p["w"].T
        if "versus" in p: fed = fed + (y - avg)[:, None] * p["versus"]; new_avg = avg + sg(p["pace"]) * (y - avg)
        else: new_avg = avg
        n2 = (sg(p["fade"]) if "fade" in p else 1.) * n + one; a, u = p["chosen"][None, None], p["other"][None, None]
        if "slow" in p: a = a + p["slow"] * jnp.log(jnp.maximum(n2, 1e-3))[..., None]
        if "like" in p: a, u = a + p["label_chosen"] * l[..., None], u + p["label_other"] * l[..., None]
        nx = x + one[..., None] * sg(a) * (fed[:, None] - x) + (1 - one)[..., None] * sg(u) * (0. - x); nb = jnp.concatenate([(one[..., None] * now[:, None])[:, None], back[:, :-1]], 1); q = seen > 0
        return (jnp.where(q[:, None, None], nx, x), jnp.where(q[:, None], n2, n), jnp.where(q, new_avg, avg), jnp.where(q[:, None, None, None], nb, back)), score
    s0 = (jnp.zeros((B, K, m)), jnp.zeros((B, K)), jnp.zeros(B), jnp.zeros((B, LAGS, K, 4))); _, sc = jax.lax.scan(go, s0, tuple(f(k) for k in ("choice", "gain", "loss", "reset", "seen")) + (lab,)); return jnp.moveaxis(jax.nn.log_softmax(sc), 0, 1)
def part(name, m):
    """The numbers of an added part, all off."""
    return dict(slowing=dict(slow=jnp.zeros(m), fade=jnp.array(4.)), comparing=dict(versus=jnp.zeros(m), pace=jnp.array(0.)), replaying=dict(back=jnp.zeros((LAGS, 4))), labels=dict(like=jnp.array(0.), label_chosen=jnp.zeros(m), label_other=jnp.zeros(m)), none={})[name]
def shaken(p, key, size=.1):
    l, t = jax.tree_util.tree_flatten(p); return jax.tree_util.tree_unflatten(t, [x + size * jax.random.normal(k, x.shape) for x, k in zip(l, jax.random.split(key, len(l)))])
def refit(p, parts, tr, va, steps, seeds):
    q = dict(p); [q.update(part(n, len(p["chosen"]))) for n in parts if any(k not in q for k in part(n, 1))]; return M.fit(run, lambda k: shaken(q, k), tr, va, steps, .02, seeds)
def contest(tr, va, te, steps=1200, seeds=2, base=()):
    """Losses on the people of te: the copies, and each rival. base: parts that everyone has (labels)."""
    p = M.fit_traces(tr, va, 4, steps, seeds)[1]
    if base: p = refit(p, base, tr, va, steps, seeds)[1]
    out = {}; fits = {}
    for n in ("none",) + RIVALS: l, q = refit(p, (n,), tr, va, steps, seeds); out[n] = M.losses(run, q, te); fits[n] = q
    return out, fits
def judge(out, chance, best, te):
    """For each rival: z against the copies, the gain in share, and the verdict after Holm's correction."""
    z = {n: M.zscore(out["none"], out[n], te) for n in RIVALS}; g = {n: (out["none"].sum() - out[n].sum()) / (chance - best) for n in RIVALS}; crit = [2.128, 1.960, 1.645]; win = {}; going = True          # one-sided 5%, shared by 3, 2, 1
    for n, c in zip(sorted(RIVALS, key=lambda n: -z[n]), crit): going = going and z[n] > c; win[n] = bool(going and g[n] >= GAIN)
    return z, g, win

# ------------------------------------------------------------------ the check on made-up players
def replayer(people, rng, games, T, K, **_):
    """A value, and the outcome of the turn BEFORE the last one speaks for the option that gave it."""
    n = people * games; mu = rng.normal(0, 1, (n, K)); drift = np.ones((n, K)) if T > 10 else rng.random((n, K)) < .5; Q = np.zeros((n, K)); r = np.arange(n); ch, y, P = np.zeros((n, T), np.int32), np.zeros((n, T)), np.zeros((n, T, K))
    for t in range(T):
        z = 2 * Q
        if t > 1: z = z.copy(); z[r, ch[:, t - 2]] += 1.5 * y[:, t - 2]
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), K - 1); o = mu[r, j] + .1 * rng.normal(size=n); ch[:, t], y[:, t], P[:, t] = j, o, p; Q[r, j] += .5 * (o - Q[r, j]); mu = mu * (.98 if T > 10 else 1) + .2 * drift * rng.normal(size=mu.shape)
    one = np.ones((n, T), np.float32); reset = 0 * one; reset[:, 0] = 1; s = np.sqrt((y ** 2).mean()); return dict(choice=ch, gain=(np.maximum(y, 0) / s).astype(np.float32), loss=(np.maximum(-y, 0) / s).astype(np.float32), left=0 * one, reset=reset, score=one, seen=one, n_options=K, batch=640 if games > 1 else 64, person=np.repeat(np.arange(people), games)), P
PLAYERS = {"one copy": None, "three copies": None, "slows down": "slowing", "compares": "comparing", "replays": "replaying"}
def one(a):
    g, i, kind, rep = a; G = GAMES[g]; x, y, w = G["sizes"]; rng = np.random.default_rng([90, i, G["T"], rep]); make = (lambda n: replayer(n, rng, G["games"], G["T"], G["K"])) if kind == "replays" else (lambda n: M.made_up(kind, n, rng, **G))
    tr, va, (te, P) = make(x)[0], make(y)[0], make(w); true = -np.log(np.take_along_axis(P, te["choice"][..., None], -1)[..., 0]); out, _ = contest(tr, va, te); ch = np.log(G["K"]) * te["choice"].size; z, gain, win = judge(out, ch, true.sum(), te)
    return g, kind, (ch - out["none"].sum()) / (ch - true.sum()), z, gain, win
def pool(jobs): return mp.get_context("spawn").Pool(min(jobs, max(1, (os.cpu_count() or 2) - 2) if (os.cpu_count() or 2) > 2 else 2))
def check(reps=10, only=None):
    t0 = time.time(); S = []; ok = True; say = lambda s="": (S.append(s), print(s, flush=True)); games = [g for g in GAMES if only in (None, g)]; jobs = [(g, i, k, r) for r in range(reps) for g in games for i, k in enumerate(PLAYERS)]; R = {}
    with pool(len(jobs)) as P:
        for n, (g, k, *r) in enumerate(P.imap_unordered(one, jobs), 1): R.setdefault((g, k), []).append(r); print(f"  {n}/{len(jobs)} {g}, {k}: " + "; ".join(f"{q} z {r[1][q]:.1f} {100 * r[2][q]:+.2f}%{' WINS' if r[3][q] else ''}" for q in RIVALS), flush=True)
    say(f"Paper 4, H6b: are the rivals caught? Made-up players, {reps} repeats, {time.strftime('%Y-%m-%d %H:%M')}. No person's data."); say("For each rival: how often it wins, its middle z against the four copies, and how much more it finds (percent of what the player's own rule predicts)")
    for g in games:
        a, b, c = GAMES[g]["sizes"]; say(f"\nThe {g} game: {GAMES[g]['text']}. {a} players to learn from, {b} to choose with, {c} to test on"); say(f"{'player':14s}{'4 copies find':>14s}" + "".join(f"{n:>26s}" for n in RIVALS) + "   the right one")
        for k, right in PLAYERS.items():
            r = R[g, k]; m = lambda j, q: np.median([x[j][q] for x in r]); w = {q: np.mean([x[3][q] for x in r]) for q in RIVALS}; good = w[right] >= .8 if right else np.mean([any(x[3].values()) for x in r]) <= .1; ok &= bool(good)
            say(f"{k:14s}{np.median([x[0] for x in r]):14.1%}" + "".join(f"{f'{w[q]:.0%}  z {m(1, q):.1f} {100 * m(2, q):+.2f}%':>26s}" for q in RIVALS) + f"   {right or 'none'}: {'PASS' if good else 'FAIL'}")
    say(f"\n{(time.time() - t0) / 60:.0f} minutes. " + ("ALL CHECKS PASSED" if ok else "NOT ALL PASSED: H6b cannot be judged where a rival is missed or wins by mistake")); return S, ok

# ------------------------------------------------------------------ Fan's players
F = {}
def ready(tr, va): F.update(tr=tr, va=va)
def blind(d): return {k: v for k, v in d.items() if k != "screen"}
def big(a):
    """One of the long fits. Returns losses on validation people and the fitted numbers."""
    what, st, sd = a; tr, va = F["tr"], F["va"]; t0 = time.time()
    if what == "ceiling": p = M.fit_gru(tr, va, 2 * st, sd, 16)[1]; r = M.losses(M.gru_run, p, va), p
    elif what == "ceiling, no labels": r = M.losses(M.gru_run, M.fit_gru(blind(tr), blind(va), 2 * st, sd, 16)[1], blind(va)), None
    elif what == "no labels": r = contest(tr, va, va, st, sd)
    else: r = contest(tr, va, va, st, sd, ("labels",)); q = refit(refit(r[1]["slowing"], ("comparing",), tr, va, st, sd)[1], ("replaying",), tr, va, st, sd)[1]; r[0]["all"] = M.losses(run, q, va); r[1]["all"] = q
    return what, jax.tree_util.tree_map(np.asarray, r), (time.time() - t0) / 60
def fan(quick=False):
    t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); D = load("p4data", "87_p4_data.py"); tr, va = D.fan("train"), D.fan("validation"); n = va["person"].max() + 1; st, sd = (200, 1) if quick else (2000, 3); ch = np.log(2) * va["choice"].size; R = {}
    with mp.get_context("spawn").Pool(4, initializer=ready, initargs=(tr, va)) as P:
        for k, r, m in P.imap_unordered(big, [(k, st, sd) for k in ("labels", "no labels", "ceiling", "ceiling, no labels")]): R[k] = r; print(f"  {k}: {m:.1f} minutes", flush=True)
    (top, pt), no = R["ceiling"], R["ceiling, no labels"][0]; plain, (told, fits) = R["no labels"][0], R["labels"]
    say(f"Paper 4, exploration: why does the one rule fall short on Fan's players? {time.strftime('%Y-%m-%d %H:%M')}" + ("  QUICK TEST, not a result" if quick else "")); say(f"{tr['person'].max() + 1} people to learn from, {n} validation people to judge. Test people were not read. Settings are chosen on the same validation people, so scores are a little too good.\n")
    say(f"{'model':44s}{'loss':>8s}{'share of best (90% interval)':>32s}{'z: best beats it':>18s}")
    def line(name, l): a, lo, hi = M.share(l, top, va); say(f"{name:44s}{l.mean():8.4f}{f'{100 * a:.1f}% ({100 * lo:.1f}-{100 * hi:.1f})':>32s}{M.zscore(l, top, va) if l is not top else 0:18.1f}")
    line("ceiling, sees the labels", top); line("ceiling without the labels", no); line("4 copies", plain["none"]); [line(f"4 copies, + {r}", plain[r]) for r in RIVALS]; line("4 copies, told the labels", told["none"]); [line(f"4 copies, told the labels, + {r}", told[r]) for r in RIVALS]; line("4 copies, told the labels, + all three", told["all"])
    for name, o in (("no labels", plain), ("everyone told the labels", told)): z, g, win = judge(o, ch, top.sum(), va); say(f"\nRivals against the copies ({name}): " + "; ".join(f"{r} z {z[r]:.1f}, {100 * g[r]:+.2f}%{' WINS' if win[r] else ''}" for r in RIVALS))
    say("\nThe parts, fitted (everyone told the labels): " + "; ".join(f"{r}: " + ", ".join(f"{k} {np.round(np.asarray(fits[r][k], float), 2).tolist()}" for k in part(r, 1)) for r in RIVALS)); say("The labels, fitted: " + ", ".join(f"{k} {np.round(np.asarray(fits['none'][k], float), 2).tolist()}" for k in part("labels", 1)))
    # people differ: does the gap close when each person has an own temperature, set on the first 15 blocks and scored on the last 15?
    first = np.tile(np.arange(30) < 15, n)[:, None]; T = np.exp(np.linspace(-1.5, 1.5, 61))
    def own(run_, p):
        lp = np.concatenate([np.asarray(run_(p, M.arrays(va, slice(a, a + 2048)), 2)) for a in range(0, len(va["choice"]), 2048)]); w = np.where(va["choice"] == 1, 1, -1) * (lp[..., 1] - lp[..., 0]); q = np.stack([np.bincount(va["person"], (np.logaddexp(0, -w * t) * first).sum(1)) for t in T]) + (np.log(T) ** 2 / (2 * .5 ** 2))[:, None]; best = T[q.argmin(0)]          # a mild pull toward the group (spread .5 in log units)
        return np.logaddexp(0, -w * best[va["person"]][:, None]) * ~first, np.logaddexp(0, -w) * ~first, best
    (g1, g0, _), (c1, c0, bc) = own(M.gru_run, pt), own(run, fits["none"]); half = np.log(2) * (~first).sum() * va["choice"].shape[1]; sh = lambda a, b: (half - a.sum()) / (half - b.sum())
    say(f"\nPeople differ. On the last 15 blocks the copies (told the labels) find {sh(c0, g0):.1%} of what the ceiling finds. When both get an own temperature for each person, set on the first 15 blocks, it is {sh(c1, g1):.1%}. The temperature adds {(g0.sum() - g1.sum()) / (half - g0.sum()):+.1%} to the ceiling and {(c0.sum() - c1.sum()) / (half - c0.sum()):+.1%} to the copies; middle half of the temperatures {np.quantile(bc, .25):.2f} to {np.quantile(bc, .75):.2f}.")
    f = M.floor(top, va, va["cue"]); say(f"The floor with this ceiling: {f.mean():.3f} bits (SE {f.std(ddof=1) / np.sqrt(n):.3f})"); say(f"\n{(time.time() - t0) / 60:.0f} minutes."); return S

def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; more = sys.argv[2:]; out = os.path.join(ROOT, "output", "p4"); os.makedirs(out, exist_ok=True)
    if what == "check": reps = int(next((x for x in more if x.isdigit()), 10)); only = next((x for x in more if x in GAMES), None); S, ok = check(reps, only); open(os.path.join(out, "rivals_check.txt" if reps == 10 and not only else "rivals_check_part.txt"), "w").write("\n".join(S) + "\n"); sys.exit(not ok)
    if what == "fan": q = "quick" in more; S = fan(q); open(os.path.join(out, "rivals_fan_quick.txt" if q else "rivals_fan.txt"), "w").write("\n".join(S) + "\n"); return
    sys.exit("Say check or fan.")
if __name__ == "__main__": main()
