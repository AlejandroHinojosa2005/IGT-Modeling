#!/usr/bin/env python3
"""Paper 4, exploration: every training task, every model, and the smallest rule for each task. Written December 27, 2026, before any task but Fan's was looked at.

Models learn from training people and are judged on validation people. Test people stay closed, the IGT is not touched. For each task (script 93):
  1  the ceiling (an unrestricted network), our network at four prices x three starts, one network for all tasks together, the task's standard model (script 94), one to four copies of the
     one rule (script 86)
  2  the floor and what our network carries (as in script 88)
  3  the smallest rule. Script 91 added parts to the one rule one at a time and stopped at 95% on Fan's players, although all parts together reach 99%: a combination is missing. So here the
     search goes the other way: it starts with four copies and all parts, takes away the part that is missed least, fits again, and goes on until no part is left. The smallest rule is the
     last model on this way that keeps 99.5% of what the model with all parts predicts. After that, copies are taken away in the same manner
     The parts are script 91's twelve, and four more:
       side       a liking for a place on the screen, from the first choice on (script 91 showed that Fan's players have one; no model that treats options alike can see it)
       momentum   a pull to stay with the last option that follows how often the person stayed lately, on any option: S <- S + pace (stayed - S), score + pull x S on the last option. It won
                  among 14 possible new parts of NOVA on the two disclosed IGT samples (script 99), so it is tried here in every game
       gears      two gears, one at a time; in the second one the last option pulls. The model never sees the gear and holds a belief from the earlier choices (the rival of momentum in script 99)
       told       choices, and the liking for options seen seldom, change with the number of choices left (horizon only; the player is told this number)
  4  for the horizon task: do people, and the models, choose more freely when more choices are left?
Exploration: settings and parts are chosen on validation people, so all numbers are a little too good. What is found is written into the registration as predictions for the test people.

  ~/.venvs/p4/bin/python scripts/95_p4_explore.py check            # made-up players only: does the search find combinations?
  ~/.venvs/p4/bin/python scripts/95_p4_explore.py quick            # everything with few steps, saved apart; not a result
  ~/.venvs/p4/bin/python scripts/95_p4_explore.py                  # the full run, some hours. If it stops, run it again: finished models are kept
Writes output/p4/parts_check.txt and output/p4/explore/: summary.txt and the weights. Needs scripts 80, 86, 90, 91, 93, 94 and the locked splits.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import hashlib, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
import jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BITS = 1 / np.log(2)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
M = load("p4measures", "86_p4_measures.py"); A = load("p4missing", "91_p4_missing.py"); H = load("p4models", "94_p4_models.py"); N = load("p4net", "80_p4_network.py"); sg = jax.nn.sigmoid; LAGS = 3
BETAS, STARTS, STEPS, OPEN, KEEP, SMALL = [3e-4, 1e-3, 3e-3, 1e-2], [0, 1, 2], 3000, .1, .98, .995; TASKS = ("bahrami", "restless", "two-armed", "horizon", "fan", "four-losses"); PARTS = A.PARTS + ("side", "momentum", "gears", "told"); F = {}; host = lambda p: jax.tree_util.tree_map(np.asarray, p)

# ------------------------------------------------------------------ the one rule with sixteen parts: script 91's function, plus side, momentum, gears and told
EXTRA = dict(side=lambda K: dict(side=jnp.zeros(K)), momentum=lambda K: dict(stay_pull=jnp.zeros(()), stay_pace=jnp.array(-1.4)), gears=lambda K: dict(gear_pull=jnp.zeros(()), gear_move=jnp.full(2, -3.)), told=lambda K: dict(told=jnp.zeros(2)))
def part(name, m=4, K=2): return EXTRA[name](K) if name in EXTRA else A.part(name, m)
def run(p, d, K):
    B = d["choice"].shape[0]; m = len(p["chosen"]); f = lambda k: jnp.moveaxis(d[k], 0, 1); x0 = p["x0"] if "x0" in p else jnp.zeros(m)
    def go(s, t):
        x, n, looks, avg, glad, back, to_go, last, stays, belief = s; ch, gain, loss, reset, seen, left, own = t; r = reset > 0; x = jnp.where(r[:, None, None], x0, x); n, looks = [jnp.where(r[:, None], 0., v) for v in (n, looks)]; avg, glad, to_go = [jnp.where(r, 0., v) for v in (avg, glad, to_go)]; back = jnp.where(r[:, None, None, None], 0., back); last = jnp.where(r[:, None], 0., last); stays = jnp.where(r, 0., stays); belief = jnp.where(r[:, None], .5, belief)
        score = x.sum(-1); clear = 0.
        if "back" in p: score = score + jnp.einsum("blkf,lf->bk", back, p["back"])
        if "never" in p: score = score + p["seen_often"] * jnp.log1p(looks) + p["never"] * (looks < .5)
        if "v" in p: score = score + jnp.tanh(x @ p["A"] + p["a"]) @ p["v"]
        if "told" in p: score = score + p["told"][1] * to_go[:, None] * jnp.log1p(looks); clear = clear + p["told"][0] * to_go
        if "clear" in p: clear = clear + p["clear"] * jnp.log1p(looks.sum(-1))
        if "glad" in p: clear = clear + p["glad"] * glad
        score = score * jnp.exp(jnp.broadcast_to(clear, (B,)))[:, None]
        if "side" in p: score = score + p["side"]
        if "stay_pull" in p: score = score + p["stay_pull"] * stays[:, None] * last
        if "gear_pull" in p:          # the chance of every option is a mix of the two gears', and the choice made says which gear it was
            both = jax.nn.log_softmax(jnp.stack([score, score + p["gear_pull"] * last], 1)); score = jax.nn.logsumexp(jnp.log(belief)[..., None] + both, 1); here = jnp.take_along_axis(both, ch[:, None, None], -1)[..., 0]
            b1 = jax.nn.softmax(jnp.log(belief) + here); b1 = jnp.where(own[:, None] > 0, b1, belief); up, down = sg(p["gear_move"][0]), sg(p["gear_move"][1]); new = b1[:, 1] * (1 - down) + b1[:, 0] * up; belief2 = jnp.clip(jnp.stack([1 - new, new], -1), 1e-6, 1.)
        else: belief2 = belief
        one = jax.nn.one_hot(ch, K); stayed = (one * last).sum(-1); count = (own > 0) & (last.sum(-1) > 0); stays2 = jnp.where(count, stays + sg(p["stay_pace"]) * (stayed - stays), stays) if "stay_pace" in p else stays; y = gain - loss; now = jnp.stack([jnp.ones(B), gain, loss, jnp.sign(y)], -1); fed = now @ p["w"].T
        if "bent" in p: fed = fed + jnp.stack([jnp.tanh(gain), jnp.tanh(loss), jnp.tanh(3 * gain), jnp.tanh(3 * loss)], -1) @ p["bent"].T
        if "versus" in p: fed = fed + (y - avg)[:, None] * p["versus"]
        fed_other = now @ p["fed_other"].T if "fed_other" in p else jnp.zeros((B, m)); n2 = (sg(p["fade"]) if "fade" in p else 1.) * n + one; a, u = p["chosen"][None, None], p["other"][None, None]
        if "slow" in p: a = a + p["slow"] * jnp.log(jnp.maximum(n2, 1e-3))[..., None]
        if "fast" in p: a = a + (now[:, 1:] @ p["fast"][:, :3].T)[:, None] + p["fast"][:, 3] * jnp.abs(fed[:, None] - x)
        nx = x + one[..., None] * sg(a) * (fed[:, None] - x) + (1 - one)[..., None] * sg(u) * (fed_other[:, None] - x); nb = jnp.concatenate([(one[..., None] * now[:, None])[:, None], back[:, :-1]], 1); q = seen > 0; w = lambda i, j: jnp.where(q.reshape((-1,) + (1,) * (i.ndim - 1)), i, j)
        return (w(nx, x), w(n2, n), w(looks + one, looks), w(avg + (sg(p["pace"]) if "pace" in p else .5) * (y - avg), avg), w(glad + (sg(p["glad_pace"]) if "glad_pace" in p else .5) * (y - glad), glad), w(nb, back), w(left, to_go), w(one, last), w(stays2, stays), w(belief2, belief)), score
    s0 = (jnp.zeros((B, K, m)), jnp.zeros((B, K)), jnp.zeros((B, K)), jnp.zeros(B), jnp.zeros(B), jnp.zeros((B, LAGS, K, 4)), jnp.zeros(B), jnp.zeros((B, K)), jnp.zeros(B), jnp.full((B, 2), .5)); _, sc = jax.lax.scan(go, s0, tuple(f(k) for k in ("choice", "gain", "loss", "reset", "seen", "left", "score"))); lp = jnp.moveaxis(jax.nn.log_softmax(sc), 0, 1)
    return jnp.logaddexp(lp + jnp.log1p(-sg(p["lapse"])), jnp.log(sg(p["lapse"]) / K)) if "lapse" in p else lp
def with_parts(p, names, K): q = dict(p); [q.update({k: v for k, v in part(n, len(p["chosen"]), K).items() if k not in q}) for n in names]; return q
def without(p, name): off = part(name); return {k: v for k, v in p.items() if k not in off}
def nums(p): return int(sum(np.size(x) for x in jax.tree_util.tree_leaves(p)))
def refit(p, tr, va, steps, seeds): return M.fit(run, lambda k: H.shaken(p, k), tr, va, steps, .02, seeds)[1]
def fresh(m, names, tr, va, steps, seeds): return M.fit(run, lambda k: with_parts(M.trace_init(k, m), names, tr["n_options"]), tr, va, steps, .02, seeds)[1]

# ------------------------------------------------------------------ the search: take away, fit again
def take_away(tr, va, te, parts, steps, seeds, each, ch, log=lambda *_: None):
    """The way from all parts to none: a list of (parts, fitted numbers, losses on te, what left). each(kind, args) runs fits side by side."""
    p = each("fresh", [(4, (), steps, seeds)])[0]; p = each("refit", [(with_parts(p, parts, tr["n_options"]), steps, seeds)])[0]; p = each("refit", [(p, steps, seeds)])[0]; have = list(parts); way = [(tuple(have), p, M.losses(run, p, te), None)]; log(way[-1], None)
    while have:
        fits = each("refit", [(without(p, n), steps, seeds) for n in have]); L = [M.losses(run, q, te) for q in fits]; i = int(np.argmin([l.sum() for l in L])); cost = {n: (l.sum() - way[-1][2].sum()) / ch for n, l in zip(have, L)}; gone = have.pop(i); p = fits[i]; jax.clear_caches(); way.append((tuple(have), p, L[i], gone)); log(way[-1], cost)
    return way
def smallest(way, ch):
    """The last model on the way that keeps SMALL of what the best model on the way predicts."""
    top = max(ch - w[2].sum() for w in way); return max(i for i, w in enumerate(way) if ch - w[2].sum() >= SMALL * top) if top > 0 else len(way) - 1          # nothing to predict: no part
ROWS = ("w", "chosen", "other", "slow", "versus", "x0", "bent", "fed_other", "fast", "A")          # numbers that belong to a copy
def drop_copy(p, i): return {k: np.delete(np.asarray(v), i, 0) if k in ROWS else v for k, v in p.items()}
def fewer_copies(way, i, tr, va, te, steps, seeds, each, ch):
    """The chosen parts with 4, 3, 2, 1 copies: the copy that is missed least goes, and the rest is fitted again. One fit from new starts competes at each number."""
    names, p, l, _ = way[i]; L, P = {4: l}, {4: p}
    for m in (3, 2, 1):
        fits = each("refit", [(drop_copy(P[m + 1], j), steps, seeds) for j in range(m + 1)]) + each("fresh", [(m, names, 2 * steps, seeds)]); loss = [M.losses(run, q, te) for q in fits]; j = int(np.argmin([x.sum() for x in loss])); L[m], P[m] = loss[j], fits[j]
    top = ch - min(x.sum() for x in L.values()); return (min(m for m in L if ch - L[m].sum() >= SMALL * top) if top > 0 else 1), L, P
def fit_job(a):
    task, kind, args = a; tr, va = F[task]; r = host(refit(*args[:1], tr, va, *args[1:]) if kind == "refit" else fresh(args[0], args[1], tr, va, *args[2:])); jax.clear_caches(); return r          # compiled code would fill the memory

# ------------------------------------------------------------------ the check on made-up players of the short game
KINDS = {"one copy": (), "three copies": (), "bent outcomes": ("shape",), "lapses and a side": ("lapses", "side"), "two speeds, settles": ("speeds", "settling"), "slows down, lapses": ("slowing", "lapses"), "all three": ("speeds", "side", "settling"), "momentum": ("momentum",), "two gears": ("gears",)}; TWINS = {"momentum": {"momentum", "gears"}, "gears": {"momentum", "gears"}}          # twins: in a short game one may stand in for the other
def mixed(kind, people, rng, games=30, T=10, K=2, **_):
    n = people * games; mu = rng.normal(0, 1, (n, K)); drift = rng.random((n, K)) < .5; Q = np.zeros((n, K)); C = Q.copy(); r = np.arange(n); ch, y, P = np.zeros((n, T), np.int32), np.zeros((n, T)), np.zeros((n, T, K)); has = KINDS[kind]; last, stays, gear = np.zeros((n, K)), np.zeros(n), rng.random(n) < .5
    for t in range(T):
        z = (Q * .8 * (1 + t) if "settling" in has else 3 * Q) + (np.array([0, .6]) if "side" in has else 0) + (4 * stays[:, None] * last if "momentum" in has else 3 * gear[:, None] * last if "gears" in has else 0); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p = .85 * p + .15 / K if "lapses" in has else p; j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), K - 1); o = mu[r, j] + .1 * rng.normal(size=n); ch[:, t], y[:, t], P[:, t] = j, o, p; C[r, j] += 1; stays += .3 * (last[r, j] - stays) * (t > 0); last[:] = 0; last[r, j] = 1; gear ^= rng.random(n) < .1; e = o - Q[r, j]
        Q[r, j] += (np.where(e > 0, .8, .15) if "speeds" in has else np.maximum(1 / (C[r, j] + 1), .1) if "slowing" in has else .5) * e; mu = mu + .2 * drift * rng.normal(size=mu.shape)
    one = np.ones((n, T), np.float32); reset = 0 * one; reset[:, 0] = 1; s = np.sqrt((y ** 2).mean()); return dict(choice=ch, gain=(np.maximum(y, 0) / s).astype(np.float32), loss=(np.maximum(-y, 0) / s).astype(np.float32), left=0 * one, reset=reset, score=one, seen=one, n_options=K, batch=640, person=np.repeat(np.arange(people), games)), P
def one_check(a):
    i, kind, rep, sizes, steps, seeds = a; G = M.GAMES["short"]; rng = np.random.default_rng([95, i, rep]); make = (lambda n: M.made_up(kind, n, rng, **G)) if kind in M.KINDS else (lambda n: A.player(kind, n, rng, **G)) if kind in A.KINDS and kind not in ("lapses and a side",) else (lambda n: mixed(kind, n, rng, **G))
    tr, va, (te, P) = make(sizes[0])[0], make(sizes[1])[0], make(sizes[2]); F["made up"] = (tr, va); ch = np.log(2) * te["choice"].size; true = ch + np.log(np.take_along_axis(P, te["choice"][..., None], -1)[..., 0]).sum(); each = lambda k, args: [fit_job(("made up", k, x)) for x in args]
    way = take_away(tr, va, te, [n for n in PARTS if n != "told"], steps, seeds, each, ch); i = smallest(way, ch); return kind, rep, (ch - way[0][2].sum()) / true, way[i][0], (ch - way[i][2].sum()) / true, (ch - way[-1][2].sum()) / true, [w[3] for w in way[1:]]
def check(reps, sizes=(591, 197, 197)):
    t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = True; jobs = [(i, k, r, sizes, 1000, 1) for r in range(reps) for i, k in enumerate(KINDS)]; got = {}; d = M.made_up("three copies", 20, np.random.default_rng(1), **M.GAMES["short"])[0]; p = H.shaken(A.with_parts(M.trace_init(jax.random.PRNGKey(0), 4), A.PARTS), jax.random.PRNGKey(5), .3); same = max(np.abs(M.losses(run, q, d) - M.losses(A.run, p, d)).max() for q in (p, with_parts(p, tuple(EXTRA), 2))); ok &= bool(same < 1e-4)
    with mp.get_context("spawn").Pool(min(len(jobs), max(2, (os.cpu_count() or 2) - 2))) as P:
        for n, (k, r, *x) in enumerate(P.imap_unordered(one_check, jobs), 1): got.setdefault(k, []).append(x); print(f"  {n}/{len(jobs)} {k}: all parts {x[0]:.1%}; smallest rule: copies{''.join(' + ' + q for q in x[1])} {x[2]:.1%}; copies alone {x[3]:.1%}; left in this order: {', '.join(x[4])}", flush=True)
    say(f"Paper 4: does taking parts away find the smallest rule? Made-up players of Fan's game, {sizes[0]} to learn from, {sizes[1]} to choose with, {sizes[2]} to test on, {reps} repeats, {time.strftime('%Y-%m-%d %H:%M')}. No person's data."); say(f"With the same numbers this model and script 91's give the same predictions: largest difference {same:.0e} -> {'PASS' if same < 1e-4 else 'FAIL'}\n"); say(f"{'player':22s}{'all parts':>10s}{'smallest':>10s}{'copies':>9s}{'right parts kept':>18s}{'others kept':>13s}   the smallest rule, each repeat")
    for k, right in KINDS.items():
        g = got[k]; med = [np.median([x[j] for x in g]) for j in (0, 2, 3)]; ok_ = lambda n: TWINS.get(n, {n}); kept = np.mean([all(ok_(n) & set(x[1]) for n in right) for x in g]); extra = np.mean([len([n for n in x[1] if n not in set().union(*map(ok_, right))]) for x in g]); good = (kept >= .8 or med[2] >= SMALL * med[0]) and extra <= 1; ok &= bool(good); say(f"{k:22s}{med[0]:10.1%}{med[1]:10.1%}{med[2]:9.1%}{(f'{kept:.0%}' if right else '-'):>18s}{extra:13.1f}   {'PASS' if good else 'FAIL'}: " + " | ".join("+".join(x[1]) or "copies alone" for x in g))
    say("\nPASS: in at least 80% of the repeats all the right parts are kept (or the copies alone are enough), and at most one other part on average. Momentum and gears count as each other's twin."); say(f"{(time.time() - t0) / 60:.0f} minutes. " + ("ALL CHECKS PASSED" if ok else "NOT ALL PASSED: read the parts of the real tasks with that in mind")); return S, ok

# ------------------------------------------------------------------ people: the long fits
def slim(d): return {k: d[k] for k in ("choice", "gain", "loss", "left", "reset", "score", "seen", "n_options", "batch")}
def ready(data): F.update(data)
def net_losses(p, d):
    K, L, Z = d["n_options"], [], []; s = slim(d); size = max(256, 4 * d["batch"]); pick = lambda lp, b: -np.take_along_axis(np.asarray(lp), np.asarray(b["choice"])[..., None], -1)[..., 0] * np.asarray(b["score"])
    for a in range(0, len(d["choice"]), size): b = N.take(s, slice(a, a + size)); L.append(pick(N.run(p, b, K, jax.random.PRNGKey(0), False)[0], b)); Z.append(np.mean([pick(N.run(p, b, K, jax.random.PRNGKey(100 + q), True)[0], b) for q in range(8)], 0))
    return np.concatenate(L), np.concatenate(Z)          # without the noise of the bottlenecks, and with it
def probs(kind, p, d):
    """Chance of option 1 (of 2) before every choice."""
    p = jax.tree_util.tree_map(jnp.asarray, p)
    if kind == "network": return np.exp(np.concatenate([np.asarray(N.run(p, N.take(slim(d), slice(a, a + 3840)), 2, jax.random.PRNGKey(0), False)[0]) for a in range(0, len(d["choice"]), 3840)]))[..., 1]
    return np.exp(np.concatenate([np.asarray(kind(p, M.arrays(d, slice(a, a + 2048)), 2)) for a in range(0, len(d["choice"]), 2048)]))[..., 1]
def long_fit(a):
    """Trains one model, saves it with its losses on the validation people (no ids)."""
    task, kind, x, start, steps, out = a; f = os.path.join(out, "weights", f"{task}_{kind}_{x}_{start}".replace(" ", "-").replace("'", "") + ".pkl"); t0 = time.time()
    if os.path.exists(f): return a, 0.
    if kind == "network":
        own = TASKS if task == "together" else (task,); own = [t for t in own if t in F]; p, hist = N.train([slim(F[t][0]) for t in own], [slim(F[t][1]) for t in own], x, seed=start, steps=steps * (2 if task == "together" else 1), warmup=steps // 4, every=steps // 2); r = {t: dict(zip(("L", "Z"), net_losses(p, F[t][1])), info=[np.asarray(q) for q in N.information(p, slim(F[t][1]))]) for t in own}
    else:
        tr, va = F[task]
        if kind == "ceiling": p = M.fit(M.gru_run, lambda k: M.gru_init(jax.random.fold_in(k, start), tr["n_options"], x, va["screen"].shape[-1] if "screen" in va else 0), tr, va, 2 * steps, 3e-3, 1)[1]; r = {task: dict(L=M.losses(M.gru_run, p, va))}
        elif kind == "copies": p = M.fit(M.trace_run, lambda k: M.trace_init(jax.random.fold_in(k, start), x), tr, va, steps, .02, 1)[1]; r = {task: dict(L=M.losses(M.trace_run, p, va))}
        else: g, s = H.MODELS[x]; p = M.fit(g, lambda k: H.shaken(s(jax.random.fold_in(k, start)), jax.random.fold_in(k, 7 + start)), tr, va, steps, .02, 1)[1]; r = {task: dict(L=M.losses(g, p, va))}
    jax.clear_caches(); pickle.dump(dict(p=host(p), of=r), open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); return a, (time.time() - t0) / 60

def main():
    what = sys.argv[1:]; out0 = os.path.join(ROOT, "output", "p4"); os.makedirs(out0, exist_ok=True)
    if "check" in what: reps = int(next((x for x in what if x.isdigit()), 5)); S, ok = check(reps); open(os.path.join(out0, "parts_check.txt" if reps == 5 else "parts_check_part.txt"), "w").write("\n".join(S) + "\n"); sys.exit(not ok)
    quick = "quick" in what; out = os.path.join(out0, "explore_quick" if quick else "explore"); os.makedirs(os.path.join(out, "weights"), exist_ok=True); t0 = time.time(); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); T = load("p4tasks", "93_p4_tasks.py")
    tag = " ".join(hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:12] for f in ("80_p4_network.py", "86_p4_measures.py", "91_p4_missing.py", "93_p4_tasks.py", "94_p4_models.py", "95_p4_explore.py")); seen = os.path.join(out, "scripts.txt")
    if os.path.exists(seen) and open(seen).read().strip() != tag: sys.exit(f"The scripts have changed since the models in {os.path.relpath(out, ROOT)} were trained. Rename that folder, then run this again.")
    open(seen, "w").write(tag + "\n"); data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in TASKS}; B, st, steps = ([1e-3, 1e-2], [0], 200) if quick else (BETAS, STARTS, STEPS); cores = max(2, (os.cpu_count() or 2) - 2)
    jobs = [("together", "network", b, s, steps, out) for s in st for b in B] + [(t, "network", b, s, steps, out) for t in ("four-losses", "bahrami", "restless", "horizon", "fan", "two-armed") for s in st for b in B] + [(t, "ceiling", h, s, steps, out) for t in TASKS for s in st for h in (16, 64)] + [(t, "standard", m, s, steps, out) for t in TASKS for s in st for m in H.models_of(t)] + [(t, "copies", m, s, steps, out) for t in TASKS for s in st for m in (4, 3, 2, 1)]
    print(f"{len(jobs)} models on {cores} cores", flush=True); W = {}
    with mp.get_context("spawn").Pool(min(cores, len(jobs)), initializer=ready, initargs=(data,), maxtasksperchild=40) as P:
        for i, (a, m) in enumerate(P.imap_unordered(long_fit, jobs), 1): print(f"  {i}/{len(jobs)} {a[0]}, {a[1]} {a[2]}, start {a[3]}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} minutes in all", flush=True)
        for a in jobs: W[a[:4]] = pickle.load(open(os.path.join(out, "weights", f"{a[0]}_{a[1]}_{a[2]}_{a[3]}".replace(" ", "-").replace("'", "") + ".pkl"), "rb"))
        say(f"Paper 4, exploration of the training tasks, {'QUICK TEST, not a result' if quick else 'full run'}, {time.strftime('%Y-%m-%d %H:%M')}. Judged on validation people; test people were not read. z: paired over people.\n"); ALL = {}
        for t in TASKS:
            tr, va = data[t]; F[t] = data[t]; n = va["person"].max() + 1; K = va["n_options"]; chance = np.log(K); ch = chance * va["score"].sum(); lossof = lambda k, x, s, who=t: W[who, k, x, s]["of"][t]["L"].astype(float); best = lambda k, x, who=t: min((lossof(k, x, s, who) for s in st), key=lambda l: l.sum())
            ceil = min((best("ceiling", h) for h in (16, 64)), key=lambda l: l.sum()); nets = {b: best("network", b) for b in B}; tog = {b: best("network", b, "together") for b in B}; std = {m: best("standard", m) for m in H.models_of(t)}; cop = {m: best("copies", m) for m in (1, 2, 3, 4)}
            each = lambda k, args: P.map(fit_job, [(t, k, x) for x in args]); parts = [q for q in PARTS if q != "told" or t == "horizon"]; s_, d_ = (150, 1) if quick else (2000, 2); path = []
            rf = os.path.join(out, "weights", f"{t}_rule.pkl"); old = pickle.load(open(rf, "rb")) if os.path.exists(rf) else None
            if old: way, i, m, Lm, Pm = old["way"], old["i"], old["copies"], old["Lm"], old["Pm"]; print(f"  {t}: the search is kept from the earlier run", flush=True)
            else: way = take_away(tr, va, va, parts, s_, d_, each, ch, lambda w, cost: print(f"  {t}: {len(w[0])} parts left" + (f", without {w[3]}" if w[3] else ""), flush=True)); i = smallest(way, ch); m, Lm, Pm = fewer_copies(way, i, tr, va, va, s_, d_, each, ch); pickle.dump(dict(way=[(w[0], host(w[1]), w[2], w[3]) for w in way], i=i, parts=way[i][0], copies=m, rule=host(Pm[m]), Lm=Lm, Pm=host(Pm)), open(rf + ".tmp", "wb")); os.replace(rf + ".tmp", rf)
            small, rule = Lm[m], Pm[m]
            every = [ceil, *nets.values(), *std.values(), *cop.values(), *[w[2] for w in way], small]; top = min(every, key=lambda l: l.sum()); f = M.floor(top, va, va["cue"]); say(f"=== {t}: {tr['person'].max() + 1} people to learn from, {n} to judge, {int(va['score'].sum())} choices, {K} options; best possible gain {chance - top.sum() / va['score'].sum():.3f} nats per choice; floor {f.mean():.3f} bits (SE {f.std(ddof=1) / np.sqrt(n):.3f})")
            say(f"  {'model':50s}{'loss':>8s}{'share of best (90% interval)':>31s}{'z: best beats it':>18s}")
            def line(name, l): a, lo, hi = M.share(l, top, va); say(f"  {name:50s}{l.sum() / va['score'].sum():8.4f}{f'{100 * a:.1f}% ({100 * lo:.1f}-{100 * hi:.1f})':>31s}{M.zscore(l, top, va) if l is not top else 0:18.1f}")
            for k, l in std.items(): line(k, l)
            for k, l in cop.items(): line(f"the one rule, {k} cop" + ("y" if k == 1 else "ies"), l)
            line("four copies, all parts", way[0][2]); line(f"smallest rule: {m} cop{'y' if m == 1 else 'ies'}{''.join(' + ' + q for q in way[i][0])}"[:50], small)
            for b in B: line(f"our network, price {b:g}", nets[b])
            for b in B: line(f"one network for all tasks, price {b:g}", tog[b])
            line("ceiling", ceil); g = lambda l: (ch - l.sum()) / (ch - top.sum()); say(f"  The way from all parts to none (what left, and the share that stays): all {g(way[0][2]):.1%}; " + "; ".join(f"-{w[3]} {g(w[2]):.1%}" for w in way[1:])); say(f"  The smallest rule: {m} cop{'y' if m == 1 else 'ies'} + {', '.join(way[i][0]) or 'nothing'} ({nums(rule)} numbers). With fewer copies: " + ", ".join(f"{k}: {g(l):.1%}" for k, l in Lm.items()))
            show = lambda ks: ", ".join(f"{k} {np.round(np.asarray(rule[k], float), 2).tolist()}" for k in ks); say("  Its numbers: " + show(("w",)) + "; speeds when chosen " + str(np.round(np.asarray(sg(rule["chosen"]), float), 2).tolist()) + ", when not " + str(np.round(np.asarray(sg(rule["other"]), float), 2).tolist()) + "".join("; " + q + ": " + show(part(q, m, K)) for q in way[i][0]))
            avg = {b: np.mean([lossof("network", b, s).sum() for s in st]) for b in B}; low = min(avg.values()); pr = max([b for b in B if ch - avg[b] >= KEEP * (ch - low)] or B); say(f"  Our network at the price that the plan would choose here ({pr:g}):")
            for s in st:
                q = W[t, "network", pr, s]["of"][t]; I = q["info"]; h = [j for j in range(4) if I[0][j] > OPEN]; e = [j for j in range(2) if I[1][j] > OPEN]; IN, GIN = N.IN + ["h1", "h2", "h3", "h4", "g1", "g2"], N.GIN + ["h1", "h2", "h3", "h4", "g1", "g2"]; into = sorted({IN[k] for j in h for k in range(10) if I[2][j][k] > OPEN} | {GIN[k] for j in e for k in range(9) if I[3][j][k] > OPEN}, key=IN.index)
                say(f"    start {s}: floor {M.floor(q['Z'].astype(float), va, va['cue']).mean():.3f}, enough {BITS * (K * I[0].sum() + I[1].sum()):.2f} bits; open: {', '.join([f'h{j + 1} {BITS * I[0][j]:.2f}' for j in h] + [f'g{j + 1} {BITS * I[1][j]:.2f}' for j in e]) or 'none'}; updated with {', '.join(into) or 'nothing'}")
            ALL[t] = dict(top=top, nets=nets, tog=tog, std=std, cop=cop, small=small, ceil=ceil, way=way, i=i, m=m, share=lambda l, c=ch, best_=top: (c - l.sum()) / (c - best_.sum()), avg=avg, pr=pr, floor=f.mean())
            if t == "horizon":
                y = va["gain"]; ch4 = va["choice"][:, :4]; mean = np.stack([(y[:, :4] * (ch4 == k)).sum(1) / np.maximum((ch4 == k).sum(1), 1) for k in (0, 1)], 1); fair = ((ch4 == 0).sum(1) == 2) & (mean[:, 0] != mean[:, 1]); long_ = va["screen"][:, 4, 1] > .5; worse = (mean[:, 1] < mean[:, 0]); say("  More choices left, freer choices? First free choice after seeing both options twice: how often the option with the lower average is chosen, 1 choice left against 6")
                def free(name, pick): a, b = pick[fair & ~long_].mean(), pick[fair & long_].mean(); say(f"    {name:45s}{a:7.1%} against {b:6.1%}")
                q1 = lambda pr_: np.where(worse, pr_[:, 4], 1 - pr_[:, 4]); free("people", (va["choice"][:, 4] == np.where(worse, 1, 0)).astype(float)); free("the smallest rule", q1(probs(run, rule, va))); s = min(st, key=lambda s: lossof("network", pr, s).sum()); free(f"our network, price {pr:g}", q1(probs("network", W[t, "network", pr, s]["p"], va))); s = min(st, key=lambda s: lossof("standard", "Wilson's model", s).sum()); free("Wilson's model", q1(probs(H.wilson_run, W[t, "standard", "Wilson's model", s]["p"], va)))
            say(); open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n(not finished)\n")
    # everything in one place
    price = max([b for b in B if np.mean([(np.log(data[t][1]["n_options"]) * data[t][1]["score"].sum() - ALL[t]["avg"][b]) / (np.log(data[t][1]["n_options"]) * data[t][1]["score"].sum() - min(ALL[t]["avg"].values())) for t in TASKS]) >= KEEP] or [min(B)])
    tavg = {b: np.mean([(np.log(data[t][1]["n_options"]) * data[t][1]["score"].sum() - np.mean([W["together", "network", b, s]["of"][t]["L"].sum() for s in st])) / (np.log(data[t][1]["n_options"]) * data[t][1]["score"].sum() - ALL[t]["top"].sum()) for t in TASKS]) for b in B}; both = max([b for b in B if tavg[b] >= KEEP * max(tavg.values())] or [min(B)])
    say(f"=== In one place. Share of the best model. The plan's rule (98%, averaged over tasks) chooses the price {price:g} for the networks of one task and {both:g} for the network of all tasks"); say(f"{'task':13s}{'standard':>10s}{'six kinds':>11s}{'4 copies':>10s}{'all parts':>11s}{'smallest':>10s}{'own network':>13s}{'one for all':>13s}{'ceiling':>9s}   the smallest rule")
    for t in TASKS: a = ALL[t]; g = a["share"]; k = H.OF[t][-1]; say(f"{t:13s}{g(a['std'][k]):10.1%}{g(a['std'][k + ', six kinds']):11.1%}{g(a['cop'][4]):10.1%}{g(a['way'][0][2]):11.1%}{g(a['small']):10.1%}{g(a['nets'][price]):13.1%}{g(a['tog'][both]):13.1%}{g(a['ceil']):9.1%}   {a['m']} cop{'y' if a['m'] == 1 else 'ies'} + {', '.join(a['way'][a['i']][0]) or 'nothing'}")
    say("\nWhat the tests of the registration would say on these validation people (exploration, not the test):")
    for t in TASKS:
        a = ALL[t]; va = data[t][1]; per = lambda l: M.per_person(l, va); m_ = M.per_person(va["score"], va); d_ = (per(a["nets"][price]) - per(a["tog"][both])); mean = d_.sum() / m_.sum(); r = np.random.default_rng(1).integers(0, len(m_), (4000, len(m_))); lo = np.quantile(d_[r].sum(1) / m_[r].sum(1), .05); k = H.OF[t][-1]
        say(f"  {t:13s} H1a one network for all against the task's own: {mean:+.4f} nats per choice, lower limit {lo:+.4f} (must be above -0.0100: {'yes' if lo > -.01 else 'NO'}); H1b it beats the standard model with z = {M.zscore(a['std'][k], a['tog'][both], va):.1f}, with six kinds z = {M.zscore(a['std'][k + ', six kinds'], a['tog'][both], va):.1f}; H6a four copies keep {M.share(a['cop'][4], a['top'], va)[1]:.1%} or more (limit 98%), the smallest rule {M.share(a['small'], a['top'], va)[1]:.1%} or more")
    say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n")
if __name__ == "__main__": main()
