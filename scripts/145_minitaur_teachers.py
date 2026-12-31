#!/usr/bin/env python3
"""Minitaur paper, Tests 2 and 3 and the described parts. Written December 30, 2026, before the registration of that paper and before script 102 trained a copy of Minitaur.

Test 1 is script 102's (frozen): a copy of one small network that is taught by Minitaur predicts 104 other people better than the first copy, which learned from the choices of the same 496 learners. Here:
  Test 2   only if Test 1 holds. A third copy is taught by the first copy: it learns from that copy's chances (its three starts together: the mean of the log chances, made to add up to 1). The copy taught by Minitaur beats the third copy, z > 1.645
  Test 3   only if Test 2 holds. A fourth copy is taught by the best readable model. The copy taught by Minitaur beats the fourth copy, z > 1.645
           Two models compete to be that teacher, both fitted to the choices of the same 80% of the learners as the first copy; the one that predicts the other 20% better is the teacher
             NOVA + momentum + routes, six kinds of player (script 122's version for groups of people, outcomes counted from 0), trained like the rivals of the law in Test 1 of paper 4: 72,000 steps
             the written rule of paper 4, three kinds of player: starts from the law's frozen numbers and is fitted further, three times, as "the law, fitted there" in Test 1 of paper 4
           Known: Minitaur learned from all 496, the readable models from 397 of them, like the first copy. Neither has numbers for single people. Both give their chances before a choice from the earlier choices only, as Minitaur does
Everything else is script 102's: the learners, the split into 80% and 20%, the four prices and the rule that picks one, three starts, 3,000 steps, the order of the batches, the scale of the outcomes, and the score (log chance of choices 2 to 100, mean of the
three starts, summed for a person; z = the sum of the people's differences / its standard error).

Described, with 95% intervals from 10,000 draws of the 104 people, no verdicts
  how much is passed on    (taught by Minitaur - first copy) / (Minitaur itself - first copy)
  fewer learners           the contest of Test 1 again in 3 separate groups of about 165 learners and in 8 separate groups of 62, dealt with a fixed seed; every group has its own 80% and 20%, scale and prices. A judged person's gain is averaged over the groups first
  where it is better       after a win and after a loss (by the sum of the last card), choices 2 to 50 and 51 to 100
Exploratory: what each copy carries from trial to trial (script 102's list).

  ~/.venvs/p4/bin/python scripts/145_minitaur_teachers.py rehearse                                       # made-up players only; saved apart
  ~/.venvs/p4/bin/python scripts/145_minitaur_teachers.py score --registered https://osf.io/XXXXX        # once, after script 102's score. If it stops, run it again: finished parts are kept
Writes output/minitaur/tests/summary.txt. Reads centaur/minitaur8b_memory.csv, centaur/minitaur8b_scores.csv and data-raw/p4_igt.csv through script 102, so Alejandro runs it. Needs scripts 80, 102, 122, 126, 129, 132 and 144, the frozen law, and script 102's networks.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NPROC"): os.environ.setdefault(v, "1")          # NPROC: one thread for JAX's own pool too. Same numbers, but 16 jobs side by side no longer stand in each other's way
import functools, hashlib, importlib.util, multiprocessing as mp, pickle, re, subprocess, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
def load(name, file):
    if name in sys.modules: return sys.modules[name]          # one copy of script 102 for all, so that its functions can be sent to the other processes
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
H = load("h8", "102_p4_h8.py"); FIRST, TAUGHT = H.COPIES; THIRD, FOURTH = "from the first copy", "from the readable model"; NOVA, RULE = "NOVA + momentum + routes, six kinds", "the written rule, three kinds"; ITSELF = "Minitaur itself"
FULL = dict(prices=tuple(H.PRICES), starts=tuple(H.STARTS), steps=H.STEPS, groups=(3, 8), nova=(2000, 11), rule=(4000, 3), draws=10000); SMALL = dict(prices=(3e-4, 1e-2), starts=(0, 1), steps=60, groups=(2, 3), nova=(40, 1), rule=(40, 2), draws=500)
C = SMALL if "rehearse" in sys.argv else FULL; OUT = os.path.join(ROOT, "output", "minitaur", "rehearsal" if C is SMALL else "tests"); CORES = max(2, min((os.cpu_count() or 2) - 2, 16)); G = {}
def version(): return hashlib.sha256(repr(C).encode() + b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("80_p4_network.py", "94_p4_models.py", "102_p4_h8.py", "122_p4_nova_games.py", "126_p4_fair_rivals.py", "129_p4_first_looks.py", "132_p4_exam.py", "144_minitaur_power.py", os.path.basename(__file__), os.path.join("..", "output", "p4", "frozen_exam", "law.pkl")))).hexdigest()[:10]
WORK = os.path.join(OUT, f"parts_{version()}"); at = lambda *n: os.path.join(WORK, re.sub(r"[^\w.-]+", "-", "_".join(map(str, n))) + ".pkl")
def save(f, x): os.makedirs(os.path.dirname(f), exist_ok=True); pickle.dump(x, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
def get(f): return pickle.load(open(f, "rb"))

# ------------------------------------------------------------------ the people
def split(people):
    """Script 102's split of some learners, and the scale that comes with it. people: choice, win, loss."""
    ch, win, loss = people; n = len(ch); o = np.random.default_rng(102).permutation(n); a, b = np.sort(o[:round(.8 * n)]), np.sort(o[round(.8 * n):]); return a, b, float(np.sqrt((win[a] ** 2 + loss[a] ** 2).mean()))
def lesson(people, target):
    """What a copy learns from (80%) and what its price is chosen with (20%). target: None = the person's choices."""
    a, b, s = split(people); return tuple(H.pack(*(v[i] for v in people), s, None if target is None else target[i]) for i in (a, b))
def deal(n): return {f"{k} groups, {i + 1}": np.sort(g) for k in C["groups"] for i, g in enumerate(np.array_split(np.random.default_rng([145, k]).permutation(n), k))}

# ------------------------------------------------------------------ the jobs, side by side
def ready(d): G.update(d)
def net_job(a):
    """One network, exactly as script 102 trains it. a: name of the lesson, price, start."""
    name, price, start = a; H.jax.config.update("jax_enable_x64", False); out = os.path.join(WORK, "nets"); os.makedirs(out, exist_ok=True); H.D.clear(); H.D[name] = G["lessons"][name]; return a, H.job((name, price, start, C["steps"], out))[1]
@functools.lru_cache(1)
def tools():
    X = load("p4exam", "132_p4_exam.py"); V = load("p4novagames", "122_p4_nova_games.py"); X.R6.ONE[NOVA] = (V.nova_run, V.nova_start("none", ["momentum", "routes"])); return X
def forms(X, people, idx, scale): d = H.pack(*(v[idx] for v in people), scale); del d["target"]; return X.carried({**d, "person": np.arange(len(idx))}, 1)
def model_job(a):
    """One readable model, fitted to the 80%: its loss on the 20%, and its chances for all learners before every choice."""
    name, s = a; f = at("model", name, s); t0 = time.time()
    if os.path.exists(f): return a, 0.
    H.jax.config.update("jax_enable_x64", True); X = tools(); jnp = X.jnp; people = G["learners"]; i, j, scale = split(people); X.digits(True); tr, va, all_ = (forms(X, people, k, scale) for k in (i, j, np.arange(len(people[0]))))
    if name == NOVA:
        steps, again = C["nova"]; p, _ = X.R6.fair_fit(NOVA, 6, X.plain(tr), X.plain(va), None, steps, again, at("rounds", name, s)); run = X.R6.model(NOVA, 6)[0]; q = X.R6.wide(p); loss = X.M.losses(run, q, X.plain(va)); ask = lambda x: run(q, X.M.arrays(X.plain(all_), x), 4)
    else:
        law = X.get(os.path.join(X.FROZEN, "law.pkl")); assert law["kind"] == "rule" and len(law["p"]["rest"]["share"]) == 3; run = X.law_run(law); X.S9.F["igt"], X.S9.GAP["igt"] = (tr, va), 1.; steps = C["rule"][0]; q = X.S9.together(run, X.law_start(law, s), ["igt"], steps, s, .02, every=max(20, min(200, steps // 2))); p = X.E.host(q); loss = X.S9.losses(run, q, va); ask = lambda x: run(q, X.S9.batch(all_, x), 4)
    n = len(people[0]); P = np.concatenate([np.exp(np.asarray(ask(np.arange(b, min(b + 128, n))), float)) for b in range(0, n, 128)]); assert P.shape == (n, people[0].shape[1], 4) and np.abs(P.sum(-1) - 1).max() < 1e-6 and np.isfinite(P).all()
    back = -np.log(np.take_along_axis(P[j], people[0][j][..., None], -1)[..., 0]); assert abs(back.sum() - np.asarray(loss, float).sum()) < 1e-3 * back.size ** .5, "the chances do not give the model's own loss"; assert np.isfinite(back).all()
    X.jax.clear_caches(); X.digits(False); save(f, dict(p=p, loss=float(back.mean()), P=P / P.sum(-1, keepdims=True))); return a, (time.time() - t0) / 60
def job(a): return a, (net_job if a[0] == "net" else model_job)(a[1])[1]
def pick(name):
    """The three networks of a copy at the price that script 102's rule picks: the largest that keeps 98% of the best price."""
    R = {p: [get(os.path.join(WORK, "nets", f"{name.replace(' ', '_')}_{p}_{s}.pkl")) for s in C["starts"]] for p in C["prices"]}; g = {p: np.log(4) - np.mean([r["loss"] for r in R[p]]) for p in R}; assert np.isfinite(list(g.values())).all(), f"a network of {name} has no finite loss: the scoring stops (registered as a deviation)"; top = max(g.values()); price = max([p for p in g if g[p] >= H.KEEP * top] or [max(g, key=g.get)]); return R[price], price
def judged(nets, scale, test): d = H.pack(*test, scale); return np.mean([(d["target"] * H.lps(r["p"], d)).sum(-1) for r in nets], 0)[:, 1:]

# ------------------------------------------------------------------ the run
def run(learners, teacher, test, others, first, taught, say, t0):
    """learners, test: choice, win, loss. teacher: Minitaur's chances for the learners. others: log chances of the judged choices. first, taught: script 102's networks. Returns whether Tests 2 and 3 hold on their own."""
    n = len(learners[0]); scale = split(learners)[2]; every = [(p, s) for s in C["starts"] for p in C["prices"]]; H.jax.config.update("jax_enable_x64", False); parts = deal(n); some = {k: tuple(v[g] for v in learners) for k, g in parts.items()}; lessons = {f"{k}, {c}": lesson(some[k], None if c == FIRST else teacher[g]) for k, g in parts.items() for c in (FIRST, TAUGHT)}
    models = [("model", (NOVA, 0))] + [("model", (RULE, s)) for s in range(C["rule"][1])]; small = [("net", (k, p, s)) for k in lessons for p, s in every]; i = 0; total = len(models) + len(small) + 2 * len(every); print(f"{total} parts on {CORES} cores", flush=True)
    for v in others.values(): assert v.shape == (len(test[0]), test[0].shape[1] - 1) and np.isfinite(v).all(), "the log chances of a model do not fit the judged choices"
    def told(q):
        nonlocal i
        for a, m in q: i += 1; print(f"  {i}/{total} {', '.join(map(str, a[1]))}: {m:.1f} minutes; {(time.time() - t0) / 60:.0f} in all", flush=True)
    def pool(n, data): return mp.get_context("spawn").Pool(n, initializer=ready, initargs=(data,))
    def work(todo, data):
        with pool(CORES, data) as q: told(q.imap_unordered(job, todo, 1))
    k = min(len(models), max(1, CORES // 4))          # the readable models (64-bit) and the networks (32-bit) never share a process
    with pool(k, dict(learners=learners)) as one, pool(max(1, CORES - k), dict(lessons=lessons)) as two: slow = one.imap_unordered(job, models, 1); told(two.imap_unordered(job, small, 1)); told(slow)
    best = {NOVA: get(at("model", NOVA, 0)), RULE: min((get(at("model", RULE, s)) for s in range(C["rule"][1])), key=lambda r: r["loss"])}; readable = min(best, key=lambda k: best[k]["loss"])
    whole = H.pack(*learners, scale); own = np.exp(np.mean([H.lps(r["p"], whole) for r in first], 0)); own /= own.sum(-1, keepdims=True); work([("net", (k, p, s)) for p, s in every for k in (THIRD, FOURTH)], dict(lessons={THIRD: lesson(learners, own), FOURTH: lesson(learners, best[readable]["P"])}))
    say(f"\n{n} learners, {len(test[0])} other people are judged on choices 2 to {test[0].shape[1]}; outcomes divided by {scale:.1f}"); say("The readable models, log chance per choice of the 20% (all their choices): " + "; ".join(f"{k} {-v['loss']:.4f}" for k, v in best.items()) + f". THE READABLE TEACHER: {readable}")
    nets, price = {FIRST: first, TAUGHT: taught}, {}
    for k in (THIRD, FOURTH): nets[k], price[k] = pick(k)
    say("Prices that the rule picked: " + "; ".join(f"{k} {v:g}" for k, v in price.items())); L = {k: judged(v, scale, test) for k, v in nets.items()}; L.update(others); assert all(np.isfinite(v).all() for v in L.values()), "a copy gives a chance that is not a number: the scoring stops (registered as a deviation)"; ch, win, loss = test; T = ch.shape[1]; lost = (win - loss)[:, :-1] < 0; late = np.broadcast_to(np.arange(2, T + 1) > T // 2, lost.shape)
    I = np.random.default_rng(145).integers(0, len(ch), (C["draws"], len(ch)))
    def rate(x, w):
        """Mean of x per choice where w, with a 95% interval over people."""
        a, b = (x * w).sum(1), w.sum(1).astype(float); q = a[I].sum(1) / np.maximum(b[I].sum(1), 1); return f"{a.sum() / b.sum():+.4f} ({np.quantile(q, .025):+.4f} to {np.quantile(q, .975):+.4f})"
    say(f"\nLog chance per choice (guessing {-np.log(4):.4f})\n  {'':26s}{'all':>9s}{'after a win':>13s}{'after a loss':>14s}{'2 to ' + str(T // 2):>11s}{str(T // 2 + 1) + ' to ' + str(T):>11s}"); mean = lambda v, w: (v * w).sum() / w.sum(); one = np.ones_like(lost)
    for k, v in L.items(): say(f"  {('copy ' if k in nets else '') + k:26s}{mean(v, one):9.4f}{mean(v, ~lost):13.4f}{mean(v, lost):14.4f}{mean(v, ~late):11.4f}{mean(v, late):11.4f}")
    def against(k): x = (L[TAUGHT] - L[k]).sum(1); return H.z_of(x), f"{x.sum():+.1f} in all, {rate(L[TAUGHT] - L[k], one)} per choice, better for {np.mean(x > 0):.0%} of the people, z = {H.z_of(x):.2f}"
    z = {k: against(k) for k in (FIRST, THIRD, FOURTH)}; ok = {k: z[k][0] > H.Z95 for k in z}; word = lambda k, before: ("HOLDS" if ok[k] else "DOES NOT HOLD" + (": the difference goes the other way" if z[k][0] < -H.Z95 else "")) if before else f"DOES NOT COUNT, because the test before it does not hold (alone: {'z is above' if ok[k] else 'z is not above'} the limit)"
    say(f"\nTHE TESTS. The copy taught by Minitaur against\n  1 the first copy, taught by people's choices (script 102): {z[FIRST][1]}\n    Test 1 {word(FIRST, True)}\n  2 the third copy, taught by the first copy: {z[THIRD][1]}\n    TEST 2 {word(THIRD, ok[FIRST])}\n  3 the fourth copy, taught by {readable}: {z[FOURTH][1]}\n    TEST 3 {word(FOURTH, ok[FIRST] and ok[THIRD])}")
    say("\nDESCRIBED (95% intervals over the judged people)"); b = (L[ITSELF] - L[FIRST]).sum(1); r = b[I].sum(1); safe = (r > 0).all(); part = lambda k: (lambda c: f"{c.sum() / b.sum():.0%} ({np.quantile(c[I].sum(1) / r, .025):.0%} to {np.quantile(c[I].sum(1) / r, .975):.0%})")((L[k] - L[FIRST]).sum(1))
    say("  How much is passed on, as a share of the way from the first copy to Minitaur: " + (f"the taught copy {part(TAUGHT)}; for comparison, the third copy {part(THIRD)}, the fourth copy {part(FOURTH)}" if safe else "Minitaur itself is not better than the first copy in every draw of people, so no share is given"))
    say("  How many people a teacher is worth: log chance per choice of the two copies, and the gain"); say(f"    {n:>4d} learners: first {L[FIRST].mean():.4f}, taught {L[TAUGHT].mean():.4f}, gain {rate(L[TAUGHT] - L[FIRST], one)}")
    for k in C["groups"]:
        mine = [g for g in some if g.startswith(f"{k} groups")]; m = {c: np.stack([judged(pick(f"{g}, {c}")[0], split(some[g])[2], test) for g in mine]) for c in (FIRST, TAUGHT)}; size = sorted({len(parts[g]) for g in mine}); gain = (m[TAUGHT] - m[FIRST]).mean((1, 2))
        say(f"    {'/'.join(map(str, size)):>4s} learners, {k} groups: first {m[FIRST].mean():.4f}, taught {m[TAUGHT].mean():.4f}, gain {rate((m[TAUGHT] - m[FIRST]).mean(0), one)}; in each group " + ", ".join(f"{x:+.4f}" for x in gain))
    say("    The intervals say what other judged people would do to the gain, with these learners. What other learners would do can be seen from the groups")
    say("  Where the copy taught by Minitaur is better, gain per choice"); say(f"    {'against':26s}{'after a win':>31s}{'after a loss':>31s}{'choices 2 to ' + str(T // 2):>31s}{'choices ' + str(T // 2 + 1) + ' to ' + str(T):>31s}")
    for k in (FIRST, THIRD, FOURTH): say(f"    {'copy ' + k:26s}" + "".join(f"{rate(L[TAUGHT] - L[k], w):>31s}" for w in (~lost, lost, ~late, late)))
    H.COPIES = tuple(nets); H.reading(nets, say); H.COPIES = (FIRST, TAUGHT); return z, readable
def rehearse(say, t0):
    """Made-up players and a watcher as the teacher (script 144). The whole way with few steps, and three things that must be true."""
    P = load("power", "144_minitaur_power.py"); sys.modules["h8"] = H; good = True; rng = lambda *k: np.random.default_rng([145, *k]); n = 90; ch, W, L, _ = P.world(n, rng(1)); te = P.world(60, rng(2)); imagined = P.persons(200, rng(3)); teacher, itself = P.watch(ch, W, L, imagined), P.watch(te[0], te[1], te[2], imagined); lp = lambda Q, c: np.log(np.maximum(np.take_along_axis(Q, c[..., None], -1)[..., 0], 1e-6))[:, 1:]
    def line(ok, s): nonlocal good; good &= bool(ok); say(f"{'PASS' if ok else 'FAIL'}  {s}")
    chosen, scale = H.train((ch, W, L), teacher, os.path.join(WORK, "h8"), list(C["prices"]), list(C["starts"]), C["steps"], say); a, b, s = split((ch, W, L)); line(abs(s - scale) < 1e-9, "the split and the scale are script 102's")
    G["lessons"] = {TAUGHT: lesson((ch, W, L), teacher)}; j = (TAUGHT, C["prices"][0], C["starts"][0]); net_job(j); one = get(os.path.join(WORK, "nets", f"{TAUGHT.replace(' ', '_')}_{j[1]}_{j[2]}.pkl")); two = get(os.path.join(WORK, "h8", f"{TAUGHT.replace(' ', '_')}_{j[1]}_{j[2]}.pkl")); d = abs(one["loss"] - two["loss"]); line(d < 1e-6, f"a copy trained here is the copy that script 102 trains (difference in its loss {d:.0e})")
    z, _ = run((ch, W, L), teacher, te[:3], {ITSELF: lp(itself, te[0])}, chosen[FIRST], chosen[TAUGHT], say, t0); lines = []; H.compare(chosen, scale, te[:3], {}, lines.append); other = float(re.search(r"z = (-?[\d.]+)", lines[-1]).group(1)); line(abs(z[FIRST][0] - other) < .006, f"Test 1 counted here and in script 102: z = {z[FIRST][0]:.2f} and {other:.2f}")
    d = P.world(6, rng(4)); X = tools(); X.digits(True); q = X.R6.model(NOVA, 6); p = X.H.shaken(q[1](X.jax.random.PRNGKey(1)), X.jax.random.PRNGKey(2)); law = X.get(os.path.join(X.FROZEN, "law.pkl")); c2, w2, l2 = d[0].copy(), d[1].copy(), d[2].copy(); c2[:, 50:] = 0; w2[:, 50:] = 7.; l2[:, 50:] = 900.; f1, f2 = (forms(X, v, np.arange(6), 100.) for v in (d[:3], (c2, w2, l2))); worst = 0.
    for g in (lambda f: q[0](p, X.M.arrays(X.plain(f), np.arange(6)), 4), lambda f: X.law_run(law)(X.law_start(law), X.S9.batch(f, np.arange(6)), 4)): worst = max(worst, float(np.abs(np.asarray(g(f1))[:, :51] - np.asarray(g(f2))[:, :51]).max()))
    line(worst < 1e-9, f"the readable teachers do not see the present choice or later ones ({worst:.0e})"); say("\n" + ("THE REHEARSAL PASSED" if good else "THE REHEARSAL FAILED")); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; f = os.path.join(OUT, "summary.txt"); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); t0 = time.time()
    if what not in ("rehearse", "score"): sys.exit("Say rehearse or score.")
    if what == "score" and os.path.exists(f): sys.exit("output/minitaur/tests/summary.txt exists. Every step is scored once.")
    os.makedirs(WORK, exist_ok=True); say(f"Minitaur paper, Tests 2 and 3, {time.strftime('%Y-%m-%d %H:%M')}" + (". REHEARSAL ON MADE-UP PLAYERS, not a result" if what == "rehearse" else ""))
    if what == "rehearse": ok = rehearse(say, t0)
    else:
        url = next((a for a in sys.argv[2:] if re.search(r"osf\.io/[a-z0-9]{5}", a.lower())), None)
        if "--registered" not in sys.argv or not url or "nxe5z" in url.lower(): sys.exit("Add the registration of the Minitaur paper: --registered https://osf.io/XXXXX (nxe5z is paper 4's)")
        me = os.path.relpath(os.path.abspath(__file__), ROOT)
        if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", me], cwd=ROOT).returncode or subprocess.run(["git", "ls-files", "--error-unmatch", me], cwd=ROOT, capture_output=True).returncode: sys.exit("This script is not committed as it is.")
        done = os.path.join(H.RES, "3_h8.txt"); text = open(done).read() if os.path.exists(done) else ""; m = re.search(r"H8\. .* z = (-?[\d.]+): H8 (holds|does not hold)", text)
        if not m: sys.exit("Test 1 comes first (script 102, score).")
        import p4_guard; p4_guard.check(); A, B = H.teach_and_test(); X = H.igt(); assert set(X) == set(A) | set(B), "the people are not the same as in data-raw/p4_igt.csv"
        for Q in (A, B): assert all((Q[k][0] == X[k][0]).all() for k in Q), "Minitaur's file and the IGT file do not hold the same choices"
        a, b = sorted(A), sorted(B); col = lambda ks: tuple(np.array([X[k][i] for k in ks]) for i in range(3)); learners, test = col(a), col(b); say(f"Registered: {url}"); chosen = {}
        for c in H.COPIES:          # script 102's own networks, at the price that it chose
            R = {p: [get(os.path.join(H.RES, "h8", f"{c.replace(' ', '_')}_{p}_{s}.pkl")) for s in H.STARTS] for p in H.PRICES}; g = {p: np.log(4) - np.mean([r["loss"] for r in R[p]]) for p in R}; assert np.isfinite(list(g.values())).all(), "a network of script 102 has no finite loss: the scoring stops (registered as a deviation)"; top = max(g.values()); price = max([p for p in g if g[p] >= H.KEEP * top] or [max(g, key=g.get)]); chosen[c] = R[price]; assert re.search(rf"  {c}\s+predicted above chance.*-> price {price:g}\b", text), "this is not the price that script 102 chose"
        d = H.pack(*test, split(learners)[2]); x = sum(s * np.mean([(d["target"] * H.lps(r["p"], d)).sum(-1) for r in chosen[c]], 0)[:, 1:].sum(1) for c, s in ((TAUGHT, 1), (FIRST, -1))); assert abs(H.z_of(x) - float(m.group(1))) < .006, "Test 1 is not found again"
        itself = np.log(np.maximum(np.take_along_axis(np.array([B[k][1] for k in b]), test[0][..., None], -1)[..., 0], 1e-6))[:, 1:]; run(learners, np.array([A[k][1] for k in a]), test, {"NOVA, own numbers (paper 2)": np.array([X[k][3] for k in b]), ITSELF: itself}, chosen[FIRST], chosen[TAUGHT], say, t0); ok = True
    say(f"\n{(time.time() - t0) / 60:.0f} minutes.")
    with open(f + ".part", "w") as h: h.write("\n".join(S) + "\n")
    os.replace(f + ".part", f); print("->", os.path.relpath(f, ROOT)); sys.exit(not ok)
if __name__ == "__main__": main()
