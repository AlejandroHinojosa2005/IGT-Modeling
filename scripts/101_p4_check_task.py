#!/usr/bin/env python3
"""Paper 4: the check task. How well does the network of all tasks predict a game that it never saw? Written December 27, 2026, before the registration.

The IGT is one game that the network never trained on. If it does badly there, is that because of the IGT, or because every new game is hard? Dubois & Hauser (2022) is the second new game:
three apple trees; first some apples from them are shown, then the player picks 1 or 6 times, and knows how many. The network of all tasks (frozen by script 97) predicts it as it is: nothing
is fitted. The result is described, not tested. It is scored after the test people (script 97, step test) and before the IGT (step igt).

What is scored: the people of the locked test group (131). Yardsticks, fitted to this game's own training and validation people (so they know the game, and the network does not):
  the ceiling    an unrestricted network (the better of 16 and 64 units)
  four copies    of the one rule, without parts
  the rule       of H6: four copies and the seven parts that were found in the six training games, with one and with three kinds of player (added December 28, 2026). Its parts were fixed before this
                 game was opened, so it also shows whether one rule reaches a new game when only its numbers are fitted
Share = what a model predicts above chance / what the best of the yardsticks predicts above chance. The same share on the games that it did train on is in the result of step test.
How the game is written for the network: an option is a place on the screen (left, middle, right). Apples that are shown first count as picks that are learned from and not predicted, as the forced
picks of the Horizon game do. Choices left: as in the Horizon game. An apple's size is a gain, divided by the root mean square over the training people.

  ~/.venvs/p4/bin/python scripts/101_p4_check_task.py rehearse                                         # made-up people only
  ~/.venvs/p4/bin/python scripts/101_p4_check_task.py format                                           # do the files of 60 training people have the expected form? Says nothing about choices
  ~/.venvs/p4/bin/python scripts/101_p4_check_task.py score --registered https://osf.io/XXXXX          # once, after step test and before step igt
Writes output/p4/score/check_format.txt and 1b_check_task.txt. Needs scripts 80, 86, 95, 109, 113, p4_split, output/p4/registered.json and output/p4/frozen/.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import glob, hashlib, importlib.util, json, multiprocessing as mp, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
E = load("p4explore", "95_p4_explore.py"); M, N = E.M, E.N; OUT = os.path.join(ROOT, "output", "p4"); RES = os.path.join(OUT, "score"); LONGEST = 11

# ------------------------------------------------------------------ the files
def text(x):
    while isinstance(x, np.ndarray): x = x.ravel()[0] if x.size else ""
    return str(x)
def one_person(path):
    """Games x 11 rows: option (0 to 2, by place), size, was it a pick of the player; and the number of picks of each game (1 or 6)."""
    import scipy.io
    u = scipy.io.loadmat(path, variable_names=["user"])["user"][0, 0]; log = u["log"]; name = [text(x).strip() for x in u["log_desc"].ravel()]; at = {k: name.index(k) for k in ("Blocktrial", "Horizon", "TreeA", "TreeB", "TreeC", "TreeD", "Size", "PressedKey", "TreeLeft", "TreeMiddle", "TreeRight")}
    log = log[~np.isnan(log).all(1) & (np.nan_to_num(log) != 0).any(1)]; c = lambda k: log[:, at[k]]; assert len(log) == 2900, "not 2,900 rows"; tree = np.stack([c("Tree" + k) for k in "ABCD"], 1) == 1; assert (tree.sum(1) == 1).all(), "a row without exactly one tree"
    place = np.stack([c("TreeLeft"), c("TreeMiddle"), c("TreeRight")], 1); hit = place == (tree.argmax(1) + 1)[:, None]; assert (hit.sum(1) == 1).all(), "a tree that is not on the screen"; own = ~np.isnan(c("PressedKey")); g = c("Blocktrial"); games = np.unique(g); assert len(games) == 400, "not 400 games"
    ch, size, mine, free = np.full((400, LONGEST), np.nan), np.full((400, LONGEST), np.nan), np.zeros((400, LONGEST)), np.zeros(400)
    for i, k in enumerate(games):
        w = g == k; n = int(w.sum()); f = int(own[w].sum()); H = c("Horizon")[w]; assert f in (1, 6) and n <= LONGEST and (H == H[0]).all() and f == {6: 1, 11: 6}.get(int(H[0])), "the picks of a game do not fit its horizon"; o = own[w]; assert not o[:n - f].any() and o[n - f:].all(), "shown apples and picks are mixed"
        assert (place[w] == place[w][0]).all(), "the trees move within a game"; ch[i, :n], size[i, :n], mine[i, :n], free[i] = hit[w].argmax(1), c("Size")[w], o, f
    return ch, size, mine, free
def pack(ch, size, mine, free, who, scale):
    n, T = ch.shape; on = ~np.isnan(ch); picks = np.cumsum(mine, 1); after = np.clip(free[:, None] - picks, 0, 6) * on; before = np.clip(free[:, None] - (picks - mine), 0, 6) * on; reset = np.zeros((n, T)); reset[:, 0] = 1; f = lambda v: np.asarray(v, np.float32)
    return dict(choice=np.where(on, ch, 0).astype(np.int32), gain=f(np.nan_to_num(size) / scale), loss=np.zeros((n, T), np.float32), left=f(after / 6), reset=f(reset), score=f(mine), seen=f(on), n_options=3, batch=960, person=np.unique(who, return_inverse=True)[1].ravel(), screen=f(np.stack([before / 6, np.broadcast_to((free == 6)[:, None], before.shape)], -1)))
def files(ok): return [f for f in sorted(glob.glob(os.path.join(ROOT, "data-raw", "dubois_hauser_2022", "**", "raw", "user_*.mat"), recursive=True)) if re.search(r"user_(\d+)\.mat$", f).group(1) in ok]
def group(part, scale=None, allow_test=False):
    from p4_split import people
    F = files(people("dubois", part, allow_test)) if part == "test" else files(people("dubois", part)); X = [one_person(f) for f in F]; ch, size, mine = (np.concatenate([x[k] for x in X]) for k in range(3)); free = np.concatenate([x[3] for x in X]); scale = scale or float(np.sqrt(np.nanmean(size ** 2))); return pack(ch, size, mine, free, np.repeat(np.arange(len(F)), 400), scale), scale

# ------------------------------------------------------------------ the scoring
def yard_job(a):
    kind, x, start, steps = a; tr, va = E.F["check"]
    if kind == "common": X = load("p4small", "113_p4_small_rule.py"); p = X.fit_rule(tr, va, 4, X.COMMON, 1, None, steps, x); q = X.fit_rule(tr, va, 4, X.COMMON, 3, p, steps, x); l = lambda p, k: float(X.M.losses(X.runner(k), p, va).sum()); l1, l3 = l(p, 1), l(q, 3); E.jax.config.update("jax_enable_x64", False); return a, (E.host(p), E.host(q)), (l1, l3)
    p = M.fit(M.gru_run, lambda k: M.gru_init(E.jax.random.fold_in(k, start), 3, x, 2), tr, va, 2 * steps, 3e-3, 1)[1] if kind == "ceiling" else M.fit(M.trace_run, lambda k: M.trace_init(E.jax.random.fold_in(k, start), x), tr, va, steps, .02, 1)[1]
    return a, E.host(p), float(M.losses(M.gru_run if kind == "ceiling" else M.trace_run, p, va).sum())
def score(nets, tr, va, te, say, steps=3000, starts=(0, 1, 2)):
    jobs = [("ceiling", h, s, steps) for h in (16, 64) for s in starts] + [("rule", 4, s, steps) for s in starts] + [("common", len(starts), 0, 2 * steps // 3)]
    with mp.get_context("spawn").Pool(min(len(jobs), max(2, (os.cpu_count() or 2) - 2)), initializer=E.ready, initargs=({"check": (tr, va)},)) as P: got = P.map(yard_job, jobs, 1)
    pick = lambda kind: min((g for g in got if g[0][0] == kind), key=lambda g: g[2])[1]; net = np.mean([E.net_losses(p, te)[0] for p in nets], 0).astype(float); ceil = M.losses(M.gru_run, pick("ceiling"), te); rule = M.losses(M.trace_run, pick("rule"), te); X = load("p4small", "113_p4_small_rule.py"); one, three = (X.M.losses(X.runner(k), p, te).astype(float) for k, p in zip((1, 3), pick("common"))); top = min((ceil, rule, one, three), key=lambda l: l.sum()); chance = np.log(3) * te["score"]; n = te["score"].sum(); per = lambda w: (net * w).sum() / w.sum()
    say(f"{te['person'].max() + 1} people, {int(n)} choices, three options\n"); say(f"  {'model':44s}{'loss':>8s}{'share of the best (90% interval)':>38s}{'better than chance, z':>24s}")
    for name, l in (("the network of all tasks, nothing fitted here", net), ("four copies, fitted to this game", rule), ("the rule of H6, fitted to this game", one), ("the rule of H6, three kinds of player", three), ("the ceiling, fitted to this game", ceil)): a, lo, hi = M.share(l, top, te); say(f"  {name:44s}{l.sum() / n:8.4f}{f'{a:.1%} ({lo:.1%} to {hi:.1%})':>38s}{M.zscore(chance, l, te):24.1f}")
    say(f"  {'chance':44s}{np.log(3):8.4f}"); long_ = te["screen"][:, 0, 1] > .5; first = np.cumsum(te["score"], 1) == 1; first &= te["score"] > 0; say("\nWhere it does well or badly: loss per choice, the network and (the ceiling)"); c = lambda w: f"{(net * w).sum() / w.sum():.3f} ({(ceil * w).sum() / w.sum():.3f})"
    for name, w in (("one pick in the game", first & ~long_[:, None]), ("six picks, the first one", first & long_[:, None]), ("six picks, the later ones", (te["score"] > 0) & ~first)): say(f"  {name:28s}{c(w * 1.)}")
    return M.share(net, top, te)

# ------------------------------------------------------------------ the rehearsal
def made_up(people, rng, games=60):
    n = people * games; mu = rng.uniform(3, 8, (n, 3)); free = np.where(np.arange(n) % 2 == 0, 1, 6); shown = rng.choice([2, 4, 5], n); ch, size, mine = np.full((n, LONGEST), np.nan), np.full((n, LONGEST), np.nan), np.zeros((n, LONGEST)); Q, r = np.full((n, 3), 5.5), np.arange(n)
    for t in range(LONGEST):
        z = Q * 1.2; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.where(t < shown, rng.integers(0, 3, n), np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), 2)); on = t < shown + free; o = np.clip(np.round(mu[r, j] + rng.normal(0, .8, n)), 2, 10); ch[on, t], size[on, t] = j[on], o[on]; mine[:, t] = on & (t >= shown); Q[r[on], j[on]] += .5 * (o - Q[r, j])[on]
    return pack(ch, size, mine, free, np.repeat(np.arange(people), games), 6.)
def rehearse(say):
    say("Rehearsal of the check task on made-up people. No person's data.\n"); H = load("p4models", "94_p4_models.py"); mk = lambda t, n, k: E.slim(H.made_up(t, n, np.random.default_rng([101, k]))[0]); p, _ = N.train([mk("horizon", 30, 1), mk("two-armed", 30, 2)], [mk("horizon", 10, 3)], 1e-3, seed=0, steps=400, warmup=100); tr, va, te = (made_up(n, np.random.default_rng([101, n])) for n in (40, 20, 30))
    ok = (te["score"].sum(1) == np.where(te["screen"][:, 0, 1] > .5, 6, 1)).all() and (te["score"] <= te["seen"]).all() and np.isclose(te["left"].min(), 0) and np.isclose(te["left"].max(), 1); s, lo, hi = score([p], tr, va, te, say, 800, (0,)); good = ok and s > .3; say(f"\n  {'PASS' if ok else 'FAIL'}  picks, shown apples and choices left are counted as they should be\n  {'PASS' if s > .3 else 'FAIL'}  a network that saw only other made-up games predicts something here: share {s:.0%}"); say("\n" + ("THE REHEARSAL PASSED" if good else "THE REHEARSAL FAILED")); return good

def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; os.makedirs(RES, exist_ok=True); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); write = lambda f: (open(os.path.join(RES, f), "w").write("\n".join(S) + "\n"), print("-> output/p4/score/" + f)); say(f"Paper 4, the check task (Dubois & Hauser, 2022), {time.strftime('%Y-%m-%d %H:%M')}")
    if what == "rehearse": ok = rehearse(say); write("check_rehearsal.txt"); sys.exit(not ok)
    if what == "format":
        from p4_split import people
        F = files(people("dubois", "train"))[:60]; bad = {}
        for f in F:
            try: ch, size, mine, free = one_person(f); assert (free == 1).sum() == 200, "not 200 games with one pick"
            except AssertionError as e: bad[str(e)] = bad.get(str(e), 0) + 1
        say(f"{len(F)} training people. The form of the files only; nothing about choices is counted.\n" + ("PASS: every file has 400 games of 2 to 5 shown apples and 1 or 6 picks, with all three trees in place" if not bad else "FAIL: " + "; ".join(f"{k} ({v} files)" for k, v in bad.items()))); write("check_format.txt"); sys.exit(bool(bad))
    if what != "score": sys.exit("Say rehearse, format or score.")
    url = next((a for a in sys.argv[2:] if re.search(r"osf\.io/[a-z0-9]{5}", a.lower())), None)
    if "--registered" not in sys.argv or not url: sys.exit("This game is read only after the registration: add --registered https://osf.io/XXXXX")
    if os.path.exists(os.path.join(RES, "1b_check_task.txt")): sys.exit("output/p4/score/1b_check_task.txt exists. Every step is scored once.")
    if not os.path.exists(os.path.join(RES, "1_test_people.txt")): sys.exit("The test people come first (script 97, step test).")
    if os.path.exists(os.path.join(RES, "2_igt.txt")): say("Note: the IGT was scored before this. The plan has it the other way round.")
    G = json.load(open(os.path.join(OUT, "registered.json"))); price = G["price of the network of all tasks"]; W = lambda s: os.path.join(OUT, "frozen", "weights", f"together_network_{price}_{s}.pkl"); same = all(hashlib.sha256(open(W(s), "rb").read()).hexdigest() == G["frozen files"][os.path.basename(W(s))] for s in E.STARTS); assert same, "these are not the registered networks"; nets = [E.pickle.load(open(W(s), "rb"))["p"] for s in E.STARTS]
    say(f"Registered: {url}. Described, not tested. Network of all tasks, price {price:g}, {len(nets)} starts.\n"); tr, scale = group("train"); va, te = group("validation", scale)[0], group("test", scale, True)[0]; score(nets, tr, va, te, say); write("1b_check_task.txt")
if __name__ == "__main__": main()
