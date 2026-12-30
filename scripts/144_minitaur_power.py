#!/usr/bin/env python3
"""Minitaur paper: how strong is the planned test, and what would a win mean? Made-up players only. Written December 30, 2026, before the run and before the registration of that paper.

The planned test (script 102, "H8"): two copies of one small network learn from the same 496 players. One learns the deck that the person chose, the other the four chances that a teacher (Minitaur) gave before
that choice. The copy from the teacher should predict 104 other people better, z > 1.645. The rehearsal of script 102 had 48 players and one start, so it cannot say how strong the test is. Here:
  the players  a made-up person learns from wins and losses at two speeds, forgets, has a pull to the last deck, momentum and routes; three kinds of player, and everybody has own numbers. The network does not have this rule
  learners     496 players as planned, and the first 160 and 60 of them: with few people a teacher should help more, and clinics have few people
  teachers     every teacher sees only what has happened so far, never a player's own numbers. It gives its chances before each choice, as Minitaur did
               watcher     knows what kinds of players exist: it imagines 1,000 of them, and trusts those most that would have chosen like this person so far. (Is 1,000 enough? With 12,000 it predicts 64 players as well: -1.0907
                           against -1.0907 per choice; with 250: -1.0915. After 100 choices it still leans on about 37 of the 1,000)
               half blind  the same, but its imagined players have no momentum and no routes: a good teacher that misses something
               loud        the watcher, but too sure of itself (its chances to the power 1.6)
               itself      knows nothing more: the copy that learned from people (its three starts together) gives its own chances for the same players. If a copy of these wins too, then a win shows only that chances are softer lessons than choices, and
                           not that the teacher knows more
  the test     each copy is judged on 2,000 new players; 1,000 groups of 104 are drawn from them. Strength = the share of the groups with z > 1.645
  settings     script 102's own functions, prices, starts, steps and rule for the price. Five samples of players
There is no rule here that picks a design. The players are made up, so the design of the study may be chosen after this run; the choice and its reason then stand in the registration, before Minitaur's copies are trained.
Changed on December 30, 2026, before the first run, after an outside audit (Gemini). The first draft had teachers who knew every player's true chances, half of script 102's prices and two of its three starts, and a rule that
would have taken fewer learners if 496 did not suffice. Such a rule only makes the other copy worse. A second audit found no mistake in the lessons, the split, the seeds and the resuming.
Known: with 60 learners there are 48 to learn from, fewer than one batch (64), so every step sees all of them.

  ~/.venvs/p4/bin/python scripts/144_minitaur_power.py quick     # some minutes; a test of the script, saved apart
  ~/.venvs/p4/bin/python scripts/144_minitaur_power.py           # the full run. If it stops, run it again: finished networks are kept, those of another version of this script are not used
Writes output/minitaur/power/summary.txt (quick: output/minitaur/power_quick/). Needs scripts 80 and 102. Reads no data.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import hashlib, importlib.util, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
H = load("h8", "102_p4_h8.py"); PEOPLE, TEACHER = H.COPIES; WATCH, SELF = ("watcher", "half blind", "loud"), "itself"; TEACHERS = (*WATCH, SELF)
FULL = dict(sizes=(496, 160, 60), samples=5, prices=tuple(H.PRICES), starts=tuple(H.STARTS), steps=H.STEPS, imagined=1000, test=2000, group=104, draws=1000, out="power")
QUICK = dict(sizes=(60, 30), samples=2, prices=(3e-4, 1e-2), starts=(0, 1), steps=40, imagined=100, test=300, group=104, draws=200, out="power_quick")
C = QUICK if "quick" in sys.argv else FULL; OUT = os.path.join(ROOT, "output", "minitaur", C["out"])
def version(): return hashlib.sha256(repr(C).encode() + b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("80_p4_network.py", "102_p4_h8.py", os.path.basename(__file__)))).hexdigest()[:10]
WORK = os.path.join(OUT, f"networks_{version()}")          # another version of the scripts or the settings: another folder

# ------------------------------------------------------------------ the made-up players. The same three functions play them and imagine them
SIZE, CHANCE = np.array([250, 1250, 50, 250.]), np.array([.5, .1, .5, .1])
def persons(n, rng, blind=False):
    """The own numbers of n players. blind: players without momentum and routes."""
    u = lambda a, b: rng.uniform(a, b, n); kind = rng.integers(0, 3, n); by = lambda *v: np.choose(kind, v)
    p = dict(up=u(.1, .5), down=u(.05, .6), keep=u(.85, 1.), b=by(u(1.5, 3), u(.3, 1), u(.5, 1.5)), c=by(u(0, 1), u(.5, 1.5), u(-1, .3)), m=by(u(0, 1.5), u(2, 4), u(0, 1)), r=by(u(0, .5), u(0, .5), u(1.5, 3)), ts=u(.1, .4), tr=u(.2, .5)); return {**p, "m": 0 * p["m"], "r": 0 * p["r"]} if blind else p
def fresh(shape): return dict(Q=np.zeros((*shape, 4)), S=np.full(shape, .5), M=np.zeros((*shape, 4, 4)))
def chances(p, s, last):
    """The chances of the four decks before a choice. last: the deck chosen before (whole numbers, the shape of the players), or None on the first trial."""
    z = p["b"][..., None] * s["Q"]
    if last is not None: one = np.eye(4)[last]; z = z + (p["c"] + p["m"] * (s["S"] - .5))[..., None] * one + p["r"][..., None] * np.take_along_axis(s["M"], last[..., None, None], -2)[..., 0, :]
    q = np.exp(z - z.max(-1, keepdims=True)); return q / q.sum(-1, keepdims=True)
def learn(p, s, last, j, w, l):
    """What a choice j with a win w and a loss l leaves behind."""
    one = np.eye(4)[j]; v = np.sign(w - l) * np.abs((w - l) / 100) ** .6; e = v[..., None] - s["Q"]; Q = np.where(one > 0, s["Q"] + np.where(e > 0, p["up"][..., None], p["down"][..., None]) * e, p["keep"][..., None] * s["Q"])
    if last is None: return dict(Q=Q, S=s["S"], M=s["M"])
    stay = (j == last) * 1.; row = np.eye(4)[last][..., None] * (1 - stay)[..., None, None]; return dict(Q=Q, S=s["S"] + p["ts"] * (stay - s["S"]), M=s["M"] + row * p["tr"][..., None, None] * (one[..., None, :] - s["M"]))
def world(n, rng, T=100):
    """n players play the task. Returns choices, wins, losses and the true chances before every choice."""
    p, s, last = persons(n, rng), fresh((n,)), None; ch, W, L, P = np.zeros((n, T), int), np.zeros((n, T)), np.zeros((n, T)), np.zeros((n, T, 4))
    for t in range(T):
        q = chances(p, s, last); c = q.cumsum(1); c[:, -1] = 1.; j = (c > rng.random((n, 1))).argmax(1); w, l = np.where(j < 2, 100., 50.), SIZE[j] * (rng.random(n) < CHANCE[j]); ch[:, t], W[:, t], L[:, t], P[:, t] = j, w, l, q; s = learn(p, s, last, j, w, l); last = j
    return ch, W, L, P
def watch(ch, W, L, p, block=64):
    """The chances of a watcher who imagines the players p, for every trial, from the trials before it only."""
    out = np.zeros((*ch.shape, 4)); m = len(p["b"])
    for a in range(0, len(ch), block):
        x = slice(a, a + block); n = len(ch[x]); s, last, trust = fresh((n, m)), None, np.zeros((n, m))
        for t in range(ch.shape[1]):
            q = chances(p, s, last); g = np.exp(trust - trust.max(1, keepdims=True)); g /= g.sum(1, keepdims=True); out[x, t] = np.einsum("nm,nmk->nk", g, q); j = np.broadcast_to(ch[x, t][:, None], (n, m)); trust += np.log(np.maximum(np.take_along_axis(q, j[..., None], -1)[..., 0], 1e-300)); s = learn(p, s, last, j, W[x, t][:, None], L[x, t][:, None]); last = j
    return out
def loud(P): q = P ** 1.6; return q / q.sum(-1, keepdims=True)

# ------------------------------------------------------------------ the jobs, side by side. Everything that a job needs lies in WORK
def at(*n): return os.path.join(WORK, "_".join(str(x).replace(" ", "-") for x in n))
def save(f, x): pickle.dump(x, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
def get(f): return pickle.load(open(f, "rb"))
def people_job(s):
    """The learners of sample s with the teachers' chances, and the test players (the watchers' own score on 300 of them)."""
    f = at("sample", s) + ".pkl"
    if os.path.exists(f): return s
    n = C["sizes"][0]; rng = lambda *k: np.random.default_rng([144, s, *k]); ch, W, L, P = world(n, rng(1)); te = world(C["test"], rng(2)); i = slice(0, 300); T = {}; own = {}; lp = lambda Q: float(np.log(np.maximum(np.take_along_axis(Q, te[0][i][..., None], -1)[..., 0], 1e-300))[:, 1:].mean())
    for k, blind in (("watcher", False), ("half blind", True)): p = persons(C["imagined"], rng(3), blind); T[k] = watch(ch, W, L, p); own[k] = watch(te[0][i], te[1][i], te[2][i], p)
    T["loud"], own["loud"] = loud(T["watcher"]), loud(own["watcher"]); save(f, dict(learners=(ch, W, L), teachers=T, test=te[:3], own={**{k: lp(v) for k, v in own.items()}, "true": lp(te[3][i])})); return s
def lesson(s, n, k):
    """What one copy learns from: the players, and the target for every choice. The first n learners of sample s, split as script 102's train() does it."""
    d = get(at("sample", s) + ".pkl"); ch, W, L = (v[:n] for v in d["learners"]); t = None if k == "people" else get(at("itself", s, n) + ".pkl") if k == SELF else d["teachers"][k][:n]; o = np.random.default_rng(102).permutation(n); a, b = np.sort(o[:round(.8 * n)]), np.sort(o[round(.8 * n):]); scale = float(np.sqrt((W[a] ** 2 + L[a] ** 2).mean()))
    return [H.pack(ch[i], W[i], L[i], scale, None if t is None else t[i]) for i in (a, b)], H.pack(ch, W, L, scale), scale
def name(k): return PEOPLE if k == "people" else TEACHER
def net_job(a):
    s, n, k, price, start = a; out = at("nets", s, n, k); os.makedirs(out, exist_ok=True); H.D.clear(); H.D[name(k)] = lesson(s, n, k)[0]; return a, H.job((name(k), price, start, C["steps"], out))[1]
def chosen(s, n, k):
    """The networks of one copy at the price that script 102's rule picks: the largest that keeps 98% of the best."""
    R = {p: [get(os.path.join(at("nets", s, n, k), f"{name(k).replace(' ', '_')}_{p}_{x}.pkl")) for x in C["starts"]] for p in C["prices"]}; g = {p: np.log(4) - np.mean([r["loss"] for r in R[p]]) for p in R}; top = max(g.values()); price = max([p for p in g if g[p] >= H.KEEP * top] or [max(g, key=g.get)]); return R[price], price
def self_job(a):
    """The chances of the copy that learned from people, for its own learners: the lesson of the copy "itself"."""
    s, n = a; f = at("itself", s, n) + ".pkl"
    if not os.path.exists(f): nets, _ = chosen(s, n, "people"); d = lesson(s, n, "people")[1]; q = np.exp(np.mean([H.lps(r["p"], d) for r in nets], 0)); save(f, q / q.sum(-1, keepdims=True))
    return a
def judge_job(a):
    """Log chance of the test players' choices 2 to 100, as script 102 counts it."""
    s, n, k = a; f = at("judged", s, n, k) + ".pkl"
    if not os.path.exists(f): nets, price = chosen(s, n, k); d = H.pack(*get(at("sample", s) + ".pkl")["test"], lesson(s, n, "people")[2]); save(f, (np.mean([(d["target"] * H.lps(r["p"], d)).sum(-1) for r in nets], 0)[:, 1:], price))
    return a

# ------------------------------------------------------------------ the run
def checks(say):
    rng = np.random.default_rng(1); r = np.random.default_rng(5); ch, W, L, P = world(40, r); r = np.random.default_rng(5); q = persons(40, r); one = np.stack([watch(ch[[i]], W[[i]], L[[i]], {k: v[[i]] for k, v in q.items()})[0] for i in range(40)]); d1 = np.abs(one - P).max(); some = persons(50, rng); a = watch(ch, W, L, some); c2, W2 = ch.copy(), W.copy(); c2[:, 60:] = 0; W2[:, 60:] = 9; d2 = np.abs(watch(c2, W2, L, some)[:, :61] - a[:, :61]).max(); ok = d1 < 1e-9 and d2 == 0 and np.abs(a.sum(-1) - 1).max() < 1e-9 and np.abs(loud(a).sum(-1) - 1).max() < 1e-9
    say(f"{'PASS' if ok else 'FAIL'}  a watcher who imagines only this very player gives the true chances ({d1:.0e}); a watcher does not see the future ({d2:.0e})"); return ok
def strength(x, rng): z = np.array([H.z_of(x[rng.choice(len(x), C["group"], replace=False)]) for _ in range(C["draws"])]); return float((z > H.Z95).mean()), float(np.median(z))
def main():
    f = os.path.join(OUT, "summary.txt")
    if os.path.exists(f): sys.exit(f"{os.path.relpath(f, ROOT)} exists.")
    os.makedirs(WORK, exist_ok=True); S = []; say = lambda x="": (S.append(x), print(x, flush=True)); t0 = time.time(); say(f"Minitaur paper: how strong is the planned test? {time.strftime('%Y-%m-%d %H:%M')}. Made-up players only" + (". QUICK: a test of the script, not a result" if C is QUICK else ""))
    if not checks(say): sys.exit("A check failed. Nothing was trained.")
    every = [(s, n) for s in range(C["samples"]) for n in C["sizes"]]; nets = lambda ks: [(s, n, k, p, x) for s, n in every for x in C["starts"] for p in C["prices"] for k in ks]; first, second = nets(("people", *WATCH)), nets((SELF,)); cores = max(2, (os.cpu_count() or 2) - 2); total = len(first) + len(second); say(f"{total} networks on {cores} cores"); i = 0
    with mp.get_context("spawn").Pool(cores) as pool:
        for s in pool.imap_unordered(people_job, range(C["samples"]), 1): print(f"  sample {s}: players and teachers are ready, {(time.time() - t0) / 60:.0f} minutes", flush=True)
        for part in (first, second):
            for a, m in pool.imap_unordered(net_job, part, 1): i += 1; print(f"  {i}/{total} sample {a[0]}, {a[1]} learners, {a[2]}, price {a[3]:g}, start {a[4]}: {m:.1f} minutes", flush=True)
            if part is first: list(pool.imap_unordered(self_job, every, 1))
        list(pool.imap_unordered(judge_job, [(s, n, k) for s, n in every for k in ("people", *TEACHERS)], 1))
    J = {(s, n, k): get(at("judged", s, n, k) + ".pkl") for s, n in every for k in ("people", *TEACHERS)}; own = [get(at("sample", s) + ".pkl")["own"] for s in range(C["samples"])]; mean = lambda k: np.mean([o[k] for o in own]); base = lambda n: np.mean([J[s, n, "people"][0].mean() for s in range(C["samples"])])
    say(f"\nLog chance per choice of new made-up players. Guessing {-np.log(4):.4f}; their true chances {mean('true'):.4f}; the teachers themselves: " + ", ".join(f"{k} {mean(k):.4f}" for k in WATCH))
    say("For comparison, the real task (output/centaur/minitaur_memory.txt, 64 people): Minitaur -0.9030, NOVA + habit -1.0107")
    def table(title, against):
        say(f"\n{title}\n  {'learners':>8s}  {'copy taught by':16s}{'gain per choice':>16s}{'middle z':>10s}{'strength':>10s}   strength in each sample")
        for n in C["sizes"]:
            for k in TEACHERS:
                if k == against: continue
                R = []
                for s in range(C["samples"]): x = (J[s, n, k][0] - J[s, n, against][0]).sum(1); R.append((x.mean() / 99, *strength(x, np.random.default_rng([146, s, n]))))
                r = np.array(R); say(f"  {n:>8d}  {k:16s}{r[:, 0].mean():>+16.4f}{r[:, 2].mean():>10.2f}{r[:, 1].mean():>10.0%}   " + ", ".join(f"{v:.0%}" for v in r[:, 1]))
    table("1  THE PLANNED TEST: against the copy that learned from people's choices", "people"); table("2  A HARDER TEST: against the copy that was taught by the first copy itself (soft lessons, no new knowledge)", SELF)
    say("\nHow good the copies are: log chance per choice, mean of the samples\n  learners  " + "".join(f"{k:>12s}" for k in ("people", *TEACHERS))); [say(f"  {n:>8d}  " + "".join(f"{np.mean([J[s, n, k][0].mean() for s in range(C['samples'])]):>12.4f}" for k in ("people", *TEACHERS))) for n in C["sizes"]]
    say("\nPrices that script 102's rule picked, in each sample"); [say(f"  {n:>8d}  " + "; ".join(f"{k} " + ", ".join(f"{J[s, n, k][1]:g}" for s in range(C["samples"])) for k in ("people", *TEACHERS))) for n in C["sizes"]]
    say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(f, "w").write("\n".join(S) + "\n"); print("->", os.path.relpath(f, ROOT))
if __name__ == "__main__": main()
