#!/usr/bin/env python3
"""The match on new people: does Supernova predict 59 people better than NOVA, whom nobody here has seen, and does a small network add to it? Written January 1, 2027, before the registration and before the blind data were downloaded

WHY. Supernova was built on 400 people of the Iowa Gambling Task and tested once on 200 others. But momentum and the routes had been found in all 600. So these 200 were not new people. The 59 people of Chavez-Sanchez et al. (2026; 200 choices each) are: their choices are downloaded only after the registration of
this match, and after every other test of paper 4. Test 5 of paper 4 (script 103) is scored first, on the same people.
WHO PLAYS. All of them are frozen. Nothing is learned from the 59 people but what each person's earlier choices say about this person, one choice after the other
  Supernova          script 155's form: 17 personal numbers, three speeds that are the same for everybody, all seven memories with one line. Its group of people was learned from the 400 (supernova_small.pkl)
  NOVA               with momentum, route, two-step route and habit: 14 personal numbers, the same way to read a person (the DRIFT reader of script 151), its group from the same 400 (supernova_final.pkl)
  the six games      paper 4's network, trained on six other games, never on this one. No personal numbers
  the same game      the small network that learned from the choices of 397 other people of this game (script 102, the first copy). No personal numbers
  the even mix       half Supernova's chance and half the chance of "the same game", for every choice
  Supernova, 18      described: the form that was tested on the 200 (supernova_final.pkl)
SCORE. The log of the chance that a model gave to the deck that was chosen, the mean over a person's choices 2 to 100: the first of the two blocks, because Supernova, NOVA and the network of this game learned from games of 100 choices. Supernova and NOVA are read three times with other random numbers, a network has three starts: the mean of the three logs counts. The
mix is made first, of run 1 with start 1, 2 with 2, 3 with 3, and then the mean of its three logs is taken, as for the others.
z = the mean of the 59 differences divided by its standard error
TESTS, one-sided at the .05 level (z above the .95 point of the t distribution, 1.67 for 59 people), in this order; each one counts only if those before it hold
  1  Supernova predicts better than NOVA
  2  Supernova predicts better than the network of the six games
  3  The even mix predicts better than Supernova alone. If this holds, Supernova's predictions can still be made better by a small network that saw nothing but people's choices of this game. A mix can also win for a dull reason: two guesses are often better than one. So these are described
     beside it: the mix against the network of this game alone, the same mix with NOVA and with the network of six games, and (in strength) the mix for people who were made by Supernova. They check what mixing with a weaker model does. They do not rule out that two equally good models only even out each other's errors
Described, with 95% intervals (10,000 draws of the people) and no verdict: every model against Supernova; the same in the second block (choices 101 to 200; memories and the belief about the person go on); where the mix gains (leaving and staying, after a net loss or not, first visits)
THE PEOPLE AND THEIR CHOICES are read by script 103's own reader, so they are those of Test 5: people with fewer than 80% valid choices are left out, and the amounts are brought to the size of the original game if they differ from it. A choice that was not made is not scored, nothing is learned from it, and the
next choice has no last deck: no stay, no move and no route goes across a gap. For the networks it is a trial on which nothing was seen. Each network gets wins and losses divided by the number with which it was scored before (277.0 in script 102; 274.24, from the 600 known people, for the six games), not by a number from the new people

  ~/.venvs/p4/bin/python scripts/157_new_people.py check         # some minutes: the parts by hand, and do the known results come back?
  ~/.venvs/p4/bin/python scripts/157_new_people.py strength      # how strong are the three tests? From people who were scored before, and the control with made-up people. Writes output/new_people/strength.txt
  ~/.venvs/p4/bin/python scripts/157_new_people.py score         # once, after the registration and after Test 5. Writes output/new_people/match.txt
Needs scripts 80, 102, 103 and 149 to 155, the frozen files named below, and for the score data-raw/p4_blind.csv, so Alejandro runs it. P4_CORES sets the cores; NEW_TEST=folder: a small test, reads p4_blind.csv from this folder and writes into it.
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NPROC"): os.environ.setdefault(v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import csv, functools, hashlib, importlib.util, multiprocessing as mp, pickle, re, subprocess, time
import numpy as np
from scipy.stats import t as student
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); TEST = os.environ.get("NEW_TEST"); OUT = TEST or os.path.join(ROOT, "output", "new_people"); CORES = max(1, min(int(os.environ.get("P4_CORES", (os.cpu_count() or 2) - 2)), 16))
SUPER, NOVA, SIX, SAME, MIX, OLD = "Supernova", "NOVA", "the network of six games", "the network of this game", "the even mix", "Supernova, 18 numbers"; READ = (SUPER, NOVA, OLD); RUNS, BOOT = 3, 10000; SCALE = {SAME: 277.0, SIX: 274.2443230953013}; MIXES = {MIX: SAME, "control: mix with NOVA": NOVA, "control: mix with six games": SIX}
FILES = {"output/supernova/supernova_small.pkl": "2f610262ffc38b7bdba2af5d8235f4357b00aa1ba7ec1a0817737bd08a4e060f", "output/supernova/supernova_final.pkl": "9117125d4497f8e3977108c5a5c9fb022d86562ea3101e0bff35bfc921dde20f",
         "output/p4/score/h8/from_people_0.0003_0.pkl": "2563c2e4752e4ebc8f7fa95bbc73b5f8094469980131afd1631e5618a59d2e1a", "output/p4/score/h8/from_people_0.0003_1.pkl": "8d557ef20078f91b46bbe62e056effde102b0759bd5be66dfc40ad06e8b0faaa", "output/p4/score/h8/from_people_0.0003_2.pkl": "0e7741b23fd93b544c62746e493f6cd8a6cfc5b8de6f3df72c5eba5476bb636c",
         "output/p4/frozen/weights/together_network_0.0003_0.pkl": "eff61b328608a01d3994fbdec793d9a2013ffba167c56f37de5067b804ba24a7", "output/p4/frozen/weights/together_network_0.0003_1.pkl": "399b7bd18a0b86820e5d67eba97bc9322d8f43641a6f7bdafdf3ffeab8ceb8ae", "output/p4/frozen/weights/together_network_0.0003_2.pkl": "32e606c6d6acd4b707b02cac5ae5699bd34f6c53f061c4f94de4612a80deed24"}
WEIGHTS = {SAME: [f for f in FILES if "from_people" in f], SIX: [f for f in FILES if "together" in f]}
def load(name, file):
    if name in sys.modules: return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
def get(f):
    with open(os.path.join(ROOT, f), "rb") as h: return pickle.load(h)
def frozen():
    for f, want in FILES.items():
        p = os.path.join(ROOT, f)
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != want: sys.exit(f"{f} is missing or not the frozen one. Nothing is scored.")

# ------------------------------------------------------------------ Supernova and NOVA (64-bit numbers are on in these scripts; the networks get a process of their own)
def facts(m, ch, net, habit):
    """What the made choices of one person depend on, as scripts 151 and 155 count it, but nothing goes across a choice that was not made (ch < 0). Returns the facts of the made choices and their places."""
    at = np.flatnonzero(ch >= 0); c, y = ch[at], net[at]; f = {k: np.array(v) for k, v in m.plain(c, y).items()}; C = load("constants155", "155_constants.py")
    if habit: f["H"] = C.slow(c, habit)
    near = np.r_[False, np.diff(at) == 1]; f["last"][~near] = 0; f["has"][~near] = 0; M2, two = np.zeros((4, 4, 4)), np.zeros((len(c), 4))
    for i in range(2, len(c)):
        if near[i] and near[i - 1]: a, b = c[i - 2], c[i - 1]; two[i] = M2[a, b]; M2[a, b] += .3 * (np.eye(4)[c[i]] - M2[a, b])
    f["two"] = two.astype(np.float32); return f, at
@functools.lru_cache(1)
def model(name):
    """The equations of this model, its frozen group, and the speed of habit (0: a count)."""
    C = load("constants155", "155_constants.py"); P = C.P; z = get("output/supernova/supernova_small.pkl" if name == SUPER else "output/supernova/supernova_final.pkl"); what = z["base"] if name == NOVA else z["model"]; m = P.reader(what); m.plain = getattr(m, "plain", m.facts); group = z["group"] if name == SUPER else z["groups"][what]; names, mu, S = group
    assert "late" not in str(what) and list(names) == list(m.free) and tuple(z["way"]) == tuple(P.WAY) and (name != SUPER or (z["habit"], z["speed"]) == (.05, .3)), f"{name}: the frozen file does not fit the script"; return m, m.pack(np.zeros(1), np.asarray(mu)[None], np.asarray(S)[None]), z["habit"] if name == SUPER else 0., P
def read_job(a):
    """The log chances of one person's choices, each from the choices before it. a: model, run, number of the person, choices, net outcomes. 0 where no choice was made."""
    name, run, i, ch, net = a; m, g, habit, P = model(name); f, at = facts(m, ch, net, habit); out = np.zeros(len(ch)); out[at] = np.asarray(m.drift(f, g, P.WAY, m.moves("all"), m.key_("new people", run, int(i)), 1500 if TEST else P.WANDER)); assert np.isfinite(out).all(), f"{name}: a chance is not a number"; return (name, run, i), out
def read(pool, ch, net, names=READ):
    """{model: runs x people x choices}."""
    n = len(ch); got = {}; jobs = [(k, r, i, ch[i], net[i]) for k in names for r in range(RUNS) for i in range(n)]
    for a, l in pool.imap(read_job, jobs, 8): got[a] = l          # in this order, so that a process rarely changes its model
    return {k: np.array([[got[k, r, i] for i in range(n)] for r in range(RUNS)]) for k in names}

# ------------------------------------------------------------------ the two networks, in a process that never loads script 149
def networks(path):
    """Called as a process of its own: reads the people from the file, adds the log chances of both networks. 32-bit numbers, as they were trained."""
    N = load("net80", "80_p4_network.py"); jax = N.jax; assert not jax.config.jax_enable_x64; d = pickle.load(open(path, "rb")); ch, win, loss = d["ch"], d["win"], d["loss"]; n, T = ch.shape; on = (ch >= 0) * 1.; f = lambda v: np.asarray(v, np.float32); reset = np.zeros((n, T)); reset[:, 0] = 1
    out = {}
    for k, files in WEIGHTS.items():
        L = []; q = dict(choice=np.where(ch < 0, d['fill'], ch).astype(np.int32), gain=f(win * on / SCALE[k]), loss=f(loss * on / SCALE[k]), left=f(0 * on), reset=f(reset), seen=f(on), score=f(on))
        for w in files: z = get(w)["p"]; lp = np.concatenate([np.asarray(N.run(z, N.take(q, slice(a, a + 128)), 4, jax.random.PRNGKey(0), False)[0]) for a in range(0, n, 128)]).astype(float); L.append(np.take_along_axis(lp, q["choice"][..., None], -1)[..., 0] * on)
        out[k] = np.array(L); assert np.isfinite(out[k]).all(), f"{k}: a chance is not a number"
    pickle.dump(out, open(path + ".out", "wb"))
def ask_networks(ch, win, loss, fill=0):
    f = os.path.join(OUT, f"networks_{os.getpid()}.pkl"); pickle.dump(dict(ch=ch, win=win, loss=loss, fill=fill), open(f, "wb"))
    if subprocess.run([sys.executable, os.path.abspath(__file__), "networks", f]).returncode: sys.exit("The networks' own process stopped. Nothing is scored.")
    out = pickle.load(open(f + ".out", "rb")); [os.remove(x) for x in (f, f + ".out")]; return out
def mixed(a, b, ch): return np.where(ch >= 0, np.logaddexp(a, b) - np.log(2), 0.).mean(0)          # a, b: runs x people x choices. The chances are mixed in every run, then the logs are averaged
def everybody(pool, ch, win, loss, names=READ):
    """{model: people x choices}, the mean of the three runs or starts, and the mixes of those that are there."""
    X = read(pool, ch, win - loss, names); X.update(ask_networks(ch, win, loss)); return {**{k: x.mean(0) for k, x in X.items()}, **{k: mixed(X[SUPER], X[b], ch) for k, b in MIXES.items() if b in X}}

# ------------------------------------------------------------------ scores and tests
def score(l, on, a=1, b=100): w = on[:, a:b]; return (l[:, a:b] * w).sum(1) / w.sum(1)          # the mean of a person's choices a + 1 to b
def z_of(x): return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))
def limit(n): return float(student.ppf(.95, n - 1))
TESTS = [("Supernova predicts better than NOVA", SUPER, NOVA), ("Supernova predicts better than the network of six games", SUPER, SIX), ("the even mix predicts better than Supernova alone", MIX, SUPER)]
def tests(L, on):
    """[(name, gain of every person, z, does it count and hold)], in the fixed order."""
    out, go = [], True
    for n, a, b in TESTS: x = score(L[a], on) - score(L[b], on); z = z_of(x); out.append((n, x, z, go and z > limit(len(x)), go)); go = go and z > limit(len(x))
    return out
def interval(x, seed=157): i = np.random.default_rng(seed).integers(0, len(x), (BOOT, len(x))); return np.quantile(x[i].mean(1), [.025, .975])
def report(L, on, ch, net, say):
    line = lambda x: "{:+.4f} ({:+.4f} to {:+.4f}) per choice, better for {:.0%}, z = {:.2f}".format(x.mean(), *interval(x), (x > 0).mean(), z_of(x)); order = [SUPER, NOVA, SIX, MIX, SAME, OLD, *list(MIXES)[1:]]; order = [k for k in order if k in L]
    say(f"Log chance per choice, choices 2 to 100 (guessing {-np.log(4):.4f})"); [say(f"  {k:28s}{score(L[k], on).mean():9.4f}   {np.exp(score(L[k], on).mean()):.1%}") for k in order]; say(f"\nTHE TESTS, in this order; the limit is z > {limit(len(ch)):.3f}")
    for i, (n, x, z, holds, counts) in enumerate(tests(L, on), 1): say(f"  {i} {n}: {line(x)}\n    " + (f"TEST {i} HOLDS" if holds else f"Test {i} DOES NOT HOLD" + (": the difference goes the other way" if z < 0 else "") if counts else f"TEST {i} DOES NOT COUNT, because a test before it does not hold (alone: z is {'above' if z > limit(len(x)) else 'not above'} the limit)"))
    say("\nDESCRIBED (95% intervals over the people)\n  Against Supernova, choices 2 to 100"); [say(f"    {k:28s}{line(score(L[k], on) - score(L[SUPER], on))}") for k in order if k != SUPER]; say(f"  The even mix against the network of this game alone: {line(score(L[MIX], on) - score(L[SAME], on))}")
    if ch.shape[1] > 100 and (on[:, 100:].sum(1) > 0).all(): say(f"  The second block, choices 101 to {ch.shape[1]}: log chance per choice, and against Supernova"); s = lambda k: score(L[k], on, 100, ch.shape[1]); [say(f"    {k:28s}{s(k).mean():9.4f}" + ("" if k == SUPER else f"   {line(s(k) - s(SUPER))}")) for k in order]
    w = np.zeros(ch.shape, bool); w[:, 1:100] = (on[:, 1:100] * on[:, :99]) > 0; stay, lost = np.zeros(ch.shape, bool), np.zeros(ch.shape, bool); stay[:, 1:] = ch[:, 1:] == ch[:, :-1]; lost[:, 1:] = net[:, :-1] < 0; first = np.zeros(ch.shape, bool); first[:, 1:] = [[c[t] not in c[:t] for t in range(1, len(c))] for c in ch]
    say("  Where the mix gains over Supernova, choices 2 to 100 that follow a choice"); g = L[MIX] - L[SUPER]
    for k, q in (("leaves, the last card was no net loss", ~stay & ~lost), ("leaves after a net loss", ~stay & lost), ("stays, the last card was no net loss", stay & ~lost), ("stays after a net loss", stay & lost), ("first visit to a deck", first)):
        q = q & w; say(f"    {k:40s}{q.sum() / w.sum():4.0%} of them; " + (f"{g[q].mean():+.4f} for one of them; {g[q].sum() / w.sum():+.4f} per choice of all" if q.any() else "none"))

# ------------------------------------------------------------------ people who were scored before: do the known results come back, and how strong are the tests?
def known():
    """The 600 known people; the 200 who were opened on January 1, 2027; the 104 of script 102's test (32 of them belong to the 200, the other 72 to the 400 from whom Supernova's group was learned); the 400."""
    S = load("constants155", "155_constants.py").S; d, _ = S.everybody(); H = load("h8", "102_p4_h8.py"); two = set(H.teach_and_test()[1]); i200 = np.asarray(S.people()["shut"]); i400 = np.asarray(S.people()["index"]); i104 = np.array([i for i, k in enumerate(d["ids"]) if tuple(k) in two])
    assert len(i104) == 104 and len(i200) == 200 and np.array_equal(np.union1d(i200, i400), np.arange(600)), "the known people are not as they were"; return d, i200[:24] if TEST else i200, i104, i400
def old_results(pool, say):
    """All models on the 200 people, the networks on all 600. Four numbers were published in our own results: scripts 154, 102 and 97."""
    d, i200, i104, i400 = known(); ok = True; X = read(pool, d["ch"][i200], (d["win"] - d["loss"])[i200]); net = ask_networks(d["ch"], d["win"], d["loss"]); s_ = lambda l: float(l.mean(0)[:, 1:].mean())
    def tell(good, text): nonlocal ok; ok &= bool(good); say(f"  {'PASS' if good else 'FAIL'}  {text}")
    for k, want in ((OLD, -.9465), (NOVA, -.9562)): v = s_(X[k]); say(f"  not compared, a test with 24 people: {k} {v:.4f}") if TEST else tell(abs(v - want) < .0006, f"{k} on the 200 people: {v:.4f}; script 154 had {want:.4f}")
    for k, who, want, text in ((SAME, i104, -.9243, "the 104 people of script 102"), (SIX, np.arange(600), -1.0091, "all 600 people")): v = s_(net[k][:, who]); tell(abs(v - want) < 1e-4, f"{k} on {text}: {v:.4f}; the registered result is {want:.4f}")
    return ok, d, X, net, i200, i104, i400
def made_up(n):
    """People made by Supernova with 17 numbers, which stay the same for 100 choices. Cards: what the 400 people saw on each deck; a card's win and loss are found again from its deck and its net outcome."""
    C = load("constants155", "155_constants.py"); assert C.M.P is C.P and C.MODEL == get("output/supernova/supernova_small.pkl")["model"]; C.reader(.05); ch, net = C.M.make_people(C.MODEL, get("output/supernova/supernova_small.pkl")["group"], n)[:2]; d, _ = C.S.everybody(); i = C.S.people()["index"]; c, w, l = (d[k][i].ravel() for k in ("ch", "win", "loss")); rng = np.random.default_rng(157); win, loss = np.zeros(ch.shape), np.zeros(ch.shape)
    for a, b in np.ndindex(ch.shape): k = rng.choice(np.flatnonzero((c == ch[a, b]) & (w - l == net[a, b]))); win[a, b], loss[a, b] = w[k], l[k]
    return ch, win, loss
def strength(pool, say):
    ok, d, X, net, i200, i104, i400 = old_results(pool, say)
    if not ok: sys.exit("A known result did not come back. Tell Claude.")
    say("\nHOW STRONG ARE THE TESTS? Groups of 59 people are drawn 10,000 times from people who were scored before. These people are not new: momentum and the routes were found with all 600, and the gain of the mix was first seen in the 104 people of test 3. So the truth for new people may be smaller")
    first = lambda l: l[:, 1:].mean(1)
    def draw(x, title): i = np.random.default_rng(1).integers(0, len(x), (BOOT, 59)); y = x[i]; z = y.mean(1) / (y.std(1, ddof=1) / np.sqrt(59)); say(f"  {title}: gain {x.mean():+.4f} per choice (z {z_of(x):.2f} with {len(x)} people); with 59 people z is {np.median(z):.1f} in the middle, and above the limit in {np.mean(z > limit(59)):.0%} of the draws" + "".join(f"; if the truth were {q:.0%} of it, in {np.mean((y.mean(1) - (1 - q) * x.mean()) / (y.std(1, ddof=1) / np.sqrt(59)) > limit(59)):.0%}" for q in (.75, .5)))
    s = {k: first(x.mean(0)) for k, x in X.items()}; six = first(net[SIX].mean(0)); draw(s[SUPER] - s[NOVA], "Test 1, from the 200 people"); draw(s[SUPER] - six[i200], "Test 2, from the 200 people")
    L = get("output/supernova/supernova_small.pkl")["L"]; at4, at2 = {int(k): j for j, k in enumerate(i400)}, {int(k): j for j, k in enumerate(i200)}; who = [int(i) for i in i104 if int(i) in at4 or int(i) in at2]; sup = np.stack([np.tile(np.asarray(L[at4[i]], float), (RUNS, 1)) if i in at4 else X[SUPER][:, at2[i]] for i in who], 1); gain = lambda k: first(mixed(sup, net[k][:, who], d["ch"][who])) - first(sup.mean(0))
    draw(gain(SAME), f"Test 3, from the {len(who)} people of script 102's test, whom the network of this game never saw. Supernova's group was learned without each person's fifth of the 400, or from the 400 for the others"); cell = lambda x: "{:+.4f} ({:+.4f} to {:+.4f}), z = {:.2f}".format(x.mean(), *interval(x), z_of(x))
    say(f"\nIS IT ONLY THE MIXING? Gain over Supernova alone\n  the same {len(who)} people, mix with the network of six games: {cell(gain(SIX))}\n  the {len(i200)} people, mix with NOVA: {cell(first(mixed(X[SUPER], X[NOVA], d['ch'][i200])) - s[SUPER])}"); n = 24 if TEST else 200; ch, win, loss = pool.apply(made_up, (n,)); F = everybody(pool, ch, win, loss, (SUPER,)); f = {k: first(l) for k, l in F.items()}
    say(f"  {n} people made by Supernova, with cards drawn at random from each deck: the even mix {cell(f[MIX] - f[SUPER])}; mix with the network of six games {cell(f['control: mix with six games'] - f[SUPER])}; the network of this game alone {cell(f[SAME] - f[SUPER])}")
    say(f"\nThe {len(i200)} people. They were opened for Supernova with 18 numbers and for NOVA; Supernova with 17 numbers is scored on them here for the first time, described only"); [say(f"  {k:28s}{v.mean():9.4f}") for k, v in {**s, SIX: six[i200]}.items()]; say(f"  17 against 18 numbers: {cell(s[SUPER] - s[OLD])}")

# ------------------------------------------------------------------ the new people
def new_people(path):
    """Script 103's reader, and wins and losses apart for the networks."""
    H = load("h7", "103_p4_h7.py"); ch, net, on, text = H.blind(path); rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f): rows.setdefault(r["subj"], {})[int(float(r["trial"]))] = r
    good = lambda r: all(r[k] not in ("", "NA", "NaN") and np.isfinite(float(r[k])) for k in ("choice", "win", "loss")); keep = [k for k in sorted(rows) if np.mean([good(r) for r in rows[k].values()]) >= .8]; assert len(keep) == len(ch); win, loss = np.zeros(ch.shape), np.zeros(ch.shape)
    for i, k in enumerate(keep):
        for t, j in enumerate(sorted(rows[k])):
            r = rows[k][j]; assert good(r) == (ch[i, t] >= 0) == (on[i, t] > 0)
            if good(r): assert ch[i, t] == int(float(r["choice"])) - 1; win[i, t], loss[i, t] = abs(float(r["win"])), abs(float(r["loss"]))
    raw = (win - loss)[on > 0]; q = np.abs(raw) > 0; k = float(np.median(net[on > 0][q] / raw[q])); assert np.allclose(raw * k, net[on > 0]); return ch, win * k, loss * k, on, text
def committed(f): return subprocess.run(["git", "-C", ROOT, "ls-files", "--error-unmatch", f], capture_output=True).returncode == 0 and subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "HEAD", "--", f]).returncode == 0
def may_score():
    r = os.path.join(ROOT, "output", "nova_rematch", "registration.txt"); url = open(r).read().strip() if os.path.exists(r) else ""
    if not re.fullmatch(r"https://osf\.io/[a-z0-9]{5}", url) or not committed(r): sys.exit("The match is registered first: its address belongs into output/nova_rematch/registration.txt, committed.")
    if not committed(os.path.abspath(__file__)) or subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "HEAD", "--", "scripts"]).returncode: sys.exit("This script is not committed, or a script was changed after the last commit. Nothing is scored.")
    if not os.path.exists(os.path.join(ROOT, "output", "p4", "score", "4_h7.txt")): sys.exit("Test 5 of paper 4 (script 103) is scored first.")
    return url
def check(pool):
    """The parts by hand, and the known results."""
    ok = True; rng = np.random.default_rng(9)
    def tell(good, text): nonlocal ok; ok &= bool(good); print(f"  {'PASS' if good else 'FAIL'}  {text}")
    ch = rng.integers(0, 4, 120); ch[1:] = np.where(rng.random(119) < .6, ch[:-1], ch[1:]); net = rng.choice([100., 50, -200, 0, 25], 120); C = load("constants155", "155_constants.py")
    for name in READ:
        m, g, habit, P = model(name); f, at = facts(m, ch, net, habit); assert set(f) <= {"me", "last", "has", "H", "two", "sg", "size", "clock"}, "a fact that facts() does not know"; want = {**m.plain(ch, net), **(dict(H=C.slow(ch, habit)) if habit else {})}; tell(set(f) == set(want) and all(np.allclose(f[k], want[k], atol=1e-6) for k in want), f"{name}: without a gap the facts are those of scripts 151 and 155")
        c2 = ch.copy(); c2[[40, 41, 70]] = -1; f, at = facts(m, c2, net, habit); last, two, M2 = np.zeros((117, 4)), np.zeros((117, 4)), {}
        for i, t in enumerate(at):
            if t and c2[t - 1] >= 0: last[i, c2[t - 1]] = 1
            if t > 1 and min(c2[t - 1], c2[t - 2]) >= 0: q = M2.setdefault((c2[t - 2], c2[t - 1]), np.zeros(4)); two[i] = q; q += .3 * (np.eye(4)[c2[t]] - q)
        tell(len(at) == 117 and np.allclose(f["last"], last) and np.allclose(f["has"], last.sum(1)) and np.allclose(f["two"], two, atol=1e-6), f"{name}: nothing goes across a choice that was not made, by hand")
        a = read_job((name, 0, 3, c2, net))[1]; c3, n3 = c2.copy(), net.copy(); c3[80:] = 0; n3[79:] = -900; n3[[40, 41, 70]] = 5; b = read_job((name, 0, 3, c3, n3))[1]; tell(np.array_equal(a[:80], b[:80]) and not np.allclose(a[80:], b[80:]) and (a[[40, 41, 70]] == 0).all() and (a[at] < 0).all(), f"{name}: later choices and outcomes change nothing, and neither does an outcome without a choice")
    c2 = np.stack([ch, np.roll(ch, 7)]); c2[:, [40, 41, 70]] = -1; w2, l2 = np.maximum(np.stack([net, net]), 0), np.maximum(-np.stack([net, net]), 0); a = ask_networks(c2, w2, l2); c3, w3, l3 = c2.copy(), w2.copy(), l2.copy(); c3[:, 80:] = 0; w3[:, 79:] = 7; l3[:, 79:] = 900; w3[:, [40, 41, 70]] = 5; b = ask_networks(c3, w3, l3); c4 = c2.copy(); c4[:, 30] = (c4[:, 30] + 1) % 4; e = ask_networks(c4, w2, l2)
    for k in WEIGHTS: tell(np.array_equal(a[k][:, :, :80], b[k][:, :, :80]) and not np.allclose(a[k][:, :, 80:], b[k][:, :, 80:]) and (a[k][:, c2 < 0] == 0).all() and (a[k][:, c2 >= 0] < 0).all() and not np.allclose(a[k][:, :, 31:40], e[k][:, :, 31:40]), f"{k}: later choices and outcomes change nothing, neither does an outcome without a choice, and an earlier choice does")
    b = ask_networks(c2, w2, l2, 2); tell(all(np.array_equal(a[k], b[k]) for k in WEIGHTS), "the networks do not see which number stands in the place of a choice that was not made")
    p, q = np.array([[[.2, .5]], [[.4, .1]]]), np.array([[[.4, .1]], [[.2, .3]]]); tell(np.allclose(mixed(np.log(p), np.log(q), np.array([[1, 1]])), np.log([[.3, np.sqrt(.3 * .2)]])) and (mixed(np.log(p), np.log(q), np.array([[1, -1]]))[:, 1] == 0).all(), "the even mix: the chances are mixed in every run, then the logs are averaged, by hand"); tell(abs(limit(59) - 1.6716) < 1e-3, "the limit of z for 59 people is 1.672")
    on = np.ones((59, 200)); base = rng.normal(-1, .1, (59, 1)) * on; W = lambda a, b, c: {SUPER: base, NOVA: base - a - rng.normal(0, .01, (59, 1)), SIX: base - b - rng.normal(0, .01, (59, 1)), MIX: base + c + rng.normal(0, .01, (59, 1))}; t = lambda *a: [(h, c) for _, _, _, h, c in tests(W(*a), on)]; tell(t(.02, .02, .02) == [(True, True)] * 3 and t(-.02, .02, .02) == [(False, True), (False, False), (False, False)] and t(.02, -.02, .02) == [(True, True), (False, True), (False, False)], "a test counts only if those before it hold")
    hole = on.copy(); hole[:, 10:20] = 0; l = np.where(hole > 0, -1., 0.); l[:, 100:] = -9; tell(np.allclose(score(l, hole), -1) and np.allclose(score(l, hole, 100, 200), -9), "the score is the mean of the made choices of one block"); ok &= old_results(pool, print)[0]; print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "networks": networks(sys.argv[2]); return
    if what not in ("check", "strength", "score"): sys.exit("Say check, strength or score.")
    frozen(); os.makedirs(OUT, exist_ok=True); o = os.path.join(OUT, {"strength": "strength.txt", "score": "match.txt"}.get(what, "none"))
    if os.path.exists(o): sys.exit(f"{o} exists. Every step is run once.")
    url = may_score() if what == "score" and not TEST else "none, a test"; text = []; say = lambda x="": (text.append(x), print(x, flush=True))
    with mp.get_context("spawn").Pool(CORES) as pool:
        if what == "check": sys.exit(0 if check(pool) else 1)
        say(f"The match on new people, {what}. {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/157_new_people.py" + (". A TEST" if TEST else ""))
        if what == "strength": strength(pool, say)
        else: ch, win, loss, on, how = new_people(os.path.join(TEST or os.path.join(ROOT, "data-raw"), "p4_blind.csv")); say(f"Registered: {url}\n{how}\n"); L = everybody(pool, ch, win, loss); report(L, on, ch, win - loss, say)
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
