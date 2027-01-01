#!/usr/bin/env python3
"""Supernova, step 4: does the winner hold, can it be simpler, and can its numbers be read? Written December 31, 2026, while script 152 was running (its way up was seen: the gears join, then the weight on expected value, then nothing more) and before script 153 had started

WHY. The models with gears are hard to learn: a person's numbers are guessed from 3,000 draws, and only about 20 of them still counted behind the learned group (about 500 before the gears). So the group is noisy, and small differences between models are noisy too. Nobody was predicted from a
group that was learned from him, but the place where the draws came from was learned from everybody; with so few draws that can make a score a little too good. And momentum and the gear that stays can stand in for each other (their numbers go together with r = -.45 to -.5), so a person may
have two descriptions
A STRICTER AND STEADIER WAY, for every model here. To predict one fifth of the people, everything is learned from the other four fifths, from the start, with draws of its own; nothing comes from scripts 152 and 153 but the list of the models. FIRST rounds of draws, each from the group that the
round before has taught; then MEAN more rounds, and the group is the average of what these taught. The place to draw from stays within limits (means within 5, spreads up to 3, on the scale of the draws; what is cut off at a mean is added to its spread)
RULES, set before the run (the same 400 open people)
  1  DOES IT HOLD? Learned anew are NOVA, the end of script 152's way up, the separate parts (152's winner) and SUPERNOVA (153's winner). Supernova holds if it beats NOVA with z > 3. If not, the script stops here and freezes nothing. Supernova is learned a second time with other random numbers:
     how much does a score move by chance alone?
  2  CAN THE GEARS BE SIMPLER? Three forms: the gear can only pull toward the last deck, never away from it (as many numbers, but one description for a person); momentum is taken out, the gear does its work; both. A form MAY TAKE THE PLACE if everything that is lost by then, against THE
     MARK, has an upper limit (one-sided 95%) below .001 per choice. The mark is the end of the way up (as in scripts 152 and 153) or Supernova, whichever predicts better in 1: a gain of the one memory may not be spent on parts that leave. Of those that may, the one with the fewest numbers; with as many numbers, the one whose gear can only pull; then the better score
  3  IS EVERY NEW PART NEEDED? Each new part is taken away alone (the one memory not, script 153 was about that). Of those that may leave by the same rule, the one that is missed least leaves. Then again
  4  CAN THE NUMBERS BE READ? People are made up from the learned group, with numbers that we know and that stay the same for 100 choices. The script learns their group and then each person's numbers from the choices alone. r is the rank correlation of the true and the found numbers:
     .7 and more "can be read", .5 to .7 "partly", below .5 "no". Also how often the true number lies in the 80% range that the script gives (should be about 80%). The same for the share of the 100 choices that a made-up person really was in the second gear. For NOVA, for Supernova as it
     came from script 153 and for the final one. This is the best case: the model is right and the numbers do not wander. No model is chosen by this
  5  THE LOCKED 200 are opened by this script (`open`), in place of the openings of scripts 152 and 153, once, after the frozen files are committed. Tests in this order, one-sided 5%, each one counts only if the one before holds: (a) and (b) as script 152 has them; (c) the final Supernova beats
     NOVA with the same reader (z > 1.645); (d) it is not worse than the mark (upper limit of the loss below .001). A test that has nothing to compare is skipped. With 200 people a miss in (d) can also mean that they are too few. All else is described
The same 400 people were used for many models before, so the gains are too good by a little; the 200 are for that.

  ~/.venvs/p4/bin/python scripts/154_simpler.py check        # a minute or two
  ~/.venvs/p4/bin/python scripts/154_simpler.py              # after script 153. If it stops, run it again: finished models are kept
  ~/.venvs/p4/bin/python scripts/154_simpler.py open         # once: the locked people
Writes output/supernova/simpler.txt, supernova_final.pkl and locked_result.txt. Needs scripts 149 to 153 and their work files (no file of data-raw). P4_CORES sets the cores; NOVA_TEST=folder: a small test on made-up people.
"""
import os, sys
import hashlib, importlib.util, multiprocessing as mp, time
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
s_ = importlib.util.spec_from_file_location("one153", os.path.join(HERE, "153_one_memory.py")); M = importlib.util.module_from_spec(s_); sys.modules["one153"] = M; s_.loader.exec_module(M)
P = M.P; S, np, jax, jnp, F32, TEST, OUT, get, save, gap, line, size = P.S, P.np, P.jax, P.jnp, P.F32, P.TEST, P.OUT, P.get, P.save, P.gap, P.line, M.size
FIRST, MEAN, THIN, FAKE, LIM = *((2, 2) if TEST else (4, 4)), 2, 80 if TEST else 200, .001
P.PARTS["gears up"] = dict(gear=(0, 10, -1.), g_in=(0, 1, -2.5), g_out=(0, 1, -2.5)); P.NAMES["gears up"] = "gears that only pull"; P.LESS["momentum"] = dict(bm=0., tau=.18)
WORK = os.path.join(OUT, "simpler_" + hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("149_nova_rematch.py", "151_supernova_reader.py", "152_supernova_parts.py", "153_one_memory.py", os.path.basename(__file__))) + repr((FIRST, MEAN, THIN, P.DRAWS, P.WANDER)).encode()).hexdigest()[:10])
place = lambda *a: os.path.join(WORK, hashlib.sha256(repr(a).encode()).hexdigest()[:12] + ".pkl")

# ------------------------------------------------------------------ the models
def form(model, up, out):
    """A model with simpler gears. up: the gear can only pull toward the last deck. out: no momentum."""
    return tuple("gears up" if up and p == "gears" else p for p in model[0]), (tuple(g for g in model[1] if g != "own speed of momentum") + ("momentum",) if out else model[1])
def without(model, part): return tuple(p for p in model[0] if p != part), model[1]

# ------------------------------------------------------------------ the stricter and steadier way to learn a group
def near(mu, C):
    """Where to draw from: the group within limits. What is cut off at a mean is added to the spread, so that the group is still covered."""
    f, c = np.minimum(1, 3 / np.sqrt(np.diag(C))), np.clip(mu, -5, 5); return c[None], (C * np.outer(f, f) + np.diag(np.minimum(np.abs(mu - c), 3) ** 2))[None]
def learn(m, ch, net, first, key):
    """The group of these people, learned from the start, and how many draws of the middle person count behind it."""
    mu, C = P.place(m, first); all_, left = [], []
    for r in range(FIRST + MEAN):
        X, B = P.draw(m, dict(ch=ch, net=net), mu, C * (1.5 if r == 0 else 1.3), (key, r), thin=THIN); g = m.learn_group(X, B, "full", 1, 40 if r < 2 else P.SHRINK, rounds=80 if r >= FIRST - 1 else 30); mu, C = g[1][0], g[2][0]
        if r >= FIRST: all_.append((mu, C)); left.append(np.median(m.left(X, B, g))); mu, C = (np.mean(v, 0) for v in zip(*all_))
        mu, C = near(mu, C)
    return *(np.mean(v, 0) for v in zip(*all_)), float(np.median(left))
def start(k):
    """Where the first draws come from: NOVA's best-guess group of script 149, learned without the people of fifth k (all: the mean of the five)."""
    q = [get(S.at("guess", j)) for j in (range(P.FOLDS) if k == "all" else [k])]; return P.OLD_NUMBERS, np.mean([v["mu"] for v in q], 0), np.diag(np.maximum(1.5 * np.mean([v["s2"] for v in q], 0), .02))
def judge(a):
    """One fifth of the people, predicted from a group that was learned from the others; or (k = all) the group of all 400, for made-up people and for the locked ones."""
    model, k, run = a; f = place(model, k, run); t0 = time.time()
    if os.path.exists(f): return a, 0.
    m, d = P.reader(model), S.people(); tr = np.ones(len(d["fold"]), bool) if k == "all" else d["fold"] != k; mu, C, left = learn(m, d["ch"][tr], d["net"][tr], start(k), (k, run)); g = m.pack(np.zeros(1), mu[None], C[None])
    L = {int(i): np.asarray(m.drift(m.facts(d["ch"][i], d["net"][i]), g, P.WAY, m.moves("all"), m.key_("simpler", run, m.Q, int(i)), P.WANDER)) for i in np.flatnonzero(~tr)}; assert all(np.isfinite(l).all() for l in L.values()), P.name_of(model); save(f, dict(model=model, L=L, group=(m.free, mu, C), left=left)); return a, (time.time() - t0) / 60

# ------------------------------------------------------------------ can the numbers be read?
EPS = 1e-6
def in_gear(m, x, s, d, second): return m.step(x, (s[0], jnp.where(second, 1 - EPS, EPS).astype(F32)), d)          # one choice of somebody who is surely in the first or in the second gear
def make_people(model, group, n):
    """People with known numbers that stay; those with gears really change them. Cards: what the open people saw on each deck. Returns choices, outcomes, numbers, share of the choices in the second gear."""
    m, d = P.reader(model), S.people(); rng = np.random.default_rng([S.SEED, 154]); names, mu, C = group; assert names == m.free; x = mu + rng.normal(size=(n, m.Q)) @ np.linalg.cholesky(C).T; X = jnp.asarray(x, F32); cards = [d["net"][d["ch"] == k] for k in range(4)]; ch, net = np.zeros((n, 100), int), np.zeros((n, 100))
    gear = "gear" in names; p = np.asarray(jax.vmap(m.natural)(X)); into, out = (p[:, m.ORDER.index(k)] if gear else np.zeros(n) for k in ("g_in", "g_out")); z = rng.random(n) < into / (into + out + 1e-6); time_ = np.zeros(n); s = jax.vmap(m.begin)(X); f = jax.jit(lambda s, d, z: jax.vmap(lambda x, s, d, z: in_gear(m, x, s, d, z))(X, s, d, z))
    for t in range(100):
        q = [m.facts(np.r_[ch[i, :t], 0].astype(int), np.r_[net[i, :t], 1.]) for i in range(n)]; now = {k: np.stack([v[k][t] for v in q]) for k in q[0]}; c = np.exp(np.stack([np.asarray(f(s, {**now, "me": np.tile(np.eye(4, dtype=np.float32)[j], (n, 1))}, z)[1], float) for j in range(4)], 1)); c /= c.sum(1, keepdims=True); c = np.minimum((c.cumsum(1) < rng.random((n, 1))).sum(1), 3)
        y = np.array([rng.choice(cards[j]) for j in c]); ch[:, t], net[:, t] = c, y; now.update(me=np.eye(4, dtype=np.float32)[c], sg=np.sign(y).astype(np.float32), size=np.where(y == 0, 1, np.abs(y) / 100).astype(np.float32)); s, _ = f(s, now, z); time_ += z; u = rng.random(n); z = np.where(z, u >= out, u < into)
    return ch, net, x, time_ / 100
def gear_time(m, x, d, key):
    """One possible way through the two gears, drawn from all that fit the 100 choices (forward, then backward): the share of the choices in the second gear."""
    p = dict(zip(m.ORDER, m.natural(x))); i, o = p["g_in"], p["g_out"]; both = jax.lax.scan(lambda s, now: (in_gear(m, x, s, now, False)[0], jnp.stack([in_gear(m, x, s, now, False)[1], in_gear(m, x, s, now, True)[1]])), m.begin(x), d)[1]
    def ahead(b, l): w = jnp.exp(l - l.max()); f = b * w[1] / ((1 - b) * w[0] + b * w[1] + 1e-30); return f * (1 - o) + (1 - f) * i, f
    f = jax.lax.scan(ahead, m.begin(x)[1], both)[1]; U = jax.random.uniform(key, (f.shape[0],))
    def back(z, q): f, u, last = q; b1, b0 = f * jnp.where(z, 1 - o, o), (1 - f) * jnp.where(z, i, 1 - i); z = u < jnp.where(last, f, b1 / (b1 + b0 + 1e-30)); return z, z
    return jax.lax.scan(back, False, (f, U, jnp.arange(f.shape[0]) == f.shape[0] - 1), reverse=True)[1].mean()
def rank_r(a, b): return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
def read_numbers(a):
    """Made-up people: their group and then their numbers are found again from the choices alone."""
    model, group = a; f = place(model, "read"); t0 = time.time()
    if os.path.exists(f): return a, 0.
    ch, net, x, really = make_people(model, group, FAKE); m = P.reader(model); mu, C, left = learn(m, ch, net, start("all"), "read"); g = m.pack(np.zeros(1), mu[None], C[None]); nat = jax.jit(jax.vmap(lambda v: m.natural(v)[:m.Q])); gear = "gear" in m.free; share = jax.jit(jax.vmap(lambda v, d, k: gear_time(m, v, d, k), (0, None, 0))); true, found, inside = [], [], []
    for i in range(FAKE):
        d = {k: jnp.asarray(v) for k, v in m.facts(ch[i], net[i]).items()}; _, X, w, _ = m.average(d, g, m.key_("read", m.Q, i), P.DRAWS); X = X[m.pick(m.key_("pick", i), w, 400)]; A, B = np.asarray(nat(jnp.asarray(x[i], F32)[None]), float)[0], np.asarray(nat(X), float)
        if gear: A, B = np.r_[A, really[i]], np.c_[B, np.asarray(share(X, d, jax.random.split(m.key_("way", i), 400)))]
        lo, hi = np.quantile(B, [.1, .9], axis=0); true.append(A); found.append(B.mean(0)); inside.append((A >= lo) & (A <= hi))
    true, found, inside = map(np.array, (true, found, inside)); names = list(m.free) + (["time in the second gear"] if gear else []); save(f, dict(names=names, r=[rank_r(true[:, j], found[:, j]) for j in range(len(names))], inside=inside.mean(0), true=true, found=found, left=left)); return a, (time.time() - t0) / 60

# ------------------------------------------------------------------ the work
def search(pool, say):
    t0 = time.time(); z = get(os.path.join(OUT, "supernova_one.pkl")); base, up, old, won = z["base"], z["up"], z["before"], z["model"]
    def run(what, jobs):
        for i, (a, t) in enumerate(pool.imap_unordered(what, jobs, 1), 1): print(f"  {P.name_of(a[0])}{f', part {a[1]}, run {a[2]}' if len(a) > 2 else ''}: {t:.0f} minutes ({i}/{len(jobs)}); {(time.time() - t0) / 60:.0f} in all", flush=True) if t > .05 else None
    def learnt(models): run(judge, [(mo, k, 1) for mo in dict.fromkeys(models) for k in range(P.FOLDS)])
    def L(mo, r=1): q = {i: l for k in range(P.FOLDS) for i, l in get(place(mo, k, r))["L"].items()}; return np.array([q[i] for i in range(len(q))])
    at = lambda mo: L(mo)[:, 1:].mean(); lost = lambda mo, ref: (lambda v: (v[0], v[0] + 1.645 * v[1]))(gap(L(ref), L(mo))); tell = lambda mo, ref: "loses {:+.4f} (upper limit {:+.4f})".format(*lost(mo, ref)); note = lambda mo: f"{size(mo):2d} numbers, {at(mo):.4f}, draws that count {np.median([get(place(mo, k, 1))['left'] for k in range(P.FOLDS)]):.0f} of {P.DRAWS // THIN}"
    if won == base: say("Supernova is NOVA: there is nothing to do here"); return
    say(f"SUPERNOVA after step 3: {P.name_of(won)}\n"); run(judge, [(mo, k, 1) for mo in dict.fromkeys((base, up, old, won)) for k in range(P.FOLDS)] + [(won, k, 2) for k in range(P.FOLDS)]); say("1 DOES IT HOLD? Every model learned anew, in the stricter and steadier way")
    for n, mo in (("NOVA with everything", base), ("the end of the way up", up), ("the separate parts", old), ("SUPERNOVA", won)): say(f"  {n:24s}{note(mo)}   {P.name_of(mo)}")
    v = gap(L(won), L(base)); holds = v[2] > 3; w = gap(L(won, 2), L(won)); say(f"  Supernova against NOVA {line(v)}; {tell(won, up)} against the end of the way up\n  by chance alone (Supernova learned twice): {w[0]:+.4f} on average, {np.abs((L(won, 2) - L(won))[:, 1:].mean(1)).mean():.4f} for one person\n  -> {'IT HOLDS' if holds else 'IT DOES NOT HOLD. The script stops here and freezes nothing'}")
    if not holds: return
    mark = max((won, up), key=at); say(f"  THE MARK for what follows: {P.name_of(mark)}, {at(mark):.4f}"); now = won; say("\n2 CAN THE GEARS BE SIMPLER? Lost against the mark")
    if "gears" not in now[0]: say("    no gears in the model")
    else:
        forms = {"the gear can only pull": form(now, True, False), "no momentum": form(now, False, True), "both": form(now, True, True)}; learnt(forms.values()); may = {}; say(f"    {'as it is':24s}{tell(now, mark)}; {note(now)}")
        for n, mo in forms.items():
            ok = lost(mo, mark)[1] < LIM; say(f"    {n:24s}{tell(mo, mark)}; {note(mo)}   {'MAY TAKE THE PLACE' if ok else 'no'}")
            if ok: may[n] = mo
        if may: n = min(may, key=lambda n: (size(may[n]), "gears up" not in may[n][0], -at(may[n]))); now = may[n]; say(f"    -> taken: {n}")
        else: say("    none may: the gears stay as they are")
    say("\n3 IS EVERY NEW PART NEEDED? Lost against the mark")
    while True:
        models = {p: without(now, p) for p in now[0] if p not in M.SPEC}; learnt(models.values()); order = sorted(models, key=lambda p: lost(models[p], mark)[0]); free = [p for p in order if lost(models[p], mark)[1] < LIM]
        for p in order: say(f"    without {P.NAMES.get(p, p):22s}{tell(models[p], mark)}; against what we have now: {line(gap(L(models[p]), L(now)))}")
        if not free: say("    none may leave"); break
        now = models[free[0]]; say(f"    -> {P.NAMES.get(free[0], free[0])} leaves")
    say(f"\nSUPERNOVA, final: {P.name_of(now)}\n  {note(now)}\n  against NOVA: {line(gap(L(now), L(base)))}; it {tell(now, mark)} against the mark ({size(mark)} numbers) and {tell(now, up)} against the end of the way up ({size(up)} numbers)")
    run(judge, [(mo, "all", 1) for mo in dict.fromkeys((base, up, won, now))]); group = lambda mo: get(place(mo, "all", 1))["group"]; names, mu, C = group(now); m = P.reader(now); nat = lambda s: np.asarray(m.natural(jnp.asarray(mu + s * np.sqrt(np.diag(C)), F32)))[:m.Q]; e = lambda n, v: np.exp(v) if n == "log_k" else v
    say("The final numbers, the middle person (and from 1 spread below to 1 above): " + "; ".join(f"{'k' if n == 'log_k' else n} {e(n, a):.2f} ({e(n, b):.2f} to {e(n, c):.2f})" for n, a, b, c in zip(names, nat(0), nat(-1), nat(1))))
    say(f"\n4 CAN THE NUMBERS BE READ? {FAKE} made-up people with known numbers. r: true against found; in brackets how often the truth lies in the 80% range"); ask = list(dict.fromkeys((base, won, now))); run(read_numbers, [(mo, group(mo)) for mo in ask]); word = lambda r: "can be read" if r >= .7 else "partly" if r >= .5 else "no"
    for mo in ask: q = get(place(mo, "read")); say(f"  {P.name_of(mo)}"); [say(f"    {n:26s}{r:5.2f} ({i:.0%})  {word(r)}") for n, r, i in sorted(zip(q["names"], q["r"], q["inside"]), key=lambda v: -v[1])]
    f = os.path.join(OUT, "supernova_final.pkl"); save(f, dict(z, model=now, won=won, mark=mark, groups={mo: group(mo) for mo in dict.fromkeys((base, up, mark, now))}, L=L(now), script=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest())); say(f"\nFrozen: output/supernova/supernova_final.pkl, SHA-256 {hashlib.sha256(open(f, 'rb').read()).hexdigest()}\n{(time.time() - t0) / 60:.0f} minutes.")
def locked_job(a): return P.locked_job(a)
def open_them(pool, say):
    z = get(os.path.join(OUT, "supernova_final.pkl")); P.get = lambda f: z if os.path.basename(f) == "supernova.pkl" else get(f); seen = []; P.open_them(pool, lambda x="": (seen.append(x), say(x.replace("what the parts that left cost", "what all simpler forms since the end of the way up cost")))); say()          # script 152's opening with the frozen file of this script: SUPERNOVA there is the final model
    said = lambda s: any(x.startswith(s) for x in seen); go = said("(a) THE BETTER WAY") and (said("(b) THE NEW PARTS HELP") or z["up"] == z["base"]); n, use = 4 if TEST else 14, list(dict.fromkeys((z["model"], z["base"], z["mark"]))); L = {mo: {} for mo in use}
    for mo, r in pool.imap(locked_job, [(mo, z["groups"][mo], c, n) for mo in use for c in range(n)], 1): L[mo].update(r)
    now, base, mark = (np.array([L[mo][i] for i in range(len(L[mo]))]) for mo in (z["model"], z["base"], z["mark"])); v = gap(now, base); c = go and v[2] > 1.645; stop = "NOT TESTED, because a test before does not hold"
    if z["model"] == z["base"]: say("(c) NO TEST: the final Supernova is NOVA"); c = go
    else: say(f"(c) {stop if not go else 'THE FINAL SUPERNOVA BEATS NOVA' if c else 'NOT SHOWN that the final Supernova beats NOVA'}, the same reader: {size(z['model'])} numbers, {now[:, 1:].mean():.4f}, against {size(z['base'])} numbers, {base[:, 1:].mean():.4f}; {line(v)}")
    if z["model"] == z["mark"]: say("(d) NO TEST: the mark is the final model"); return
    v = gap(now, mark); u = -v[0] + 1.645 * v[1]; say(f"(d) {stop if not c else 'IT IS NOT WORSE than the mark' if u < LIM else 'NOT SHOWN that it is as good as the mark'}: {P.name_of(z['mark'])}, {mark[:, 1:].mean():.4f} with {size(z['mark'])} numbers; gain {line(v)}, upper limit of the loss {u:+.4f}")
def check():
    """The simpler gears against a slow count by hand."""
    rng = np.random.default_rng(6); ok = True; ch = rng.integers(0, 4, 100); ch[1:] = np.where(rng.random(99) < .6, ch[:-1], ch[1:]); net = rng.choice([100., 50, -200, 0, 25], 100); x0 = np.array(rng.normal(0, .7, len(P.OLD_NUMBERS)), np.float32); un = lambda v, lo, hi: np.log((v - lo) / (hi - v)); only = (("gears",), ()); G, I, O = 1.7, .12, .3
    def begin(mo): m = P.reader(mo); new = dict(gear=un(G, 0 if "gears up" in mo[0] else -10, 10), g_in=un(I, 0, 1), g_out=un(O, 0, 1)); return m, np.r_[x0[m.keep], [new[n] for n in m.free[len(m.keep):]]]
    def walk(m, x):
        d = m.facts(ch, net); s = m.begin(jnp.asarray(x, F32)); out, V = [], []
        for t in range(100): now = {k: v[t] for k, v in d.items()}; V.append(np.asarray(m.values(jnp.asarray(x, F32), s[0], now))); s, l = m.step(jnp.asarray(x, F32), s, now); out.append(float(l))
        return np.array(out), np.array(V)
    def tell(good, text): print(f"  {'PASS' if good else 'FAIL'}  {text}"); return good
    soft = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum(); m0, xg = begin(only); real, V = walk(m0, xg); b = I / (I + O); hand = []
    for t in range(100):
        p1 = soft(V[t])[ch[t]]; p2 = soft(V[t] + (G * np.eye(4)[ch[t - 1]] if t else 0))[ch[t]]; hand.append(np.log((1 - b) * p1 + b * p2)); b = b * p2 / ((1 - b) * p1 + b * p2); b = b * (1 - O) + (1 - b) * I
    ok &= tell(np.abs(np.array(hand) - real).max() < 1e-4, f"gears: the chances against a count by hand (largest gap {np.abs(np.array(hand) - real).max():.0e})")
    d0 = {k: jnp.asarray(v) for k, v in m0.facts(ch, net).items()}; w = np.asarray(jax.vmap(lambda k: gear_time(m0, jnp.asarray(xg, F32), d0, k))(jax.random.split(jax.random.PRNGKey(1), 4000))); one = np.array([[soft(V[t] + g * (np.eye(4)[ch[t - 1]] if t else 0))[ch[t]] for g in (0, G)] for t in range(100)]); T2 = np.array([[1 - I, I], [O, 1 - O]]); a, b = [np.array([1 - I / (I + O), I / (I + O)]) * one[0]], [np.ones(2)]
    for t in range(1, 100): a.append((a[-1] @ T2) * one[t]); a[-1] /= a[-1].sum()
    for t in range(99, 0, -1): b.append(T2 @ (one[t] * b[-1])); b[-1] /= b[-1].sum()
    both_ = np.array(a) * np.array(b[::-1]); hand = (both_[:, 1] / both_.sum(1)).mean(); ok &= tell(abs(w.mean() - hand) < .005, f"time in the second gear, mean of 4,000 ways through the gears: {w.mean():.3f}; by hand (forward and backward): {hand:.3f}")
    m, x = begin(form(only, True, False)); ok &= tell(np.abs(walk(m, x)[0] - real).max() < 1e-4 and float(m.natural(jnp.asarray(np.r_[x[:len(m.keep)], -9., 0, 0], F32))[m.free.index("gear")]) >= 0, "a gear that can only pull: the same chances for the same pull, never below zero")
    y = xg.copy(); y[m0.free.index("bm")] = 0.; a = walk(m0, y)[0]; m, x = begin(form(only, False, True)); ok &= tell(np.abs(walk(m, x)[0] - a).max() < 1e-4 and m.Q == m0.Q - 2, "no momentum: the same as a momentum of zero, two numbers fewer")
    both = form((("gears", "weight"), ("own speed of momentum",)), True, True); ok &= tell(both == (("gears up", "weight"), ("momentum",)) and size(both) == P.reader(both).Q, f"both: {P.name_of(both)}, {size(both)} numbers")
    a = near(np.array([11., 1.]), np.array([[144., 6.], [6., 1.]])); ok &= tell(np.allclose(a[0], [[5, 1]]) and np.allclose(a[1], [[[18, 1.5], [1.5, 1]]]), "the limits on the place to draw from"); v = rng.normal(size=50); ok &= tell(abs(rank_r(v, np.exp(v)) - 1) < 1e-9 and abs(rank_r(v, -v) + 1) < 1e-9, "rank correlation")
    print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "search"
    if what == "check": sys.exit(0 if check() else 1)
    o = os.path.join(OUT, "locked_result.txt" if what == "open" else "simpler.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    need = os.path.join(OUT, "supernova_one.pkl" if what != "open" else "supernova_final.pkl"); os.path.exists(need) or sys.exit(f"{need} is missing: " + ("script 153 has to finish first" if what != "open" else "run the search first")); os.makedirs(WORK, exist_ok=True); text = []; say = lambda x="": (text.append(x), print(x, flush=True))
    with mp.get_context("spawn").Pool(S.CORES) as pool:
        if what == "open": open_them(pool, say)
        else: say(f"Supernova, step 4: does it hold, can it be simpler, can its numbers be read? {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/154_simpler.py" + (". A TEST ON MADE-UP PEOPLE" if TEST else "") + f"\n{len(S.people()['fold'])} open people; the others stay locked\n"); search(pool, say)
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
