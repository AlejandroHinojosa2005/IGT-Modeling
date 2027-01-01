#!/usr/bin/env python3
"""The bar: does a person leave a deck because it falls below his own bar, and not because another deck looks better? Written January 1, 2027, while script 155 was running (none of its results was seen), and before this run

WHY. Zid et al. (2026, Nature Communications, doi 10.1038/s41467-026-75773-4) say that people in drifting games do not compare all options. They hold one option, follow its value, and leave when it falls below a threshold of their own; then they go to any other option, and the value starts again at
the threshold. Paper 4 knew this model as a rival: it lost against the law in the game of Eckstein et al. But it was never tried as a part of Supernova. A quick look (72 open people) showed that almost all of Minitaur's lead over Supernova comes from choices that leave a deck without a loss. So WHEN people
leave is where something may be missing, and this is an idea about when they leave. Supernova always compares: the last deck's pull stands against the pulls of the three others
THE FORMS, each with numbers of its own for every person
  own bar                     the pull of the deck in hand stands against the person's bar, and not against the other decks. The others only decide where he goes when he leaves. One number (the bar)
  part bar                    both: a share s of the way from the other decks' pull (on the log scale) to the bar; s = 0 is Supernova, s = 1 is "own bar". Two numbers
  since arrival               the value of Zid et al. as one more pull on the deck in hand: u starts at 0 when he comes to a deck, then u <- u + t (outcome - bar - u) after every card there. Outcomes are bent by the person's own curve, as for expected value. Three numbers (strength, never below 0; bar; speed t)
  own bar and since arrival   both ideas together, the whole rule of Zid et al. inside Supernova. Four numbers
  plain pull                  THE CONTROL, not a bar: the same extra pull on the deck in hand at every choice. One number. Supernova has no such constant, and a bar brings one with it. So a bar can look good only because of it
Their memory of staying, which starts again after every move, is close to the part "run" of script 152, which did not pass beside the gears; it is not tried again
HOW. As in script 154: one fifth of the 400 open people is always predicted from what was learned from the other four fifths, from the start, with the DRIFT reader; two rounds of draws more than there, because the forms have up to 22 numbers. In steps 1 and 2 everything is learned twice with other random numbers, and a score is the mean of the two
RULES, set before the run
  1  ON TOP. Each form is added to Supernova (18 numbers). It may join if it predicts better with z > 3 and by .001 per choice or more. Of those that may, the one with the fewest numbers joins; one with more numbers joins in its place only if it beats it with z > 3 and by .001 or more
     (with as many numbers: the better score; the sizes are gone through from the smallest). That people judge by A BAR is said only if the form that joins has one in the other decks' place ("since arrival" alone
     has not) and beats the plain pull with z > 1.645
  2  IN PLACE OF THE GEARS. Each form stands in Supernova where the two gears (three numbers) stood. THE MARK is Supernova or what step 1 made of it, whichever predicts better. A form may take the gears' place if the model then has fewer numbers than the one that step 1 left, and the upper limit
     (one-sided 95%) of everything that is lost against the mark is below .001 per choice. Of those that may, the one with the fewest numbers, then the better score
  3  If nothing passed in 1 and 2, Supernova stays as it is, and steps 3 and 4 are left out. If something passed: CAN ANYTHING LEAVE NOW? Every other part is taken away alone. All of these models are learned once; those that may leave by the rule of step 2 are learned a second time, and the mean of the two counts. Of those that still
     may, the one that is missed least leaves. Then again
  4  CAN THE NUMBERS BE READ? As in script 154, with 200 made-up people. No model is chosen by this
  5  Described, in any case: where the best form of step 1 gains or loses against Supernova (leaving and staying, after a loss and after no loss, first visits), its numbers, and the share s of "part bar" (only a hint: a small share
     of a bar that is far away does the same as a plain pull)
  6  THE 200 OTHER PEOPLE (`open`), only if something passed, once, after the frozen file is committed. They were opened for Supernova on January 1, 2027, and nobody chose anything with them; the idea of the bar comes from the literature, its form from the 400. So they can still test it. If a form joined in
     step 1: the final model predicts them better than Supernova, z > 1.645, also if parts have left since. If forms passed only in step 2: the upper limit of its loss against Supernova is below .001. Both groups are learned from the 400
The 400 people were used for many models before, so this is exploration; new people have to confirm it.

  ~/.venvs/p4/bin/python scripts/156_the_bar.py check        # a minute or two
  ~/.venvs/p4/bin/python scripts/156_the_bar.py              # if it stops, run it again: finished pieces are kept
  ~/.venvs/p4/bin/python scripts/156_the_bar.py open         # once, only if something passed
Writes output/supernova/bar.txt, and if something passed supernova_bar.pkl; open: bar_200.txt. Needs scripts 149 to 154 and their work files (no file of data-raw). P4_CORES sets the cores; NOVA_TEST=folder: a small test on made-up people.
"""
import os, sys
import hashlib, importlib.util, multiprocessing as mp, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
s_ = importlib.util.spec_from_file_location("simpler154", os.path.join(HERE, "154_simpler.py")); M = importlib.util.module_from_spec(s_); sys.modules["simpler154"] = M; s_.loader.exec_module(M)
P = M.P; S, np, jax, jnp, F32, TEST, OUT, get, save, gap, line, size = P.S, P.np, P.jax, P.jnp, P.F32, P.TEST, P.OUT, P.get, P.save, P.gap, P.line, M.size; logsumexp = jax.scipy.special.logsumexp
BASE, GEARS, LIM, RUNS, FOLDS = (("gears up", "weight"), ()), "gears up", .001, (1,) if TEST else (1, 2), range(P.FOLDS)
BAR, SHARE, FRESH, PLAIN = dict(bar=(-10, 10, .3)), dict(share=(0, 1, 0.)), dict(b_here=(0, 10, -2.), bar_here=(-5, 5, 0.), t_here=(0, 1, -1.)), dict(b_stay=(-10, 10, 0.))          # lower limit, upper limit, start on the scale of the draws
FORMS = {"own bar": BAR, "part bar": {**BAR, **SHARE}, "since arrival": FRESH, "own bar and since arrival": {**BAR, **FRESH}, "plain pull": PLAIN}; P.PARTS.update(FORMS)
SAY = dict(bar="the bar", share="share s of the bar", b_here="strength of the value since arrival", bar_here="bar for a card's outcome", t_here="speed of the value since arrival", b_stay="plain pull on the deck in hand"); M.FIRST = 2 if TEST else 6
M.WORK = WORK = os.path.join(OUT, "bar_" + hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("149_nova_rematch.py", "151_supernova_reader.py", "152_supernova_parts.py", "153_one_memory.py", "154_simpler.py", os.path.basename(__file__))) + repr((M.FIRST, M.MEAN, M.THIN, P.DRAWS, P.WANDER)).encode()).hexdigest()[:10])
place = M.place          # script 154's pieces go into this folder
WHOLE = {"own speed of momentum": "momentum", "own speed of routes": "route"}          # a speed has nothing to do when its part is gone

# ------------------------------------------------------------------ the two new parts, inside script 151's model
plain_fresh = P.fresh
def fresh(name):
    """Script 151 for script 152's reader, as script 153 left it, with the bar and the value since arrival added when the model has them. The state is (EV, win frequency, recent pick, momentum, routes) and, if needed, the value since arrival at the end."""
    m = plain_fresh(name); begin, values, learn = m.begin, m.values, m.learn; has = lambda n: n in getattr(m, "free", ())
    def begin2(x): s = begin(x); return (*s, jnp.zeros((), F32)) if has("b_here") else s
    def values2(x, s, d):
        V, p = values(x, s[:5], d), dict(zip(m.ORDER, m.natural(x)))
        if has("b_here"): V = V + p["b_here"] * s[5] * d["last"]
        if has("b_stay"): V = V + p["b_stay"] * d["last"]
        if has("bar"):          # the pulls of the other decks are moved together, so that their sum on the log scale is the bar (or goes the share s of the way). The weight on expected value, which script 152 adds afterwards, is counted in
            full = V + ((jnp.exp(p["w_ev"]) - 1) * s[0] if has("w_ev") else 0.); others = logsumexp(jnp.where(d["last"] > 0, -jnp.inf, full)); V = V + d["has"] * (p["share"] if has("share") else 1.) * (p["bar"] - others) * (1 - d["last"])
        return V
    def learn2(x, s, d):
        new = learn(x, s[:5], d)
        if not has("b_here"): return new
        p = dict(zip(m.ORDER, m.natural(x))); u = s[5] * (d["me"] * d["last"]).sum(); return (*new, u + p["t_here"] * (d["sg"] * d["size"] ** p["alpha"] - p["bar_here"] - u))          # after a move the sum is 0: the value starts again at the bar, then the first card there counts
    m.begin, m.values, m.learn = begin2, values2, learn2; return m
P.fresh = fresh
on_top = lambda f: (BASE[0] + (f,), ()); in_place = lambda f: (tuple(p for p in BASE[0] if p != GEARS) + (f,), ())
def without(model, part): return M.without(model, part) if part in model[0] else (model[0], model[1] + (part,))
def judge(a): return M.judge(a)
def read_numbers(a): return M.read_numbers(a)
def locked_job(a): return P.locked_job(a)

# ------------------------------------------------------------------ the work
def kinds(d):
    """The sorts of choices for the description: people x 100, True or False. Choice 1 belongs to none."""
    ch, net = d["ch"], d["net"]; n = len(ch); stay, lost, first = (np.zeros((n, 100), bool) for _ in range(3)); stay[:, 1:] = ch[:, 1:] == ch[:, :-1]; lost[:, 1:] = net[:, :-1] < 0; T = np.broadcast_to(np.arange(1, 101), (n, 100)); later = T > 1
    for t in range(1, 100): first[:, t] = (ch[:, :t] != ch[:, t:t + 1]).all(1)
    return {"leaves, the last card was no net loss": later & ~stay & ~lost, "leaves after a net loss": later & ~stay & lost, "stays, the last card was no net loss": later & stay & ~lost, "stays after a net loss": later & stay & lost, "first visit to a deck": first, "choices 2 to 10": later & (T < 11), "choices 11 to 50": (T > 10) & (T < 51), "choices 51 to 100": T > 50}
def search(pool, say):
    t0 = time.time()
    def run(what, jobs):
        for i, (a, t) in enumerate(pool.imap_unordered(what, jobs, 1), 1): print(f"  {P.name_of(a[0])}{f', part {a[1]}, run {a[2]}' if len(a) > 2 else ''}: {t:.0f} minutes ({i}/{len(jobs)}); {(time.time() - t0) / 60:.0f} in all", flush=True) if t > .05 else None
    def one(mo, r): q = {i: l for k in FOLDS for i, l in get(place(mo, k, r))["L"].items()}; return np.array([q[i] for i in range(len(q))])
    def L(mo): return np.mean([one(mo, r) for r in RUNS if all(os.path.exists(place(mo, k, r)) for k in FOLDS)], 0)          # the mean over the runs that this model has
    def learnt(models, runs): run(judge, [(mo, k, r) for r in runs for mo in dict.fromkeys(models) for k in FOLDS])
    at = lambda mo: L(mo)[:, 1:].mean(); lost = lambda mo, ref: (lambda v: (v[0], v[0] + 1.645 * v[1]))(gap(L(ref), L(mo))); tell = lambda mo, ref: "loses {:+.4f} (upper limit {:+.4f})".format(*lost(mo, ref)); group = lambda mo: get(place(mo, "all", 1))["group"]
    note = lambda mo: f"{size(mo):2d} numbers, {at(mo):.4f}, draws that count {np.median([get(place(mo, k, r))['left'] for r in RUNS for k in FOLDS if os.path.exists(place(mo, k, r))]):.0f} of {P.DRAWS // M.THIN}"; learnt([BASE] + [f(n) for f in (on_top, in_place) for n in FORMS], RUNS); say(f"SUPERNOVA: {note(BASE)}")
    if len(RUNS) > 1: a, b = (one(BASE, r) for r in RUNS); say(f"  by chance alone (learned twice): {gap(b, a)[0]:+.4f} on average, {np.abs((b - a)[:, 1:].mean(1)).mean():.4f} for one person")
    say("\n1 ON TOP of Supernova"); may = {}
    for n in FORMS:
        v = gap(L(on_top(n)), L(BASE)); ok = v[2] > 3 and v[0] >= LIM; say(f"  {n:28s}{note(on_top(n))}; against Supernova {line(v)}   {'MAY JOIN' if ok else 'no'}")
        if ok: may[n] = on_top(n)
    now = BASE
    if may:
        order = sorted(may, key=lambda n: (size(may[n]), -at(may[n]))); best = order[0]
        for n in order[1:]:
            v = gap(L(may[n]), L(may[best]))
            if size(may[n]) > size(may[best]) and v[2] > 3 and v[0] >= LIM: say(f"  {n} has more numbers than {best}, but beats it: {line(v)}"); best = n
        now = may[best]; v = gap(L(now), L(on_top("plain pull"))); say(f"  -> {best} joins" + ("; it is the control and no bar" if best == "plain pull" else f". Against the plain pull {line(v)}: " + (("PEOPLE JUDGE BY A BAR" if "bar" in FORMS[best] else "THE VALUE SINCE ARRIVAL HELPS, but the decks are still compared with each other") if v[2] > 1.645 else "NOT SHOWN that it is more than a plain pull to stay")))
    else: say("  none may join")
    joined, mark = now != BASE, max((BASE, now), key=at); say(f"\n2 IN PLACE OF THE GEARS. Lost against the mark: {P.name_of(mark)}, {at(mark):.4f}"); may = []
    for n in FORMS:
        mo = in_place(n); ok = size(mo) < size(now) and lost(mo, mark)[1] < LIM; say(f"  {n:28s}{note(mo)}; {tell(mo, mark)}   {'MAY TAKE THE PLACE' if ok else 'no'}")
        if ok: may.append(mo)
    if may: now = min(may, key=lambda mo: (size(mo), -at(mo))); say(f"  -> {P.name_of(now)}: the gears leave")
    else: say("  none may take their place")
    passed = now != BASE
    if not passed: say("\n3 and 4 NOTHING PASSED. Supernova stays as it is")
    else:
        say("\n3 CAN ANYTHING LEAVE NOW? Lost against the mark"); mine = next(p for p in now[0] if p in FORMS)
        while True:
            parts = [p for p in now[0] if p != mine] + [p for p in P.LESS if p not in now[1] and WHOLE.get(p) not in now[1]]; models = {p: without(now, p) for p in (parts if not TEST else parts[:2])}; learnt(models.values(), RUNS[:1]); order = sorted(models, key=lambda p: lost(models[p], mark)[0]); free = [p for p in order if lost(models[p], mark)[1] < LIM]; learnt([models[p] for p in free], RUNS[1:]); order = sorted(models, key=lambda p: lost(models[p], mark)[0]); free = [p for p in free if lost(models[p], mark)[1] < LIM]; free.sort(key=order.index)
            for p in order: say(f"  without {P.NAMES.get(p, p):26s}{tell(models[p], mark)}")
            if not free: say("  none may leave"); break
            now = models[free[0]]; say(f"  -> {P.NAMES.get(free[0], free[0])} leaves")
        say(f"\nFINAL: {P.name_of(now)}\n  {note(now)}; against Supernova {line(gap(L(now), L(BASE)))}")
    show = max((on_top(n) for n in FORMS), key=at); ask = dict.fromkeys([show, on_top("part bar")] + ([now] if passed else [])); run(judge, [(mo, "all", 1) for mo in (*ask, *([BASE] if passed else []))])
    if passed:
        run(read_numbers, [(now, group(now))]); q = get(place(now, "read")); say(f"\n4 CAN THE NUMBERS BE READ? {M.FAKE} made-up people with known numbers. r: true against found; in brackets how often the truth lies in the 80% range"); word = lambda r: "can be read" if r >= .7 else "partly" if r >= .5 else "no"
        for n, r, i in sorted(zip(q["names"], q["r"], q["inside"]), key=lambda v: -v[1]): say(f"    {SAY.get(n, n):38s}{r:5.2f} ({i:.0%})  {word(r)}")
        f = os.path.join(OUT, "supernova_bar.pkl"); save(f, dict(model=now, base=BASE, mark=mark, better=joined, groups={mo: group(mo) for mo in (BASE, now)}, L=L(now), script=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest())); say(f"  Frozen: output/supernova/supernova_bar.pkl, SHA-256 {hashlib.sha256(open(f, 'rb').read()).hexdigest()}")
    say(f"\n5 DESCRIBED. Where does the best form of step 1 differ from Supernova? {P.name_of(show)}"); x = L(show) - L(BASE); n = len(x)
    for k, w in kinds(S.people()).items(): t = np.where(w, x, 0).sum(1) / 99; e = t.std(ddof=1) / np.sqrt(n); say(f"  {k:40s}{w[:, 1:].mean():5.0%} of the choices; {x[w].mean():+.4f} for one of them; {t.mean():+.4f} per choice of the whole game (z {t.mean() / e if e else 0:.1f})")
    def numbers(mo): names, mu, C = group(mo); m = P.reader(mo); nat = lambda s: np.asarray(m.natural(jnp.asarray(mu + s * np.sqrt(np.diag(C)), F32)))[:m.Q]; return list(zip(names, nat(0), nat(-1), nat(1)))
    for mo in ask: say(f"  {P.name_of(mo)}, the middle person (and from 1 spread below to 1 above): " + "; ".join(f"{SAY.get(a, a)} {b:.2f} ({c:.2f} to {d:.2f})" for a, b, c, d in numbers(mo) if mo == now or a in SAY))
    say(f"{(time.time() - t0) / 60:.0f} minutes.")
def open_them(pool, say):
    z = get(os.path.join(OUT, "supernova_bar.pkl")); n, two = 4 if TEST else 14, (z["model"], z["base"]); L = {mo: {} for mo in two}
    for mo, r in pool.imap(locked_job, [(mo, z["groups"][mo], c, n) for mo in two for c in range(n)], 1): L[mo].update(r)
    now, base = (np.array([L[mo][i] for i in range(len(L[mo]))]) for mo in two); v = gap(now, base); up = -v[0] + 1.645 * v[1]; say(f"THE 200 OTHER PEOPLE, for the bar. {time.strftime('%Y-%m-%d %H:%M')}. {len(now)} people, choices 2 to 100; groups from the 400\n\n  {P.name_of(two[0])}: {size(two[0])} numbers, {now[:, 1:].mean():.4f}\n  Supernova: {size(two[1])} numbers, {base[:, 1:].mean():.4f}\n")
    if z["better"]: say(f"{'IT PREDICTS BETTER than Supernova' if v[2] > 1.645 else 'NOT SHOWN that it predicts better than Supernova'}: {line(v)}")
    else: say(f"{'IT IS NOT WORSE than Supernova' if up < LIM else 'NOT SHOWN that it is as good as Supernova'}: gain {line(v)}, upper limit of the loss {up:+.4f}")
def check():
    """The new parts against a slow count by hand."""
    rng = np.random.default_rng(7); ok = True; ch = rng.integers(0, 4, 100); ch[1:] = np.where(rng.random(99) < .6, ch[:-1], ch[1:]); net = rng.choice([100., 50, -200, 0, 25], 100); un = lambda v, lo, hi: np.log((v - lo) / (hi - v)); soft = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
    say = dict(bar=1.3, share=.35, b_here=2.2, bar_here=.4, t_here=.3, b_stay=-.8); old = {n: float(v) for n, v in zip(P.reader(BASE).free, rng.normal(0, .7, P.reader(BASE).Q))}
    def tell(good, text): nonlocal ok; ok &= bool(good); print(f"  {'PASS' if good else 'FAIL'}  {text}")
    def walk(mo, **change):
        """The log chances of the choices, the pulls of the old parts before every choice (with the weight), and the person's numbers."""
        m = P.reader(mo); new = {n: un({**say, **change}[n], *v[:2]) for p in mo[0] if p in FORMS for n, v in FORMS[p].items()}; x = jnp.asarray([{**old, **new}[n] for n in m.free], F32); p = dict(zip(m.ORDER, np.asarray(m.natural(x), float))); d = m.facts(ch, net); s = m.begin(x); out, pulls = [], []; has = m.free; free = m.free
        for t in range(100):
            now = {k: v[t] for k, v in d.items()}; m.free = [n for n in free if n not in SAY]; pulls.append(np.asarray(m.values(x, s[0][:5], now), float) + (np.exp(p["w_ev"]) - 1) * np.asarray(s[0][0], float)); m.free = free; s, l = m.step(x, s, now); out.append(float(l))
        return np.array(out), np.array(pulls), p, m.Q
    def by_hand(pulls, p, mo):
        names = {n for q in mo[0] if q in FORMS for n in FORMS[q]}; out, here = [], 0.; gear = GEARS in mo[0]; g = p["g_in"] / (p["g_in"] + p["g_out"] + 1e-6) if gear else 0.
        for t in range(100):
            V = pulls[t].copy(); last = ch[t - 1] if t else None; rest = [j for j in range(4) if j != last]; c = []
            if t and "b_here" in names: V[last] += p["b_here"] * here
            if t and "b_stay" in names: V[last] += p["b_stay"]
            for pull in (0., p["gear"] if gear else 0.):
                if t and "bar" in names: o = np.log(np.exp(V[rest]).sum()); share = p["share"] if "share" in names else 1.; level = (1 - share) * o + share * p["bar"]; stay = 1 / (1 + np.exp(level - V[last] - pull)); q = np.zeros(4); q[last] = stay; q[rest] = (1 - stay) * soft(V[rest])
                else: q = soft(V + (pull * np.eye(4)[last] if t else 0))
                c.append(q[ch[t]])
            out.append(np.log((1 - g) * c[0] + g * c[1]))
            if gear: g = g * c[1] / ((1 - g) * c[0] + g * c[1]); g = np.clip(g * (1 - p["g_out"]) + (1 - g) * p["g_in"], 1e-4, 1 - 1e-4)
            y = net[t] / 100; u = np.sign(y) * abs(y) ** p["alpha"] if y else 0.
            if "t_here" in names: here = here if t and ch[t] == last else 0.; here += p["t_here"] * (u - p["bar_here"] - here)
        return np.array(out)
    for mo in [f(n) for f in (on_top, in_place) for n in FORMS]: got, pulls, p, Q = walk(mo); e = np.abs(got - by_hand(pulls, p, mo)).max(); tell(e < 3e-4 and Q == size(mo), f"{P.name_of(mo)}: {Q} numbers; the chances against a count by hand, largest gap {e:.0e}")
    a = walk(BASE)[0]; tell(np.abs(by_hand(*walk(BASE)[1:3], BASE) - a).max() < 3e-4, "Supernova without a bar: the same count by hand"); b = walk(on_top("part bar"), share=1e-6)[0]; c = walk(on_top("since arrival"), b_here=1e-6)[0]; tell(max(np.abs(a - b).max(), np.abs(a - c).max()) < 3e-4, "a share of 0 and a strength of 0 give Supernova back")
    a, b = walk(on_top("own bar"))[0], walk(on_top("part bar"), share=1 - 1e-6)[0]; tell(np.abs(a - b).max() < 3e-4, 'a share of 1 is "own bar"')
    d = dict(ch=ch[None], net=net[None]); k = kinds(d); q = list(k.values()); tell((sum(v.astype(int) for v in q[:4])[0, 1:] == 1).all() and (sum(v.astype(int) for v in q[5:])[0, 1:] == 1).all() and not any(v[0, 0] for v in q) and q[4].sum() == len(set(ch)) - 1, "the sorts of choices: every choice after the first stands in one of four kinds and in one of three times")
    print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "search"
    if what == "check": sys.exit(0 if check() else 1)
    if what not in ("search", "open"): sys.exit("check, open, or nothing")
    o = os.path.join(OUT, "bar_200.txt" if what == "open" else "bar.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    if what == "open" and not os.path.exists(os.path.join(OUT, "supernova_bar.pkl")): sys.exit("There is no supernova_bar.pkl: nothing passed, or the search has not been run")
    os.makedirs(WORK, exist_ok=True); text = []; say = lambda x="": (text.append(x), print(x, flush=True))
    with mp.get_context("spawn").Pool(S.CORES) as pool:
        if what == "open": open_them(pool, say)
        else: say(f"The bar: does a person leave a deck because it falls below his own bar? {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/156_the_bar.py" + (". A TEST ON MADE-UP PEOPLE" if TEST else "") + f"\n{len(S.people()['fold'])} open people\n"); search(pool, say)
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
