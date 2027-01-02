#!/usr/bin/env python3
"""How do people forget what a card brought, is their learning imprecise, and is there a ghost? Written January 1 and 2, 2027, before this run and after a quick race (not a script of the project) that changed the rule but kept the group of people as it was

WHY. Supernova has one way to forget: the money value of a deck that is not picked keeps the part D of itself at every choice, and goes to zero. This was taken over from older models and never tested against other ways. Alejandro asked what the most accurate way is (January 1, 2027), and if learning is imprecise, as Findling et al. (2019, Nature
Neuroscience, doi 10.1038/s41593-019-0518-9) found in other games. In the quick race (400 open people) no other way was better. But the race was not fair: there "no forgetting" lost .0068, and in script 152, where the whole group was learned again, only .0027. So here every form learns its own group from the start. The same holds for his idea of a ghost: that switching comes from something random and hidden in the brain that lasts for some choices, so that it cannot be measured but perhaps predicted. Quick looks with the old group could not rule out a ghost of medium size (Neon's audit)
THE FORMS. Each takes the place of the fading in Supernova with 17 personal numbers (script 155). u is the card's outcome, bent by the person's curve, A his learning speed after a gain or a loss, D his number between 0 and 1
  as it is           picked deck: EV <- EV + A (u - EV); the others: EV <- D EV                                                                                 17 numbers
  to the start       the others: EV <- start + D (EV - start). The memory goes back to what the person thought before the first card                          17
  to the average     the others: EV <- mean + D (EV - mean), mean = the mean of all cards so far, of all decks (the start value counts as one card)            17
  all decks          the picked deck fades too, before it learns                                                                                               17
  adds up            the decay rule of the older models of this game (Yechiam and Busemeyer, 2005; Ahn et al., 2008): all decks fade, and the card is added: EV <- D EV + A u for the picked deck. Nothing is compared with what was expected   17
  power law          the others: a deck that was last picked k choices ago loses less and less: EV <- EV ((1 + k) / (2 + k))^q, k = 0 at the first choice without it. D says how much is left after 5 choices, as in the form that stands now: q = -5 ln D / ln 6   17
  single cards       no running value: every card is remembered. Its weight is w = A (choices since)^-d; EV = sum(w u) / (1 + sum(w)), the start value is one more card from before the game with A = 1. So every deck goes to zero as its cards get old. d is the person's, between 0 and 5; D is gone   17
  learns anew        the others do not fade. But the longer a deck was not picked, the more its next card counts: 1 - (1 - A) D^k in the place of A, k = the choices without it. The memory does not get weaker, it is trusted less   17
  losses apart       gains and losses are two memories, EV = gains - losses; both learn with A, losses keep the part D_loss of their own (a start value above 0 is a gain, one below 0 a loss)   18
  two speeds         EV = (1 - w) EV as it is + w slow, where slow learns with a speed of .1 and never fades; w is the person's                               18
  imprecise learning picked deck: what is learned gets noise of the size zeta x |change of EV| (Findling et al.); zeta is the person's, between 0 and 3          18
  imprecise memory   the others: EV <- D EV + noise of the size sigma at every choice without the deck, once it has been picked: the memory gets blurred, not only weaker; sigma is the person's, between 0 and 2   18
  hidden push        the ghost: every deck has a push of its own that nobody sees, g <- .5^(1/5) g + new noise, so half of it is gone after 5 choices. It is added to the deck's pulls. Its size (the spread of g) is the person's, between 0 and 3; EV fades as it is                18
The noise of the last three is never seen; the model only believes it. So a possible person carries eight copies of his memory with different noise. At every choice they are weighed by how well they fit it, drawn again by these weights, and only then they learn, with new noise. This gives the chance of his choices right on average, also while the group is learned (one
copy would not be enough there: unlucky noise would count against all noise). Eight are few; `check` says how exact they are: a hidden push of .5 is at the edge of what they can show, so a "no" speaks only about small ones, and only about one that is half gone after 5 choices.
For speed the noise is read from a table of a million normal numbers, at a place that depends on the person's numbers and the choice, and "single cards" sums its cards with fading parts of 23 speeds in the place of going through all of them; `check` compares both with the exact way
HOW. As in scripts 154 and 156: one fifth of the 400 open people is always predicted from what was learned from the other four fifths, from the start, with the DRIFT reader. Everything is learned once. Then "as it is" and every form that did not lose with z > 3 are learned a second time with other random numbers, and a score is the mean of the two. The three forms with
noise take about eleven times as long, are learned once and have a command of their own. The standard errors are those over people; people of one fifth share a group, so the true ones are a little larger
RULES, set before the run
  1  A form takes the place of "as it is" if it predicts better with z > 3 and by .001 per choice or more. Of several, the one with the best score
  2  The words for the others: WORSE if it loses with z > 3; BETTER, BUT LITTLE if it gains with z > 3 but less than .001; WITHIN .001 if the upper limit (one-sided 95%) of its loss is below .001; else NOT TOLD APART
  3  IMPRECISE LEARNING HELPS only if its form passes rule 1. If not, we say that it was not shown to help in this model and with this way of learning, and give the estimate with its limits; not that it is absent. The same for the ghost (hidden push)
  4  If a form passes, it is learned from all 400 and frozen. It does not enter the registered match on the 59 new people, whose Supernova is frozen already
  5  Described: how long the value of a deck lives (the number of choices until half of it is gone, for the middle person and from 1 spread below to 1 above); the numbers of every form (the mean of the five fifths); where the best other form differs from Supernova
Twelve rivals on people who were used for many models before: this is exploration.

  ~/.venvs/p4/bin/python scripts/158_forgetting.py check        # a minute or two
  ~/.venvs/p4/bin/python scripts/158_forgetting.py              # the nine forms without noise. If it stops, run it again: finished pieces are kept
  ~/.venvs/p4/bin/python scripts/158_forgetting.py noise        # the three forms with noise, against the same "as it is"; about twice as long
Writes output/supernova/forgetting.txt and noise.txt, and supernova_forgetting.pkl or supernova_noise.pkl if something passed. Needs scripts 149 to 156 and their work files (no file of data-raw). P4_CORES sets the cores; NOVA_TEST=folder: a small test on made-up people.
"""
import os, sys
import hashlib, importlib.util, multiprocessing as mp, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
M = load("simpler154", "154_simpler.py"); P = M.P; S, np, jax, jnp, F32, TEST, OUT, get, save, gap, line, size = P.S, P.np, P.jax, P.jnp, P.F32, P.TEST, P.OUT, P.get, P.save, P.gap, P.line, M.size
LIM, RUNS, FOLDS, NOW, HABIT, SLOW = .001, (1,) if TEST else (1, 2), range(P.FOLDS), "as it is", .05, .1
FORMS = {"to the start": {}, "to the average": {}, "all decks": {}, "adds up": {}, "power law": {}, "single cards": dict(d_card=(0, 5, -1.4)), "learns anew": {}, "losses apart": dict(D_loss=(0, 1, 2.)), "two speeds": dict(w_slow=(0, 1, -1.5)), "imprecise learning": dict(zeta=(0, 3, -2.5)), "imprecise memory": dict(sigma=(0, 2, -3.)), "hidden push": dict(push=(0, 3, -2.5))}          # lower limit, upper limit, start on the scale of the draws
NOISY, COPIES, LASTS = ("imprecise learning", "imprecise memory", "hidden push"), int(os.environ.get("FORGET_COPIES", 2)) if TEST else 8, .5 ** (1 / 5); SAY = dict(push="size of the hidden push", d_card="power of forgetting d", D_loss="what the memory of losses keeps", w_slow="share of the slow memory", zeta="noise of learning zeta", sigma="noise of memory sigma", D="D")
P.PARTS.update(FORMS); P.LESS["own speed of the route"] = dict(tT=.2); P.LESS["fading, for cards"] = dict(D=1.); BASE = (("gears up", "weight"), ("own speed of the route",)); model_of = lambda f: BASE if f == NOW else (BASE[0] + (f,), BASE[1] + (("fading, for cards",) if f == "single cards" else ())); M.FIRST = 2 if TEST else 6
M.WORK = WORK = os.path.join(OUT, "forgetting_" + hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("149_nova_rematch.py", "151_supernova_reader.py", "152_supernova_parts.py", "153_one_memory.py", "154_simpler.py", os.path.basename(__file__))) + repr((M.FIRST, M.MEAN, M.THIN, P.DRAWS, P.WANDER)).encode()).hexdigest()[:10]); place = M.place

# ------------------------------------------------------------------ the forms, inside script 151's model
def slow(ch):
    """Habit as in script 155: a slow step with a speed of .05 for everybody, in the unit of the count."""
    H = np.zeros((len(ch), 4)); unit = HABIT / (1 - (1 - HABIT) ** 100)
    for i in range(1, len(ch)): H[i] = H[i - 1] * (1 - HABIT); H[i, ch[i - 1]] += unit
    return H.astype(np.float32)
STEP = .5; RATES = np.r_[0., np.exp(np.arange(np.log(.0005), np.log(25.), STEP))]
def powers(d):
    """(age)^-d as a sum of fading parts, c_k e^(-rate_k age), so that the cards need not be gone through one by one: age^-d = the integral of rate^(d - 1) e^(-rate age) over the rates, divided by Gamma(d). The first part, with a rate of 0, stands for all rates that are too small to matter in 100 choices."""
    r = jnp.asarray(RATES[1:], F32); g = jax.scipy.special.gammaln(d + 1); return jnp.concatenate([jnp.exp(d * (jnp.log(r[0]) - STEP / 2) - g)[None], STEP * d * jnp.exp(d * jnp.log(r) - g)])
plain_fresh, plain_reader = P.fresh, P.reader
def fresh(name):
    """Script 151 for script 152's reader, as script 153 left it, with another rule for EV. The state is (EV, win frequency, recent pick, momentum, routes) and what the form needs more at the end."""
    m = plain_fresh(name); begin, values, learn, facts = m.begin, m.values, m.learn, m.facts; m.form = NOW
    def facts2(ch, net):
        f = dict(facts(ch, net)); T = len(ch); f["H"] = slow(ch); f["t"] = np.arange(T).astype(np.float32); ago = np.zeros((T, 4)); l = np.full(4, -1)
        for t in range(T): ago[t] = t - l - 1; l[ch[t]] = t          # before choice t: the choices that went by since the deck was last picked (0: it was the last one); a deck that was never picked counts from the start
        f["ago"] = ago.astype(np.float32)
        f["known"] = (ago < np.arange(T)[:, None]).astype(np.float32)          # was this deck picked before?
        return f
    def begin2(x):
        s = begin(x); Q0 = dict(zip(m.ORDER, m.natural(x)))["Q0"]; z = jnp.zeros(4, F32); return (*s, *{"to the average": (jnp.zeros((), F32),), "losses apart": (z + jnp.maximum(-Q0, 0),), "two speeds": (Q0 + z, Q0 + z), "single cards": (jnp.zeros((len(RATES), 4), F32), jnp.zeros((len(RATES), 4), F32)), "hidden push": (z,)}.get(m.form, ()))
    def learn2(x, s, d):
        new = learn(x, s[:5], d); f = m.form
        if f == NOW: return new
        p = dict(zip(m.ORDER, m.natural(x))); Ev, me, sg = s[0], d["me"], d["sg"]; u = sg * d["size"] ** p["alpha"]; A = jnp.where(sg < 0, p["Apun"], p["Arew"]); D = p["D"]; picked = lambda a, b: jnp.where(me > 0, a, b); own = (1 - A) * Ev + A * u; more = ()
        if f == "to the start": E = picked(own, p["Q0"] + D * (Ev - p["Q0"]))
        if f == "to the average": q = s[5] + u; mean = (q + p["Q0"]) / (d["t"] + 2); E, more = picked(own, mean + D * (Ev - mean)), (q,)
        if f == "all decks": E = picked((1 - A) * D * Ev + A * u, D * Ev)
        if f == "power law": k = d["ago"]; q = -5 * jnp.log(jnp.clip(D, 1e-6, 1.)) / np.log(6.); E = picked(own, Ev * ((1 + k) / (2 + k)) ** q)
        if f == "single cards": less = jnp.exp(-jnp.asarray(RATES, F32))[:, None]; W, U = ((s[5 + j] + me * A * v) * less for j, v in enumerate((1., u))); c = powers(p["d_card"]); w0 = jnp.exp(-p["d_card"] * jnp.log(d["t"] + 2)); E, more = (w0 * p["Q0"] + c @ U) / (1 + w0 + c @ W), (W, U)          # the weighted sums of all cards, one for every rate
        if f == "adds up": E = D * Ev + me * A * u
        if f == "learns anew": a = 1 - (1 - A) * D ** d["ago"]; E = picked((1 - a) * Ev + a * u, Ev)
        if f == "losses apart": L = s[5]; G = Ev + L; G = picked((1 - A) * G + A * jnp.maximum(u, 0), D * G); L = picked((1 - A) * L + A * jnp.maximum(-u, 0), p["D_loss"] * L); E, more = G - L, (L,)
        if f == "two speeds": a = picked((1 - A) * s[5] + A * u, D * s[5]); b = picked(s[6] + SLOW * (u - s[6]), s[6]); E, more = (1 - p["w_slow"]) * a + p["w_slow"] * b, (a, b)
        if f in NOISY: E, more = new[0], s[5:]          # the noise comes in `copies`
        return (E.astype(F32), *new[1:], *more)
    m.facts, m.begin, m.values, m.learn = facts2, begin2, lambda x, s, d: values(x, s[:5], d) + (s[5] if m.form == "hidden push" else 0.), learn2; return m
TABLE = (lambda v: np.r_[v, v[:8192]][:2 ** 20 + 8192])(np.random.default_rng(158).normal(size=2 ** 20).astype(np.float32))          # a million normal numbers; every possible person and choice reads a place of its own in it
def copies(m, n=COPIES):
    """A possible person with n copies of his state that differ by their noise: weighed by the choice, drawn again, then they learn with new noise. The random numbers are fixed by his numbers and the choice, so that script 151's code stays as it is."""
    begin, step = m.plain_begin, m.plain_step; lse = jax.scipy.special.logsumexp
    def mark(x, t):          # a whole number that belongs to these numbers and this choice, well mixed
        h = jax.lax.bitcast_convert_type((x * jnp.arange(1, len(x) + 1)).sum().astype(F32), jnp.uint32) + jnp.uint32(t) * jnp.uint32(2654435769)
        for a, b in ((16, 2246822507), (13, 3266489909)): h = (h ^ (h >> a)) * jnp.uint32(b)
        return h ^ (h >> 16)
    def normals(h): return jnp.asarray(TABLE)[(h & jnp.uint32(2 ** 20 - 1)).astype(jnp.int32) + jnp.arange(4 * n).reshape(n, 4)]
    own = ((0, None, None, None, None, *((0,) if m.form == "hidden push" else ())), 0); each = jax.vmap(step, (None, own, None), (own, 0))          # only EV, the push and the belief about the gear differ between the copies; the other memories are the same for all and are counted once
    take = lambda s, i: ((s[0][0][i], *s[0][1:5], *(v[i] for v in s[0][5:])), s[1][i])
    def one(x, S, d):
        new, l = each(x, S, d); p = dict(zip(m.ORDER, m.natural(x))); h = mark(x, d["t"].astype(jnp.uint32)); w = jnp.cumsum(jnp.exp(l - lse(l))); i = jnp.minimum(jnp.searchsorted(w, (jnp.arange(n) + ((h * jnp.uint32(3266489917)) >> 8).astype(F32) / 2 ** 24) / n), n - 1)
        core, gear = take(new, i); e = normals(h)
        if m.form == "hidden push": core = (*core[:5], (LASTS * core[5] + p["push"] * np.sqrt(1 - LASTS ** 2) * e).astype(F32))
        else: size = d["me"] * p["zeta"] * jnp.abs(core[0] - S[0][0][i]) if m.form == "imprecise learning" else (1 - d["me"]) * d["known"] * p["sigma"]; core = ((core[0] + size * e).astype(F32), *core[1:])
        return (core, gear), lse(l) - float(np.log(n))
    def many(x):
        core, gear = begin(x); up = lambda v: jnp.broadcast_to(v, (n, *jnp.shape(v)))
        return (up(core[0]), *core[1:5], *((p_ * normals(mark(x, 1000)),) if (p_ := dict(zip(m.ORDER, m.natural(x))).get("push")) is not None else ())), up(gear)
    m.begin, m.step = many, one
def reader(model):
    m = plain_reader(model)
    if not hasattr(m, "plain_step"):
        m.form = next((p for p in model[0] if p in FORMS), NOW); m.plain_begin, m.plain_step = m.begin, m.step
        if m.form in NOISY: copies(m)
    return m
P.fresh, P.reader = fresh, reader
def judge(a): return M.judge(a)

# ------------------------------------------------------------------ the work
def kinds(d):
    """The sorts of choices for the description, as in script 156."""
    ch, net = d["ch"], d["net"]; n = len(ch); stay, lost, first = (np.zeros((n, 100), bool) for _ in range(3)); stay[:, 1:] = ch[:, 1:] == ch[:, :-1]; lost[:, 1:] = net[:, :-1] < 0; later = np.broadcast_to(np.arange(100) > 0, (n, 100))
    for t in range(1, 100): first[:, t] = (ch[:, :t] != ch[:, t:t + 1]).all(1)
    return {"leaves, the last card was no net loss": later & ~stay & ~lost, "leaves after a net loss": later & ~stay & lost, "stays, the last card was no net loss": later & stay & ~lost, "stays after a net loss": later & stay & lost, "first visit to a deck": first}
def search(pool, say, noisy=False):
    t0 = time.time(); mine = [f for f in FORMS if (f in NOISY) == noisy]; names = [NOW, *mine]; model = {f: model_of(f) for f in names}; back = {mo: f for f, mo in model.items()}
    def run(jobs):
        for i, (a, t) in enumerate(pool.imap_unordered(judge, jobs, 1), 1): print(f"  {back[a[0]]}, part {a[1]}, run {a[2]}: {t:.0f} minutes ({i}/{len(jobs)}); {(time.time() - t0) / 60:.0f} in all", flush=True) if t > .05 else None
    has = lambda f: [r for r in RUNS if all(os.path.exists(place(model[f], k, r)) for k in FOLDS)]; one = lambda f, r: (lambda q: np.array([q[i] for i in range(len(q))]))({i: l for k in FOLDS for i, l in get(place(model[f], k, r))["L"].items()}); mean = lambda f: np.mean([one(f, r) for r in has(f)], 0); left = lambda f: np.median([get(place(model[f], k, r))["left"] for r in has(f) for k in FOLDS])
    run([(model[f], k, 1) for f in (*mine, NOW) for k in FOLDS]); again = [NOW] if noisy else [NOW] + [f for f in mine if gap(one(f, 1), one(NOW, 1))[2] > -3]; run([(model[f], k, r) for r in RUNS[1:] for f in again for k in FOLDS]); L = {f: mean(f) for f in names}; at = {f: L[f][:, 1:].mean() for f in names}
    say(f"SUPERNOVA as it is: {size(model[NOW])} numbers, {at[NOW]:.4f}; draws that count {left(NOW):.0f} of {P.DRAWS // M.THIN}")
    if len(has(NOW)) > 1: a, b = (one(NOW, r) for r in RUNS); say(f"  by chance alone (learned twice): {gap(b, a)[0]:+.4f} on average")
    say("\nTHE OTHER FORMS against it, the best first"); best = None
    for f in sorted(mine, key=lambda f: -at[f]):
        v = gap(L[f], L[NOW]); up = -v[0] + 1.645 * v[1]; passes = v[2] > 3 and v[0] >= LIM; word = "TAKES THE PLACE" if passes else "better, but little" if v[2] > 3 else "worse" if v[2] < -3 else "within .001" if up < LIM else "not told apart"; best = f if passes and best is None else best
        say(f"  {f:20s}{size(model[f]):3d} numbers, {at[f]:.4f}; {line(v)}; upper limit of the loss {up:+.4f}; learned {len(has(f))}x, draws that count {left(f):.0f}   {word}")
    for f, word in (("imprecise learning", "IMPRECISE LEARNING"), ("hidden push", "THE GHOST (hidden push)")) if noisy else (): v = gap(L[f], L[NOW]); say(("\n" if f == "imprecise learning" else "") + word + (" HELPS" if v[2] > 3 and v[0] >= LIM else " IS NOT SHOWN TO HELP in this model and with this way of learning") + f": {v[0]:+.4f} per choice (95%: {v[0] - 1.96 * v[1]:+.4f} to {v[0] + 1.96 * v[1]:+.4f})")
    say("TAKES THE PLACE OF THE FADING, or joins it: " + (best if best else "none. Supernova stays as it is"))
    show = max(mine, key=at.get); group = lambda f: (get(place(model[f], 0, 1))["group"][0], *(np.mean([get(place(model[f], k, 1))["group"][j] for k in FOLDS], 0) for j in (1, 2)))
    say("\nDESCRIBED\n  The numbers of every form: the middle person (and from 1 spread below to 1 above), the mean of the five fifths. D means what the form does with it")
    for f in names:
        g, mu, C = group(f); m = P.reader(model[f]); nat = lambda s: np.asarray(m.natural(jnp.asarray(mu + s * np.sqrt(np.diag(C)), F32)))[:m.Q]; q = {n: (a, b, c) for n, a, b, c in zip(g, nat(0), nat(-1), nat(1))}; say(f"    {f:20s}" + "; ".join(f"{SAY[n]} {q[n][0]:.3f} ({q[n][1]:.3f} to {q[n][2]:.3f})" for n in q if n in SAY))
        if f == NOW: half = [np.log(.5) / np.log(min(v, 1 - 1e-6)) for v in q["D"]]; say(f"    {'':20s}half of a deck's value is gone after {half[0]:.0f} choices without it ({half[1]:.1f} to {half[2]:.0f})")
    say(f"  Where does the best other form differ from Supernova? {show}"); x = L[show] - L[NOW]; n = len(x)
    for k, w in kinds(S.people()).items(): t = np.where(w, x, 0).sum(1) / 99; e = t.std(ddof=1) / np.sqrt(n); say(f"    {k:40s}{w[:, 1:].mean():5.0%} of the choices; {x[w].mean():+.4f} for one of them; {t.mean():+.4f} per choice of the whole game (z {t.mean() / e if e else 0:.1f})")
    if best: run([(model[best], "all", 1)]); o = os.path.join(OUT, "supernova_noise.pkl" if noisy else "supernova_forgetting.pkl"); save(o, dict(form=best, model=model[best], group=get(place(model[best], "all", 1))["group"], L=L[best], script=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest())); say(f"  Frozen: {os.path.basename(o)}, SHA-256 {hashlib.sha256(open(o, 'rb').read()).hexdigest()}")
    say(f"{(time.time() - t0) / 60:.0f} minutes.")
def check():
    """Every form against a slow count by hand, and Supernova against the form of script 155."""
    rng = np.random.default_rng(8); ok = True; ch = rng.integers(0, 4, 100); ch[1:] = np.where(rng.random(99) < .6, ch[:-1], ch[1:]); net = rng.choice([100., 50, -200, 0, 25], 100); un = lambda v, lo, hi: np.log((v - lo) / (hi - v)); give = dict(d_card=.8, D_loss=.7, w_slow=.3, zeta=.6, sigma=.4, push=.5); old = {n: float(v) for n, v in zip(P.reader(BASE).free, rng.normal(0, .7, P.reader(BASE).Q))}
    def tell(good, text): nonlocal ok; ok &= bool(good); print(f"  {'PASS' if good else 'FAIL'}  {text}")
    def walk(f, **change):
        m = P.reader(model_of(f)); x = jnp.asarray([{**old, **{n: un({**give, **change}[n], *v[:2]) for n, v in FORMS.get(f, {}).items()}}[n] for n in m.free], F32); p = dict(zip(m.ORDER, np.asarray(m.natural(x), float))); d = m.facts(ch, net); s = m.begin(x); E, out = [], []
        for t in range(100): s, l = m.step(x, s, {k: v[t] for k, v in d.items()}); E.append(np.asarray(s[0][0], float)); out.append(float(l))
        return np.array(E), np.array(out), p, m.Q
    def by_hand(f, p):
        E = np.full(4, p["Q0"]); G, L, a, b = np.maximum(E, 0), np.maximum(-E, 0), E.copy(), E.copy(); cards, out, last = [], [], np.full(4, -1); D = p["D"]
        for t in range(100):
            j, y = ch[t], net[t] / 100; u = np.sign(y) * abs(y) ** p["alpha"] if y else 0.; A = p["Apun"] if y < 0 else p["Arew"]; cards.append((t, j, u, A)); mean = (p["Q0"] + sum(c[2] for c in cards)) / (len(cards) + 1); e = E.copy()
            for i in range(4):
                if f == "single cards": w = [(c[3] * (t + 1 - c[0]) ** -p["d_card"], c[2]) for c in cards if c[1] == i] + [((t + 2) ** -p["d_card"], p["Q0"])]; e[i] = sum(q * v for q, v in w) / (1 + sum(q for q, _ in w)); continue
                if f == "losses apart": G[i] = G[i] + A * (max(u, 0) - G[i]) if i == j else D * G[i]; L[i] = L[i] + A * (max(-u, 0) - L[i]) if i == j else p["D_loss"] * L[i]; e[i] = G[i] - L[i]; continue
                if f == "two speeds": a[i] = a[i] + A * (u - a[i]) if i == j else D * a[i]; b[i] = b[i] + SLOW * (u - b[i]) if i == j else b[i]; e[i] = (1 - p["w_slow"]) * a[i] + p["w_slow"] * b[i]; continue
                if f == "adds up": e[i] = D * E[i] + (A * u if i == j else 0)
                elif f == "learns anew": e[i] = E[i] + (1 - (1 - A) * D ** (t - last[i] - 1)) * (u - E[i]) if i == j else E[i]
                elif i == j: v = E[i] * D if f == "all decks" else E[i]; e[i] = v + A * (u - v)
                elif f == "to the start": e[i] = p["Q0"] + D * (E[i] - p["Q0"])
                elif f == "to the average": e[i] = mean + D * (E[i] - mean)
                elif f == "power law": k = t - last[i] - 1; e[i] = E[i] * ((1 + k) / (2 + k)) ** (-5 * np.log(D) / np.log(6))
                else: e[i] = D * E[i]
            last[j] = t; E = e; out.append(E)
        return np.array(out)
    for f in [NOW, *FORMS]:
        if f in NOISY: continue
        E, _, p, Q = walk(f); e = np.abs(E - by_hand(f, p)).max(); tell(e < (.02 if f == "single cards" else 2e-3) and Q == size(model_of(f)) == 17 + (f in ("losses apart", "two speeds")), f"{f}: {Q} numbers; EV against a count by hand, largest gap {e:.0e}")
    age = np.arange(1, 101.); bad = max(np.abs((np.asarray(powers(jnp.asarray(v, F32)), float)[:, None] * np.exp(-RATES[:, None] * age)).sum(0) - age ** -v).max() for v in (.02, .1, .3, .7, 1, 2, 3, 4.5, 5)); tell(bad < .01, f"single cards: a power of the age as a sum of fading parts, largest gap {bad:.4f} (the weight of a new card is 1)")
    a = walk(NOW); C = load("constants155", "155_constants.py"); m = C.reader(.05)
    x = jnp.asarray([{**old, "tT": un(.2, 0, 1)}[n] for n in m.free], F32); d = m.facts(ch, net); s = m.begin(x); out = []
    for t in range(100): s, l = m.step(x, s, {k: v[t] for k, v in d.items()}); out.append(float(l))
    tell(np.abs(np.array(out) - a[1]).max() < 1e-3, f"as it is: the chances of script 155's Supernova come back, largest gap {np.abs(np.array(out) - a[1]).max():.0e}")
    for f, n in zip(NOISY, ("zeta", "sigma", "push")):
        m = P.reader(model_of(f)); x = lambda v: jnp.asarray([{**old, n: un(v, *FORMS[f][n][:2])}[k] for k in m.free], F32); d = {k: jnp.asarray(v) for k, v in m.facts(ch, net).items()}
        def chance(y): return jax.lax.scan(lambda s, i: m.step(y, s, {k: v[i] for k, v in d.items()}), m.begin(y), jnp.arange(100))[1]
        tell(np.abs(np.asarray(chance(x(1e-6))) - a[1]).max() < 1e-3 and m.Q == 18, f"{f}: with no noise Supernova comes back"); X = jnp.asarray(np.array([np.asarray(x(give[n]))] * 400) + 1e-4 * rng.normal(size=(400, m.Q)), F32)
        few = np.asarray(jax.jit(jax.vmap(chance))(X), float).sum(1); copies(m, 2000); big = np.asarray(jax.jit(jax.vmap(chance))(X[:8]), float).sum(1); top = few.max(); mean = np.log(np.exp(few - top).mean()) + top; tell(abs(mean - big.mean()) < .35, f"    {COPIES} copies are right on average: log chance of 100 choices {mean:.2f}, with 2,000 copies {big.mean():.2f}; one try is off by {few.std():.2f} (with {SAY[n]} = {give[n]})")
        t = next(i for i in range(5, 100) if ch[i] != ch[i - 1]); now = {k: v[t] for k, v in d.items()}; y = x(give[n]); s = m.begin(y)          # one choice from 2,000 copies that are all the same: what does the noise do, and where?
        for i in range(t): s, _ = m.step(y, s, {k: v[i] for k, v in d.items()})
        first = lambda v: jnp.broadcast_to(v[0], v.shape); same = ((first(s[0][0]), *s[0][1:5], *map(first, s[0][5:])), first(s[1])); after = m.step(y, same, now)[0][0]; alone = ((s[0][0][0], *s[0][1:5], *(v[0] for v in s[0][5:])), s[1][0]); plain = m.plain_step(y, alone, now)[0][0]; j = 5 if f == "hidden push" else 0; e = np.asarray(after[j] - (LASTS if j else 1.) * plain[j], float); me, known = np.asarray(now["me"]) > 0, np.asarray(now["known"]) > 0
        want = give[n] * np.abs(np.asarray(plain[0] - alone[0][0], float)) * me if f == "imprecise learning" else give[n] * (~me & known) if f == "imprecise memory" else np.full(4, give[n] * np.sqrt(1 - LASTS ** 2)); copies(m); tell(np.abs(e.std(0) - want).max() < .06 * want.max() and np.abs(e.mean(0)).max() < .08 * want.max() and np.abs(e[:, want == 0]).max(initial=0) < 1e-5, f"    the noise has the size that was asked, no lean, and stands only where it should: {np.round(e.std(0), 3)}, asked {np.round(want, 3)}")
    print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "search"
    if what == "check": sys.exit(0 if check() else 1)
    if what not in ("search", "noise"): sys.exit("check, noise, or nothing")
    o = os.path.join(OUT, "noise.txt" if what == "noise" else "forgetting.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    os.makedirs(WORK, exist_ok=True); text = []; say = lambda x="": (text.append(x), print(x, flush=True))
    with mp.get_context("spawn").Pool(S.CORES) as pool: say(f"{'Is there noise in learning or memory, or a ghost?' if what == 'noise' else 'How do people forget what a card brought?'} {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/158_forgetting.py" + (". A TEST ON MADE-UP PEOPLE" if TEST else "") + f"\n{len(S.people()['fold'])} open people\n"); search(pool, say, what == "noise")
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
