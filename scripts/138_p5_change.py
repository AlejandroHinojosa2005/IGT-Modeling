#!/usr/bin/env python3
"""Paper 5, study 2: how much must ONE person change before a game can see it? Simulated players only. Written December 29, 2026, before the run.
(Changed the same evening, before its first run, after an outside review: a reader who does not know the wobble, days that resemble their neighbors, practice, fewer games and schedules, and a curve in place of a pass mark.)

A clinic wants to know whether this patient changed, not only how the patient differs from others. A made-up person plays a game on one or more days. Four weeks later the same person plays it again, on as many
days, with new decks. In between, nothing has changed, or one setting has changed by a known amount. The reader sees only the choices and must say: changed or not, and which setting.
The answer    MDC80, the minimum detectable change: how many units must a setting move in one person to be caught in 80% of the cases? For every game, schedule and setting. One unit = one standard deviation of the
              differences between people. Beside it stands how much one unit changes the play, because units of badly known settings are not worth the same
The players   five rules that script 78 (the third Carnival) took from fits to 438 real people: NOVA, NOVA + habit, the loss reactor (ORL + alpha), the explorer (VSE) and the forgetter (EEF)
The games     IGT, Soochow, drifting bandit, Tuned Decks, one day of 200 picks before and one after
The days      the IGT and Tuned Decks also as 4 x 50, 8 x 25 and 8 x 100 (days x picks, before and again after). The first two spread the same 200 picks; the last has more picks. The days of a phase follow each other
The wobble    settings also move a little by themselves, as moods and days do. A setting = a lasting part + a mood. The mood of the next day is half that of today (correlation .5), so close days are alike and days
              four weeks apart share only the lasting part: `stable`, the correlation between days that are far apart
The reader    fits all days together and assumes that any two days correlate by one number, its own guess. For every setting: how much better do the choices fit if this one setting may differ between before and after?
              The signed root of twice the gain in log-chance is the score. Changed = the score is beyond a limit
                known     the setting was named before the treatment; search    nobody knows which: the largest score of all settings, and is it the right one?
              Limits      own: 95% of unchanged people of the same world stay within them (a clinic with an untreated group that wobbles like its patients). borrowed: from the main world. book: 1.96, from theory
The worlds    calm        nothing moves but the treated setting; the reader knows it
              main        stable .7, the reader assumes .7
              guess .5, guess .9     the same people, but the reader assumes .5 or .9
              true .5, true .9       people wobble more or less than the reader assumes (.7)
              mixed       every person wobbles in their own way (stable from .5 to .9); the reader assumes .7
              practice    main, and everybody plays the second time a little differently: on average by .3 units in every setting, and each person by .3 units (SD) of their own. The reader takes off the average, as an untreated
                          group allows, but cannot know the person's own part
              stranger    main, but the person follows another rule than the reader thinks (reader: NOVA; players: the other four rules). Limits of NOVA's own players in the main world
A perfect game would show every day's settings without error. Under wobble even that one misses small changes. Its numbers (by arithmetic) stand beside the games
What we decide (rules fixed before the run; the MDC80 itself has no pass mark)
  1  fair      with own limits, 3 to 7% of new unchanged people are called changed (known setting, mean over settings and rules), in every world and design
  2  game      another game is BETTER than the IGT if it finds more changes of 1 unit (main world, known setting, one day of 200 picks), z > 1.645 over people, and also under at least four of the five rules. The game is chosen
               on the first half of the people and judged on the second
  3  days      SPREADING THE PICKS HELPS if 8 x 25 finds more changes of 1 unit than 1 x 200 (main world), z > 1.645, for the IGT and for Tuned Decks
  4  guess     a WRONG GUESS IS HARMLESS if, with own limits, the reader finds at most 5 points fewer changes of 1 unit than with the right guess. Limits TRAVEL if at most 10% of unchanged people are called changed with
               borrowed limits. The BOOK LIMIT WORKS if the same holds for 1.96
  5  stranger  a game is SAFE if at most 10% of unchanged strangers are called changed
Described: practice, mixed people (are the most wobbly third called changed too often?), two settings that change at once, patients needed in each group of a trial
What it cannot show: how much treatments change real people, how large the real wobble and practice are, and boredom. The adaptive game is not in here

  ~/.venvs/datacheck/bin/python scripts/138_p5_change.py quick     # some minutes; a test, saved apart
  ~/.venvs/datacheck/bin/python scripts/138_p5_change.py           # the full run. If it stops, run it again: finished parts are kept
Reads output/carnival3/tuned.json. Needs script 78 (.py and .c). Writes output/p5/change/: summary.txt, power.csv
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, importlib.util, json, math, multiprocessing as mp, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); s_ = importlib.util.spec_from_file_location("carnival3", os.path.join(HERE, "78_carnival3.py")); C = importlib.util.module_from_spec(s_); s_.loader.exec_module(C)
RULES = [2, 3, 4, 5, 6]; NAME = {r: C.SN[r] for r in RULES}; SET = {r: [q[0] for q in C.STYLES[r][2]] for r in RULES}; P = {r: len(SET[r]) for r in RULES}; SIZES = (.5, 1., 1.5, 2., 3., 4.); FULL = (1., 2.); PAIRS = 4; Z95, NOVA, BOOK = 1.645, 2, 1.96
DESIGNS = [(g, 1, 200) for g in ("IGT", "Soochow", "Drifting bandit", "Tuned Decks")] + [(g, d, n) for g in ("IGT", "Tuned Decks") for d, n in ((4, 50), (8, 25), (8, 100))]; AT = {x: i for i, x in enumerate(DESIGNS)}; TUNED = []
ALL = list(range(len(DESIGNS))); FOUR = [AT[(g, d, n)] for g in ("IGT", "Tuned Decks") for d, n in ((1, 200), (8, 25))]; MOOD, GAP, PRACTICE = .5, 28, .3
WORLDS = {"calm": dict(true=1., guess=1., designs=ALL, share=1), "main": dict(true=.7, guess=.7, designs=ALL, share=1), "guess .5": dict(true=.7, guess=.5), "guess .9": dict(true=.7, guess=.9), "true .5": dict(true=.5, guess=.7), "true .9": dict(true=.9, guess=.7),
          "mixed": dict(true=None, guess=.7), "practice": dict(true=.7, guess=.7), "stranger": dict(true=.7, guess=.7, designs=[0, 1, 2, 3], share=1 / 3)}
for w in WORLDS.values(): w.setdefault("designs", FOUR); w.setdefault("share", 2 / 3)

# ------------------------------------------------------------------ playing
def days_of(r, Z, game, picks, rng):
    """Z: the settings of each day (days x settings). A day is one block of picks. Short days of a game with rounds share its rounds: day 1 gets the first ones, and so on."""
    out, at = [], 0
    for z in Z:
        c = C.canon(r, C.natural(r, z[None]))
        if game == "IGT": rounds = [C.decks(C.IGT, picks, rng)]
        else:
            rounds = C.rounds_of(game, rng, TUNED)
            if picks < 200: k = picks // C.RN; rounds = [rounds[(at + i) % C.NR] for i in range(k)]; at += k
        ch, x, reset = [], [], []
        for rd in rounds: a, o, _ = C.play_round(r, c, rd, rng); ch.append(a); x.append(o); reset += [1] + [0] * (rd["n"] - 1)
        out.append((np.concatenate(ch), np.concatenate(x), np.array(reset)))
    return out
def fit_of(r, day, Z): ch, x, reset = day; return C.loglik(r, C.canon(r, C.natural(r, Z)), x, ch, reset, [len(ch)])[0]

# ------------------------------------------------------------------ reading: the most likely settings of every day, all days at once
def slopes(r, day, z, h=.25):
    """Log-chance of one day's choices at the settings z, its slope and its curvature, from differences."""
    p = len(z); I = np.eye(p) * h; a, b = np.triu_indices(p, 1); v = fit_of(r, day, np.concatenate([z[None], z + I, z - I, z + I[a] + I[b], z - I[a] - I[b]])); v0, up, dn = v[0], v[1:p + 1], v[p + 1:2 * p + 1]; pp, mm = v[2 * p + 1:2 * p + 1 + len(a)], v[2 * p + 1 + len(a):]
    H = np.diag((up + dn - 2 * v0) / h ** 2); H[a, b] = H[b, a] = (pp + mm - up[a] - up[b] - dn[a] - dn[b] + 2 * v0) / (2 * h * h); return (up - dn) / (2 * h), H
def climb(r, days, M, off, prior, u, steps=12):
    """u: all unknown numbers. A day's settings are M[day] @ u + off[day]. prior: 1 for a number with a standard normal prior, 0 for the free change. Newton's method; never ends lower than it started."""
    STEP = np.array([1, .5, .2, .05, 0])[:, None]; best = -np.inf
    for _ in range(steps):
        g, H = -prior * u, np.diag(-prior)
        for day, m, o in zip(days, M, off): a, b = slopes(r, day, m @ u + o); g = g + m.T @ a; H = H + m.T @ b @ m
        L, U = np.linalg.eigh(-H); d = U @ ((U.T @ g) / np.maximum(L, .3)); d *= min(1, 2.5 / max(max(np.linalg.norm(m @ d) for m in M), 1e-9)); T = u + STEP * d; w = -.5 * (prior * T ** 2).sum(1) + sum(fit_of(r, day, T @ m.T + o) for day, m, o in zip(days, M, off)); i = w.argmax(); far = max(np.abs(m @ (T[i] - u)).max() for m in M); u, best = T[i], w[i]
        if far < .01: break
    return u, best
def scores(r, A, B, guess, which, shift):
    """For each setting in `which`: the signed root of twice the gain when this setting may differ between before (A) and after (B); the others are left empty. shift: what the reader takes off the days after (average practice)."""
    p, D, days = P[r], len(A) + len(B), A + B; off = np.concatenate([np.zeros((len(A), p)), np.tile(shift, (len(B), 1))]); start = C.W["base"][r][0][:400]; z = start[(sum(fit_of(r, d, start + o) for d, o in zip(days, off)) - .5 * (start ** 2).sum(1)).argmax()]; I = np.eye(p)
    if guess == 1: M = np.tile(I, (D, 1, 1)); u0 = z                                              # every day: the same settings
    else:                                                                                         # the person + the day
        M = np.zeros((D, p, p * (D + 1))); M[:, :, :p] = np.sqrt(guess) * I; u0 = np.zeros(p * (D + 1)); u0[:p] = z / np.sqrt(guess) * .9
        for d in range(D): M[d, :, p * (d + 1):p * (d + 2)] = np.sqrt(1 - guess) * I
    prior = np.ones(len(u0)); u0, v0 = climb(r, days, M, off, prior, u0); na, nb = len(A), len(B); base = -.5 * (u0 ** 2).sum() + sum(fit_of(r, A[d], (M[d] @ u0)[None])[0] for d in range(na)); tries = np.linspace(-4, 4, 17); out = np.full(p, np.nan); prior1 = np.r_[prior, 0]
    for k in which:
        M1 = np.concatenate([M, np.zeros((D, p, 1))], 2); M1[na:, k, -1] = 1; g = base + sum(fit_of(r, B[d], M[na + d] @ u0 + shift + tries[:, None] * I[k]) for d in range(nb)); u, v = climb(r, days, M1, off, prior1, np.r_[u0, tries[g.argmax()]]); out[k] = np.sign(u[-1]) * np.sqrt(max(0., 2 * (v - v0)))
    return out

# ------------------------------------------------------------------ one person
def moods(p, rng):
    """Eight days before and eight days after: a mood that keeps half of itself from one day to the next; four weeks lie between."""
    out = []
    for phase in range(2):
        s = rng.standard_normal(p) if phase == 0 else MOOD ** GAP * s + math.sqrt(1 - MOOD ** (2 * GAP)) * rng.standard_normal(p)
        for d in range(8): out.append(s); s = MOOD * s + math.sqrt(1 - MOOD ** 2) * rng.standard_normal(p)
    return np.array(out)
def average_practice(r): return PRACTICE * np.random.default_rng([138, 77, r]).choice([-1, 1], P[r])
def init(seed, tuned): TUNED.extend(tuned); C.init(seed, 400, 10, tuned)
def person(job):
    """All scores of one person in one design. Columns: kind (0 no change, 1 one setting, 2 two settings), size, setting, second setting, sign, the person's stability; then the score of every setting (empty: not worked out)."""
    world, r, g, i = job; w = WORLDS[world]; game, D, picks = DESIGNS[g]; strange = world == "stranger"; reader = NOVA if strange else r; p, I = P[r], np.eye(P[r]); rng = np.random.default_rng([138, r, i]); z = rng.standard_normal(p); signs = rng.choice([-1, 1], p); mood = moods(p, rng); own = rng.standard_normal(p); stable = w["true"] or rng.uniform(.5, .9)
    pairs = [rng.choice(p, 2, replace=False) for _ in range(PAIRS)]; Z = math.sqrt(stable) * z + math.sqrt(1 - stable) * mood; before, after = Z[:D], Z[8:8 + D]; shift = np.zeros(P[reader])
    if world == "practice": shift = average_practice(r); after = after + shift + PRACTICE * own
    rng = np.random.default_rng([138, r, i, g, list(WORLDS).index(world)]); A = days_of(r, before, game, picks, rng); every = range(P[reader]); play = lambda move, which: scores(reader, A, days_of(r, after + move, game, picks, rng), w["guess"], which, shift); rows = [np.r_[0, 0, -1, -1, 0, stable, play(0 * z, every)]]
    if strange: rows += [np.r_[1, 1, k, -1, signs[k], stable, play(signs[k] * I[k], every)] for k in range(p)]
    else:
        for k in range(p): rows += [np.r_[1, s, k, -1, signs[k], stable, play(s * signs[k] * I[k], every if s in FULL else [k])] for s in SIZES]
        rows += [np.r_[2, 1, a, b, 0, stable, play(signs[a] * I[a] + signs[b] * I[b], every)] for a, b in pairs]
    return job, np.array(rows, np.float32)

# ------------------------------------------------------------------ the run
def people_in(world, n): return max(4, int(round(n * WORLDS[world]["share"])) // 2 * 2)
def run(world, n, cores, out, tuned):
    """Kept in pieces of 20 people, so a stopped run goes on where it was."""
    n = people_in(world, n); todo = [(world, r, g, i) for i in range(n) for g in WORLDS[world]["designs"][::-1] for r in (RULES[1:] if world == "stranger" else RULES)]; tag = world.replace(" ", "_").replace(".", ""); f = lambda q: os.path.join(out, "scores", f"{tag}_{q}.pkl"); os.makedirs(os.path.join(out, "scores"), exist_ok=True); parts = sorted({j[3] // 20 for j in todo}); open_ = [q for q in parts if not os.path.exists(f(q))]; t0 = time.time()
    if open_:
        with mp.get_context("spawn").Pool(cores, init, (138, tuned)) as pool:
            for c, q in enumerate(open_, 1): got = {j[1:]: m for j, m in pool.imap_unordered(person, [j for j in todo if j[3] // 20 == q], 1)}; pickle.dump(got, open(f(q) + ".tmp", "wb")); os.replace(f(q) + ".tmp", f(q)); e = (time.time() - t0) / 60; print(f"  {world}: {c}/{len(open_)} parts ({e:.1f} minutes, about {e / c * (len(open_) - c):.0f} left)", flush=True)
    R = {}; [R.update(pickle.load(open(f(q), "rb"))) for q in parts]; return R
def mdc(share):
    """The size at which 80% are found: on a straight line between the sizes tried. Empty: more than 4 units."""
    x, y = np.r_[0, SIZES], np.maximum.accumulate(np.r_[.05, share]); return np.nan if y[-1] < .8 else float(np.interp(.8, y, x))
def spread(D, stable, mood=MOOD): m = np.arange(D); g = (mood ** np.abs(m[:, None] - m)).mean(); v = stable + (1 - stable) * g; return math.sqrt(max(0., v - stable ** 2 / v))
def perfect(D, stable, size=None, mood=MOOD):
    """A game that shows each day's settings without error, read by somebody who knows the wobble: the share of changes of this size that it finds; or (no size) its MDC80."""
    sd = spread(D, stable, mood); F = lambda x: .5 * (1 + math.erf(x / math.sqrt(2))); return (BOOK + .8416) * sd if size is None else F(size / sd - BOOK) + F(-size / sd - BOOK)
def judge(R, g, r, n, limits=None):
    """half 0: the first half of the people is judged, with limits from the second half. half 1: the other way round. limits: given ones (borrowed, book, strangers), one per half."""
    X = np.stack([R[(r, g, i)] for i in range(n)]); head, X = X[:, :, :6], X[:, :, 6:]; p = X.shape[2]; kind, size, k, k2 = head[0, :, 0], head[0, :, 1], head[0, :, 2].astype(int), head[0, :, 3]; first = np.arange(n) < n // 2; one = np.flatnonzero(kind == 1); two = np.flatnonzero(kind == 2); full = lambda s: one[size[one] == s]; out = []
    for h in (0, 1):
        new, own = first == (h == 0), first != (h == 0); base = np.abs(X[own, 0]); lim = (np.quantile(base, .95, 0), np.quantile(base.max(1), .95)) if limits is None else limits[h]; S = np.abs(X[new]); none = S[:, 0] > lim[0]; res = dict(lim=lim, half=h, false=none.mean(), false_any=(S[:, 0].max(1) > lim[1]).mean(), false_person=none.mean(1), stable=head[new, 0, 5])
        if p == P[r] and len(two):
            hit = np.stack([S[:, j, k[j]] > lim[0][k[j]] for j in one], 1); q = lambda s: hit[:, size[one] == s]; pick = lambda js: S[:, js].argmax(2); caught = lambda js: S[:, js].max(2) > lim[1]; K2 = np.stack([R[(r, g, i)][two][:, 2:4] for i in np.flatnonzero(new)])
            res.update(known=np.stack([q(s).mean(0) for s in SIZES], 1), person=q(1.).mean(1), search=np.array([caught(full(s)).mean() for s in FULL]), named=np.array([(caught(full(s)) & (pick(full(s)) == k[full(s)])).sum() / max(1, caught(full(s)).sum()) for s in FULL]), pair=caught(two).mean(), pair_named=(caught(two) & (pick(two)[..., None] == K2).any(2)).sum() / max(1, caught(two).sum()),
                       d=np.array([(X[new, j, k[j]] * head[new, j, 4]).mean() / max(X[new, 0, k[j]].std(), 1e-6) for j in full(1.)]))
        else: res["search"] = np.array([(S[:, one].max(2) > lim[1]).mean()] * 2)
        out.append(res)
    return out
mean = lambda J, key: np.mean([j[key] for j in J], 0)
def worth(n, seed=5):
    """How much does one unit change the play? The log-chance per pick that is lost when a person's choices are read with one setting moved by one unit."""
    out = {}
    for g in ("IGT", "Tuned Decks"):
        for r in RULES:
            v = np.zeros((n, P[r]))
            for i in range(n): rng = np.random.default_rng([138, seed, r, i]); z = rng.standard_normal(P[r]); s = rng.choice([-1, 1], P[r]); day = days_of(r, z[None], g, 200, rng)[0]; l = fit_of(r, day, np.concatenate([z[None], z + np.diag(s)])); v[i] = (l[0] - l[1:]) / 200
            out[(g, r)] = v.mean(0)
    return out
def main():
    quick = "quick" in sys.argv; out = os.path.join(ROOT, "output", "p5", "change" + ("_quick" if quick else "")); os.makedirs(out, exist_ok=True); cores = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); n = int(os.environ.get("P5_PEOPLE", 12 if quick else 300)); t0 = time.time(); C.build(); w = C.check(7803)
    if max(w) > .01: sys.exit("The checks of script 78 failed. Nothing was run.")
    tuned = [np.array(r) for r in json.load(open(os.path.join(ROOT, "output", "carnival3", "tuned.json")))["rounds"]]; S, rows = [], []; say = lambda s="": (S.append(s), print(s, flush=True)); lab = [f"{g}, {d} x {k}" for g, d, k in DESIGNS]; own_rules = {x: (RULES[1:] if x == "stranger" else RULES) for x in WORLDS}
    R = {x: run(x, n, cores, out, tuned) for x in WORLDS}; N = {x: people_in(x, n) for x in WORLDS}; Q = {x: {g: {r: judge(R[x], g, r, N[x]) for r in RULES} for g in WORLDS[x]["designs"]} for x in WORLDS if x != "stranger"}; init(138, tuned); W1 = worth(60 if quick else 400)
    avg = lambda x, g, key: np.mean([mean(Q[x][g][r], key) for r in RULES], 0); at = SIZES.index(1.); found = lambda x, g: np.mean([mean(Q[x][g][r], "known").mean(0) for r in RULES], 0); allmdc = lambda x, g: np.array([mdc(v) for r in RULES for v in mean(Q[x][g][r], "known")]); mid = lambda v: (lambda m: "more than 4" if m > 4 else f"{m:.1f}")(np.median(np.where(np.isnan(v), 9, v)))
    say(f"Paper 5: how much must one person change before a game can see it? {'A QUICK TEST, ignore the numbers. ' if quick else ''}{time.strftime('%Y-%m-%d %H:%M')}. Simulated players only"); say(f"People for each of five rules: " + ", ".join(f"{x} {N[x]}" for x in WORLDS)); say("Schedules: days x picks before, and as many after. One unit = one standard deviation of the differences between people. Limits come from one half of the people, results from the other half, both ways")
    def head(): say(f"  {'':24s}{'MDC80, middle':>15s}{'settings with':>15s}   {'found, setting known (units)':s}\n  {'':24s}{'of all settings':>15s}{'MDC80 up to 4':>15s}" + "".join(f"{s:>7g}" for s in SIZES) + f"{'unchanged':>12s}{'| not known: 1':>16s}{'right one':>10s}{'2':>6s}{'right one':>10s}{'two change':>12s}{'one of them':>12s}")
    def line(x, g, name=None): v, a, b = allmdc(x, g), avg(x, g, "search"), avg(x, g, "named"); say(f"  {name or lab[g]:24s}{mid(v):>15s}{np.mean(~np.isnan(v)):>15.0%}" + "".join(f"{y:>7.0%}" for y in found(x, g)) + f"{avg(x, g, 'false'):>12.1%}{a[0]:>16.0%}{b[0]:>10.0%}{a[1]:>6.0%}{b[1]:>10.0%}{avg(x, g, 'pair'):>12.0%}{avg(x, g, 'pair_named'):>12.0%}")
    order = [AT[x] for x in (("IGT", 1, 200), ("Soochow", 1, 200), ("Drifting bandit", 1, 200), ("Tuned Decks", 1, 200), ("IGT", 4, 50), ("IGT", 8, 25), ("IGT", 8, 100), ("Tuned Decks", 4, 50), ("Tuned Decks", 8, 25), ("Tuned Decks", 8, 100))]
    for t, x in enumerate(("main", "calm"), 1):
        say(f"\n{t}. {'MAIN WORLD: people wobble (days that are far apart correlate .7), the reader assumes .7' if x == 'main' else 'CALM: nothing moves but the treated setting'}"); head(); [line(x, g) for g in order]
        if x == "main": [say(f"  {f'a perfect game, {d} day' + ('s' if d > 1 else ''):24s}{perfect(d, .7):>15.1f}{'':>15s}" + "".join(f"{perfect(d, .7, s):>7.0%}" for s in SIZES) + f"        5.0%   (MDC80 {perfect(d, .7, mood=0.):.1f} if the days lie so far apart that moods are forgotten)") for d in (1, 4, 8)]
    say("\n3. WHAT IF THE READER IS WRONG ABOUT THE WOBBLE, IF PEOPLE DIFFER IN IT, OR IF THEY LEARN THE GAME? (own limits)"); head()
    for g in FOUR: [line(x, g, f"{DESIGNS[g][0].split()[0]} {DESIGNS[g][1]}x{DESIGNS[g][2]}, {x}") for x in ("main", "guess .5", "guess .9", "true .5", "true .9", "mixed", "practice")]
    lim_main = lambda g, r: {j["half"]: j["lim"] for j in Q["main"][g][r]}; book = lambda r: {h: (np.full(P[r], BOOK), 9.) for h in (0, 1)}; say("\n4. UNCHANGED PEOPLE CALLED CHANGED (known setting), by where the limit comes from"); say(f"  {'':34s}{'own group':>12s}{'borrowed from main':>20s}{'book, 1.96':>12s}"); bor, bk = {}, {}
    for g in FOUR:
        for x in ("main", "guess .5", "guess .9", "true .5", "true .9", "mixed", "practice"):
            same = WORLDS[x]["guess"] == .7; bor[(x, g)] = np.mean([mean(judge(R[x], g, r, N[x], lim_main(g, r)), "false") for r in RULES]) if same else np.nan; bk[(x, g)] = np.mean([mean(judge(R[x], g, r, N[x], book(r)), "false") for r in RULES]); say(f"  {lab[g] + ', ' + x:34s}{avg(x, g, 'false'):>12.1%}{(f'{bor[(x, g)]:.1%}' if same else '-'):>20s}{bk[(x, g)]:>12.1%}")
    tri = lambda g: [np.concatenate([np.concatenate([j["false_person"][m(j["stable"])] for j in Q["mixed"][g][r]]) for r in RULES]).mean() for m in (lambda s: s < .633, lambda s: s > .767)]; say("  mixed people, own limits: called changed, the most wobbly third and the calmest third: " + "; ".join(f"{lab[g]} {tri(g)[0]:.1%} and {tri(g)[1]:.1%}" for g in FOUR))
    say("\n5. DECISIONS"); fair = [avg(x, g, "false") for x in Q for g in Q[x]]; say(f"  rule 1, FAIR: {'YES' if .03 <= min(fair) and max(fair) <= .07 else 'NO'} (own limits: {min(fair):.1%} to {max(fair):.1%}; must be 3 to 7%)")
    def against(xa, a, xb, b, h=None):
        """How many more changes of 1 unit are found in world xa, design a, than in world xb, design b (the same people)? h: judge only that half of the people."""
        m = min(N[xa], N[xb]); D = {}
        for r in RULES:
            if N[xa] == N[xb]: D[r] = np.concatenate([p["person"] - q["person"] for p, q in zip(Q[xa][a][r], Q[xb][b][r]) if h is None or p["half"] == h])
            else: D[r] = np.concatenate([p["person"] - q["person"] for p, q in zip(judge(R[xa], a, r, m), judge(R[xb], b, r, m)) if h is None or p["half"] == h])
        al = np.concatenate(list(D.values())); return al.mean(), al.mean() / (al.std(ddof=1) / np.sqrt(len(al))), sum(d.mean() > 0 for d in D.values())
    first = {g: np.mean([next(j["person"] for j in Q["main"][g][r] if j["half"] == 0).mean() for r in RULES]) for g in (1, 2, 3)}; b = max(first, key=first.get); m, z, k = against("main", b, "main", 0, 1); say(f"  rule 2, GAME: {lab[b]} finds {m:+.1%} more changes of 1 unit than the IGT, z = {z:.1f}, more under {k} of 5 rules -> {'BETTER THAN THE IGT' if z > Z95 and k >= 4 else 'NOT SHOWN TO BE BETTER'}. (calm, described: {(lambda t: f'{t[0]:+.1%}, z = {t[1]:.1f}')(against('calm', b, 'calm', 0, 1))})")
    more = {t: against("main", AT[(t, 8, 25)], "main", AT[(t, 1, 200)]) for t in ("IGT", "Tuned Decks")}; say("  rule 3, DAYS: 8 x 25 against 1 x 200: " + "; ".join(f"{t} {m:+.1%} (z = {z:.1f})" for t, (m, z, _) in more.items()) + f" -> {'SPREADING THE PICKS HELPS' if all(z > Z95 for _, z, _ in more.values()) else 'NOT SHOWN THAT SPREADING HELPS'}")
    cost = {(x, g): against(x, g, "main", g)[0] for x in ("guess .5", "guess .9") for g in FOUR}; low = min(cost, key=cost.get); say(f"  rule 4, GUESS: with own limits a wrong guess finds at worst {cost[low]:+.1%} changes of 1 unit ({low[0]}, {lab[low[1]]}) -> {'A WRONG GUESS IS HARMLESS' if cost[low] >= -.05 else 'A WRONG GUESS COSTS TOO MUCH'}")
    wb = {q: v for q, v in bor.items() if q[0] in ("true .5", "true .9", "mixed")}; hi = max(wb, key=wb.get); hk = max(bk, key=bk.get); say(f"  borrowed limits: at most {wb[hi]:.1%} of unchanged people called changed ({hi[0]}, {lab[hi[1]]}) -> LIMITS {'TRAVEL' if wb[hi] <= .1 else 'DO NOT TRAVEL'}; the book limit: at most {bk[hk]:.1%} ({hk[0]}, {lab[hk[1]]}) -> {'THE BOOK LIMIT WORKS' if bk[hk] <= .1 else 'THE BOOK LIMIT DOES NOT WORK'}")
    say("  rule 5, STRANGERS: people who follow another rule than the reader thinks")
    for g in range(4): q = {r: judge(R["stranger"], g, r, N["stranger"], lim_main(g, NOVA)) for r in RULES[1:]}; f, a, h = ([np.mean([np.mean(j[key]) for j in q[r]]) for r in RULES[1:]] for key in ("false", "false_any", "search")); say(f"  {lab[g]:24s}unchanged, called changed: {np.mean(f):.1%} (known setting; worst rule {max(f):.1%}), {np.mean(a):.1%} (search; worst {max(a):.1%}) -> {'SAFE' if max(f) <= .10 else 'NOT SAFE'}; a change of 1 unit found by search: {np.mean(h):.0%}")
    short = lambda g: DESIGNS[g][0].split()[0][:8] + f" {DESIGNS[g][1]}x{DESIGNS[g][2]}"; cell = lambda y: "-" if np.isnan(y) else f"{y:.1f}"
    for t, x in ((6, "main"), (7, "calm")):
        say(f"\n{t}. MDC80 OF EVERY SETTING, in units ({x}; - means more than 4). Last two columns: how much one unit changes the play (log-chance lost per pick, x 1000) in the IGT and in Tuned Decks\n  {'':24s}" + "".join(f"{short(g):>16s}" for g in order) + f"{'IGT':>9s}{'Tuned':>8s}")
        for r in RULES:
            for a, name in enumerate(SET[r]): say(f"  {NAME[r] + ': ' + name:24s}" + "".join(f"{cell(mdc(mean(Q[x][g][r], 'known')[a])):>16s}" for g in order) + f"{1000 * W1[('IGT', r)][a]:>9.0f}{1000 * W1[('Tuned Decks', r)][a]:>8.0f}")
    for x in Q:
        for g in Q[x]:
            for r in RULES: v, d = mean(Q[x][g][r], "known"), mean(Q[x][g][r], "d"); rows += [dict(world=x, game=DESIGNS[g][0], days=DESIGNS[g][1], picks=DESIGNS[g][2], rule=NAME[r], setting=name, **{f"found_{s:g}": round(float(v[a][i]), 4) for i, s in enumerate(SIZES)}, mdc80=mdc(v[a]), patients_half_unit=round(float(2 * ((Z95 + .8416) / max(d[a] / 2, 1e-3)) ** 2), 1)) for a, name in enumerate(SET[r])]
    say("\n8. PATIENTS NEEDED IN EACH GROUP OF A TRIAL to see that a treatment moves a known setting by half a unit in everybody (80% power, one-sided 5%, against an untreated group). Middle over all settings, and the worst quarter")
    for g in order: v = {x: [q["patients_half_unit"] for q in rows if q["world"] == x and (q["game"], q["days"], q["picks"]) == DESIGNS[g]] for x in ("main", "calm")}; say(f"  {lab[g]:24s}" + "".join(f"   {x} {np.median(v[x]):>6.0f} {np.quantile(v[x], .75):>7.0f}" for x in v))
    say("\nSimulated players only. This says what a game could see if people followed these rules, not that treatments change people this much."); say(f"{(time.time() - t0) / 60:.0f} minutes.")
    with open(os.path.join(out, "power.csv"), "w", newline="") as h: w_ = csv.DictWriter(h, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(S) + "\n"); print(f"-> {os.path.relpath(out, ROOT)}/summary.txt")
if __name__ == "__main__": main()
