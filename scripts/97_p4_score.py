#!/usr/bin/env python3
"""Paper 4: the registered scoring. Written December 27, 2026, before the registration and before any test person was read.

The order is fixed, and every step runs once: its result file is never overwritten.
  before the registration
    rehearse     everything below on made-up people, networks included. No person's data. Also: do the tests give a false alarm about 5% of the time?
    train        the network of all tasks without the loss tasks (needed for H4); training and validation people only
    settings     writes output/p4/registered.json: the prices, the models and the rules that are scored, taken from the exploration (script 95) by the plan's rules. Paste it into the form
    validation   H1, H2 and H6 with the validation people in the place of the test people: does the script run on the real files? Nothing new is seen
  after the registration (each needs --registered and the address of the registration)
    1 test       the test people of the six training tasks: H1a, H1b, H2, H6
    2 igt        the disclosed IGT samples: H3, H4. Needs data-raw/p4_igt.csv from script 97b. (The check task, Dubois & Hauser, comes between the two; it is described, not tested)
What is scored
  networks       the frozen networks of the exploration: three starts at the chosen price. The loss of a choice is the average over the three starts
  other models   the start that was best on validation people
  z              paired over people: sum of the differences / (their standard deviation x square root of the number of people)
  H1a            one network for all tasks against each task's own: own minus all, in nats per choice; the lower end of the one-sided 95% interval (people resampled 10,000 times) must be
                 above -0.01 in every task
  H1b            the network for all tasks against the task's standard model: z > 1.645
  H2             first free choice of a Horizon game, both options seen twice: the chance that the network gives to the option with the lower average, 6 choices left minus 1: z > 1.645
  H3a, b, c      IGT, choices 2 to 100, each predicted from the earlier ones; both samples together (600 people), each sample described. a: better than win-stay/lose-shift, z > 1.645.
                 b: worse than NOVA, z < -1.645. c: NOVA's lead per choice is larger when a person stays on a deck after a net loss than on the other choices, z > 1.645
  H4             on the choice after a net loss, the network trained with the loss tasks beats the one trained without them, z > 1.645
  H6             a: the rule keeps at least 98% of what the best model predicts above chance (lower end of the one-sided 95% interval). b: none of the three rivals of script 90 wins
  The IGT's outcomes are divided by one number, their root mean square in the two samples (wins and losses apart, as shown)

  ~/.venvs/p4/bin/python scripts/97_p4_score.py rehearse
Writes output/p4/score/. Needs scripts 80, 86, 90, 91, 93, 94, 95 and the exploration's weights.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import csv, importlib.util, json, multiprocessing as mp, pickle, re, shutil, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
E = load("p4explore", "95_p4_explore.py"); M, H, N = E.M, E.H, E.N; R = load("p4rivals", "90_p4_rivals.py"); Z95, MARGIN, KEEP = 1.645, .01, .98; TASKS, LOSS_TASKS = E.TASKS, ("fan", "four-losses"); weights = lambda out, *a: os.path.join(out, "weights", f"{a[0]}_{a[1]}_{a[2]}_{a[3]}".replace(" ", "-").replace("'", "") + ".pkl"); get = lambda f: pickle.load(open(f, "rb"))

# ------------------------------------------------------------------ the statistics
def z_of(x): x = np.asarray(x, float); return x.sum() / (x.std(ddof=1) * np.sqrt(len(x)))
def lower(num, den, q=.05, draws=10000, seed=97): r = np.random.default_rng(seed).integers(0, len(num), (draws, len(num))); return float(np.quantile(num[r].sum(1) / den[r].sum(1), q))
def per(l, d): return M.per_person(l, d)
def h1a(own, all_, d): n = per(d["score"], d); x = per(own, d) - per(all_, d); return x.sum() / n.sum(), lower(x, n)
def beats(worse, better, d): return z_of(per(worse, d) - per(better, d))
def keeps(model, best, d): c = per(d["score"], d) * np.log(d["n_options"]); a, b = c - per(model, d), c - per(best, d); return a.sum() / b.sum(), lower(a, b)
def horizon_games(d): ch = d["choice"][:, :4]; mean = np.stack([(d["gain"][:, :4] * (ch == k)).sum(1) / np.maximum((ch == k).sum(1), 1) for k in (0, 1)], 1); return ((ch == 0).sum(1) == 2) & (mean[:, 0] != mean[:, 1]), d["screen"][:, 4, 1] > .5, mean[:, 1] < mean[:, 0]
def h2(p1, d):
    """p1: the network's chance of option 1 at the first free choice. For each person: chance of the lower option, long games minus short ones."""
    ok, long_, worse1 = horizon_games(d); q = np.where(worse1, p1, 1 - p1); n = d["person"].max() + 1; avg = lambda w: np.bincount(d["person"][w], q[w], n) / np.maximum(np.bincount(d["person"][w], minlength=n), 1); has = (np.bincount(d["person"][ok & long_], minlength=n) > 0) & (np.bincount(d["person"][ok & ~long_], minlength=n) > 0); a, b = avg(ok & ~long_)[has], avg(ok & long_)[has]; return a.mean(), b.mean(), z_of(b - a)
def h3(net, wsls, nova, stay_after_loss):
    """Log-probabilities, people x 99 choices."""
    gap = nova - net; w = stay_after_loss; k, m = w.sum(1), (~w).sum(1); has = (k > 0) & (m > 0); c = (gap * w).sum(1)[has] / k[has] - (gap * ~w).sum(1)[has] / m[has]; return z_of((net - wsls).sum(1)), z_of((net - nova).sum(1)), z_of(c), c.mean(), int(has.sum())
def h4(with_, without, after_loss): x = ((with_ - without) * after_loss).sum(1)[after_loss.any(1)]; return z_of(x), x.sum() / after_loss.sum()

# ------------------------------------------------------------------ the models that are scored
def networks(out, who, price): return [get(weights(out, who, "network", price, s))["p"] for s in E.STARTS if os.path.exists(weights(out, who, "network", price, s))]
def net_loss(ps, d): return np.mean([E.net_losses(p, d)[0] for p in ps], 0).astype(float)
def best_start(out, t, kind, x): q = [get(weights(out, t, kind, x, s)) for s in E.STARTS if os.path.exists(weights(out, t, kind, x, s))]; return min(q, key=lambda r: r["of"][t]["L"].sum())["p"]
def settings(out, data):
    """By the plan's rules, from the exploration: the largest price that keeps 98% of the best price, averaged over tasks and starts; for the network without losses over its own tasks."""
    B = E.BETAS; ch = {t: np.log(data[t][1]["n_options"]) * data[t][1]["score"].sum() for t in TASKS}
    def price(who, tasks):
        g = {}
        for b in B:
            q = [get(weights(out, w, "network", b, s))["of"] for w in ([who] if who != "own" else tasks) for s in E.STARTS if os.path.exists(weights(out, w, "network", b, s))]
            if q: g[b] = {t: np.mean([ch[t] - r[t]["L"].sum() for r in q if t in r]) for t in tasks}
        top = {t: max(v[t] for v in g.values()) for t in tasks}; share = {b: float(np.mean([v[t] / top[t] for t in tasks])) for b, v in g.items()}; return max([b for b in share if share[b] >= KEEP * max(share.values())] or [min(share)]), share
    quiet = tuple(t for t in TASKS if t not in LOSS_TASKS); S = dict(written=time.strftime("%Y-%m-%d %H:%M")); S["price of each task's own network"], S["shares, own"] = price("own", TASKS); S["price of the network of all tasks"], S["shares, all"] = price("together", TASKS)
    if any(os.path.exists(weights(out, "quiet", "network", b, s)) for b in B for s in E.STARTS): S["price of the network without the loss tasks"], S["shares, without"] = price("quiet", quiet)
    S["standard model"] = {t: H.OF[t][-1] + ", six kinds" for t in TASKS}; S["rule for H6"] = {t: "four copies" for t in TASKS}; S["smallest rule found (described)"] = {}
    for t in TASKS:
        f = os.path.join(out, "weights", f"{t}_rule.pkl")
        if os.path.exists(f): r = get(f); S["smallest rule found (described)"][t] = f"{r['copies']} copies + " + (", ".join(r["parts"]) or "nothing")
    S["explored with scripts"] = open(os.path.join(out, "scripts.txt")).read().strip() if os.path.exists(os.path.join(out, "scripts.txt")) else ""; return S
def quiet_job(a):
    price, start, steps, out = a; f = weights(out, "quiet", "network", price, start); t0 = time.time()
    if os.path.exists(f): return a, 0.
    own = [t for t in TASKS if t not in LOSS_TASKS]; p, _ = N.train([E.slim(E.F[t][0]) for t in own], [E.slim(E.F[t][1]) for t in own], price, seed=start, steps=2 * steps, warmup=steps // 4, every=steps); pickle.dump(dict(p=E.host(p), of={t: dict(L=E.net_losses(p, E.F[t][1])[0]) for t in own}), open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); return a, (time.time() - t0) / 60
def train(out, data, B, st, steps):
    jobs = [(b, s, steps, out) for s in st for b in B]
    with mp.get_context("spawn").Pool(min(len(jobs), max(2, (os.cpu_count() or 2) - 2)), initializer=E.ready, initargs=(data,)) as P:
        for i, (a, m) in enumerate(P.imap_unordered(quiet_job, jobs), 1): print(f"  {i}/{len(jobs)} without the loss tasks, price {a[0]:g}, start {a[1]}: {m:.1f} minutes", flush=True)

# ------------------------------------------------------------------ step 1: people of the training tasks
def rival_job(a): t, steps, seeds = a; tr, va, te = E.F[t]; keep = lambda d: {k: v for k, v in d.items() if k != "screen"}; out, _ = R.contest(keep(tr), keep(va), keep(te), steps, seeds); return t, out
def step_people(S, out, data, test, say, steps=2000, seeds=3):
    """data: {task: (train, validation)}; test: {task: people to score}. Returns the verdicts."""
    ok = {}; all_ = networks(out, "together", S["price of the network of all tasks"]); own = {t: networks(out, t, S["price of each task's own network"]) for t in TASKS}; L = {}
    for t in TASKS:
        d = test[t]; std = S["standard model"][t]; L[t] = dict(all=net_loss(all_, d), own=net_loss(own[t], d), std=M.losses(H.MODELS[std][0], best_start(out, t, "standard", std), d), copies=M.losses(M.trace_run, best_start(out, t, "copies", 4), d)); L[t]["ceiling"] = min((M.losses(M.gru_run, best_start(out, t, "ceiling", h), d) for h in (16, 64)), key=lambda l: l.sum())
        f = os.path.join(out, "weights", f"{t}_rule.pkl"); L[t]["smallest"] = M.losses(E.run, get(f)["rule"], d) if os.path.exists(f) else None
    say(f"{'task':13s}{'people':>8s}{'choices':>9s}   loss per choice: one network for all, the task's own, standard model, four copies, ceiling"); [say(f"{t:13s}{test[t]['person'].max() + 1:8d}{int(test[t]['score'].sum()):9d}   " + ", ".join(f"{L[t][k].sum() / test[t]['score'].sum():.4f}" for k in ("all", "own", "std", "copies", "ceiling"))) for t in TASKS]
    say(f"\nH1a. One network for all tasks loses less than {MARGIN} nats per choice against each task's own network"); r = []
    for t in TASKS: m, lo = h1a(L[t]["own"], L[t]["all"], test[t]); r.append(lo > -MARGIN); say(f"  {t:13s}{m:+.4f}, lower limit {lo:+.4f}: {'yes' if r[-1] else 'no'}")
    ok["H1a"] = all(r); say(f"  H1a {'holds' if ok['H1a'] else 'does not hold'} (it must hold in every task)\n\nH1b. The network of all tasks beats the standard model"); r = []
    for t in TASKS: z = beats(L[t]["std"], L[t]["all"], test[t]); r.append(z > Z95); say(f"  {t:13s}z = {z:.2f} against {S['standard model'][t]}: {'yes' if r[-1] else 'no'}")
    ok["H1b"] = all(r); say(f"  H1b holds in {sum(r)} of {len(r)} tasks\n\nH2. Told that more choices are left, the network chooses more freely"); d = test["horizon"]; p1 = np.mean([E.probs("network", p, d)[:, 4] for p in all_], 0); a, b, z = h2(p1, d); ok["H2"] = z > Z95; a2, b2, z2 = h2((d["choice"][:, 4] == 1) * 1., d); say(f"  chance of the option with the lower average: {a:.1%} with 1 choice left, {b:.1%} with 6; z = {z:.2f}: {'yes' if ok['H2'] else 'no'}. The people themselves: {a2:.1%} and {b2:.1%}, z = {z2:.2f}")
    say("\nH6. One rule: four copies"); E.F.update({t: (*data[t], test[t]) for t in TASKS}); W = {}
    with mp.get_context("spawn").Pool(min(len(TASKS), max(2, (os.cpu_count() or 2) - 2)), initializer=E.ready, initargs=({t: (*data[t], test[t]) for t in TASKS},)) as P: W = dict(P.imap_unordered(rival_job, [(t, steps, seeds) for t in TASKS]))
    ra, rb = [], []
    for t in TASKS:
        d = test[t]; best = min((l for l in L[t].values() if l is not None), key=lambda l: l.sum()); s, lo = keeps(L[t]["copies"], best, d); ra.append(lo >= KEEP); ch = np.log(d["n_options"]) * d["score"].sum(); z, g, win = R.judge(W[t], ch, best.sum(), d); rb.append(not any(win.values())); more = "" if L[t]["smallest"] is None else f"; the smallest rule of the exploration keeps {keeps(L[t]['smallest'], best, d)[0]:.1%}"
        say(f"  {t:13s}a: keeps {s:.1%}, lower limit {lo:.1%}: {'yes' if ra[-1] else 'no'}; b: " + ", ".join(f"{q} z {z[q]:.1f}, {100 * g[q]:+.2f}%{' WINS' if win[q] else ''}" for q in R.RIVALS) + f": {'no rival wins' if rb[-1] else 'a rival wins'}{more}")
    ok["H6a"], ok["H6b"] = all(ra), all(rb); say(f"  H6a holds in {sum(ra)} of {len(ra)} tasks, H6b in {sum(rb)}"); return ok

# ------------------------------------------------------------------ step 2: the IGT
def igt_people(path):
    """data-raw/p4_igt.csv (script 97b): sample, subj, trial, choice (1 to 4), win, loss, lp_nova, lp_wsls."""
    X = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f): X.setdefault((r["sample"], int(r["subj"])), []).append([int(r["trial"])] + [float(r[k]) if r[k] not in ("NA", "") else np.nan for k in ("choice", "win", "loss", "lp_nova", "lp_wsls")])
    ids = sorted(X); A = np.array([sorted(X[i]) for i in ids]); assert A.shape[1:] == (100, 6) and (A[..., 0] == np.arange(1, 101)).all() and not np.isnan(A[:, 1:]).any(); return np.array([i[0] for i in ids]), A[..., 1].astype(int) - 1, np.abs(A[..., 2]), np.abs(A[..., 3]), A[:, 1:, 4], A[:, 1:, 5]
def step_igt(S, out, igt, say):
    sample, ch, win, loss, nova, wsls = igt; n, T = ch.shape; s = np.sqrt((win ** 2 + loss ** 2).mean()); f = lambda v: np.asarray(v, np.float32); one = np.ones((n, T)); reset = 0 * one; reset[:, 0] = 1; d = dict(choice=ch.astype(np.int32), gain=f(win / s), loss=f(loss / s), left=f(0 * one), reset=f(reset), score=f(one), seen=f(one), n_options=4, batch=64, person=np.arange(n))
    net = -net_loss(networks(out, "together", S["price of the network of all tasks"]), d)[:, 1:]; quiet = -net_loss(networks(out, "quiet", S["price of the network without the loss tasks"]), d)[:, 1:]; lost = (win - loss)[:, :-1] < 0; stay = ch[:, 1:] == ch[:, :-1]; ok = {}
    say(f"{n} people, choices 2 to {T}; outcomes divided by {s:.1f}. Log-probability per choice: network of all tasks {net.mean():.4f}, without the loss tasks {quiet.mean():.4f}, NOVA {nova.mean():.4f}, win-stay/lose-shift {wsls.mean():.4f}, chance {-np.log(4):.4f}\n")
    for k in ["both samples"] + sorted(set(sample)):
        w = np.ones(n, bool) if k == "both samples" else sample == k; a, b, c, mc, m = h3(net[w], wsls[w], nova[w], (lost & stay)[w]); z4, g4 = h4(net[w], quiet[w], lost[w])
        if k == "both samples": ok = {"H3a": a > Z95, "H3b": b < -Z95, "H3c": c > Z95, "H4": z4 > Z95}
        say(f"{k} ({w.sum()} people){'' if k == 'both samples' else ', described'}\n  H3a, better than win-stay/lose-shift: z = {a:.2f}\n  H3b, worse than NOVA: z = {b:.2f}\n  H3c, NOVA's lead is larger on staying after a loss: {mc:+.4f} per choice, z = {c:.2f} ({m} people)\n  H4, the loss tasks help after a loss: {g4:+.4f} per choice, z = {z4:.2f}")
    say("\nThe registered tests (both samples): " + ", ".join(f"{k} {'holds' if v else 'does not hold'}" for k, v in ok.items())); return ok

# ------------------------------------------------------------------ the rehearsal on made-up people
def rehearse():
    out = os.path.join(ROOT, "output", "p4", "score", "rehearsal"); shutil.rmtree(out, ignore_errors=True); os.makedirs(os.path.join(out, "weights")); t0 = time.time(); S_ = []; say = lambda s="": (S_.append(s), print(s, flush=True)); good = True
    def check(name, ok, detail): nonlocal good; good &= bool(ok); say(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    say(f"Paper 4: rehearsal of the registered scoring on made-up people, {time.strftime('%Y-%m-%d %H:%M')}. No person's data."); say("\nThe statistics"); rng = np.random.default_rng(97); n = 60; d = dict(person=np.repeat(np.arange(n), 5), score=np.ones((n * 5, 10)), n_options=2); skill = lambda: rng.normal(0, .02, (n, 1, 1)); lay = lambda p, sd=.3: (p + rng.normal(.5, sd, (n, 5, 10))).reshape(-1, 10)
    fa = np.mean([beats(lay(0), lay(skill()), d) > Z95 for _ in range(2000)]); check("z gives a false alarm about 5% of the time when nothing differs", .03 < fa < .075, f"{fa:.1%} of 2,000"); fa = np.mean([lower(x := rng.normal(-.01, .02, 60) * 50, np.full(60, 50.), draws=1000, seed=i) > -.01 for i in range(1000)]); check("H1a gives a false alarm about 5% of the time when the loss is exactly the margin", .03 < fa < .08, f"{fa:.1%} of 1,000")
    pw = np.mean([beats(lay(.03), lay(skill()), d) > Z95 for _ in range(500)]); check("z sees a real difference", pw > .8, f"{pw:.0%} of 500")
    say("\nThe networks and models, few steps, on made-up people of every task"); mk = lambda t, n_, r: H.made_up(t, n_, np.random.default_rng([97, r, len(t)]), True)[0]; data = {t: (mk(t, 24, 0), mk(t, 12, 1)) for t in TASKS}; test = {t: mk(t, 24, 2) for t in TASKS}; B, st, steps = [1e-3, 1e-2], [0], 150
    jobs = [("together", "network", b, 0, steps, out) for b in B] + [(t, "network", b, 0, steps, out) for t in TASKS for b in B] + [(t, "ceiling", h, 0, steps, out) for t in TASKS for h in (16, 64)] + [(t, "standard", H.OF[t][-1] + ", six kinds", 0, 600, out) for t in TASKS] + [(t, "copies", 4, 0, 600, out) for t in TASKS]
    with mp.get_context("spawn").Pool(min(len(jobs), max(2, (os.cpu_count() or 2) - 2)), initializer=E.ready, initargs=(data,)) as P: list(P.imap_unordered(E.long_fit, jobs))
    train(out, data, B, st, steps); S = settings(out, data); say("  the settings: " + json.dumps({k: v for k, v in S.items() if k.startswith("price")})); say("\nStep 1, the people of the training tasks\n"); ok1 = step_people(S, out, data, test, say, 300, 1); say("\nStep 2, the IGT\n")
    n, T = 120, 100; r = np.random.default_rng(5); ch = np.zeros((n, T), int); win, loss = np.zeros((n, T)), np.zeros((n, T)); nova, wsls = np.zeros((n, T)), np.zeros((n, T)); Q = np.zeros((n, 4)); a = np.arange(n)
    for t in range(T):          # players with a value and a pull to stay; "NOVA" is their own rule here, win-stay/lose-shift a crude one
        z = 2 * Q + (0 if t == 0 else 1.2 * (np.arange(4) == ch[:, t - 1:t])); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > r.random((n, 1))).argmax(1), 3); w = np.where(j < 2, 100., 50.); l = np.where(j == 0, 250. * (r.random(n) < .5), np.where(j == 1, 1250. * (r.random(n) < .1), np.where(j == 2, 50. * (r.random(n) < .5), 250. * (r.random(n) < .1)))); nova[:, t] = np.log(p[a, j]); s_ = np.where(ch[:, t - 1] == j, .6, .4 / 3) if t else np.full(n, .25); wsls[:, t] = np.log(s_); ch[:, t], win[:, t], loss[:, t] = j, w, l; Q[a, j] += .3 * ((w - l) / 200 - Q[a, j])
    ok2 = step_igt(S, out, (np.array(["one"] * 60 + ["two"] * 60), ch, win, loss, nova[:, 1:], wsls[:, 1:]), say); say(""); check("every hypothesis gets an answer", set(ok1) | set(ok2) == {"H1a", "H1b", "H2", "H6a", "H6b", "H3a", "H3b", "H3c", "H4"}, ", ".join(sorted(set(ok1) | set(ok2)))); check("the made-up IGT players' own rule beats the network", ok2["H3b"], "H3b holds, as it must here")
    fake = np.random.default_rng(1).normal(size=(200, 99)) * .1; w = np.random.default_rng(2).random((200, 99)) < .15; z = h3(fake - .05 * w + np.random.default_rng(3).normal(0, .05, (200, 99)), fake - 1, fake, w)[2]; check("H3c sees a lead that is only on staying after a loss", z > 5, f"z = {z:.1f}"); say(f"\n{(time.time() - t0) / 60:.0f} minutes. " + ("THE REHEARSAL PASSED. The answers above are about made-up people with badly trained networks; they mean nothing" if good else "THE REHEARSAL FAILED")); return S_, good

def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; base = os.path.join(ROOT, "output", "p4"); out, res = os.path.join(base, "explore"), os.path.join(base, "score"); os.makedirs(res, exist_ok=True); setf = os.path.join(base, "registered.json"); S_ = []; say = lambda s="": (S_.append(s), print(s, flush=True))
    if what == "rehearse": s, ok = rehearse(); open(os.path.join(res, "rehearsal.txt"), "w").write("\n".join(s) + "\n"); sys.exit(not ok)
    if what not in ("train", "settings", "validation", "test", "igt"): sys.exit("Say rehearse, train, settings, validation, test or igt.")
    url = next((a for a in sys.argv[2:] if re.search(r"osf\.io/[a-z0-9]{5}", a.lower())), None)
    if what in ("test", "igt"):
        if "--registered" not in sys.argv or not url: sys.exit("Test people and the IGT are read only after the registration: add --registered https://osf.io/XXXXX")
        f = os.path.join(res, {"test": "1_test_people.txt", "igt": "2_igt.txt"}[what])
        if os.path.exists(f): sys.exit(f"{os.path.relpath(f, ROOT)} exists. Every step is scored once.")
        if what == "igt" and not os.path.exists(os.path.join(res, "1_test_people.txt")): sys.exit("The test people come first.")
    T = load("p4tasks", "93_p4_tasks.py"); data = {t: (T.load(t, "train"), T.load(t, "validation")) for t in TASKS} if what != "igt" else None
    if what == "train": train(out, data, E.BETAS, E.STARTS, E.STEPS); return
    if what == "settings":
        S = settings(out, data)
        if "price of the network without the loss tasks" not in S: sys.exit("Run 'train' first.")
        json.dump(S, open(setf, "w"), indent=1); print(json.dumps(S, indent=1)); print("->", os.path.relpath(setf, ROOT)); return
    S = json.load(open(setf))
    if S["explored with scripts"] != open(os.path.join(out, "scripts.txt")).read().strip(): sys.exit("The settings and the networks are not from the same scripts.")
    say(f"Paper 4, {'the registered scoring, ' + url if what in ('test', 'igt') else 'VALIDATION people in the place of the test people: a test of the script, not a result'}, {time.strftime('%Y-%m-%d %H:%M')}\n")
    if what == "validation": step_people(S, out, data, {t: data[t][1] for t in TASKS}, say); f = os.path.join(res, "0_validation.txt")
    elif what == "test": step_people(S, out, data, {t: T.load(t, "test", allow_test=True) for t in TASKS}, say)
    else: step_igt(S, out, igt_people(os.path.join(ROOT, "data-raw", "p4_igt.csv")), say)
    open(f, "w").write("\n".join(S_) + "\n"); print("->", os.path.relpath(f, ROOT))
if __name__ == "__main__": main()
