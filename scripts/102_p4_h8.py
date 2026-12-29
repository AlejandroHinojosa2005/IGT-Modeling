#!/usr/bin/env python3
"""Paper 4, H8: does a small network learn more from Minitaur than from people's own choices? Written December 27, 2026, before the registration.

Two copies of the option-wise DisRNN (script 80), trained on the same 496 IGT players, those that Minitaur (8B) was trained on:
  from people      learns the deck that the person chose
  from Minitaur    learns the four probabilities that Minitaur gave before each of those choices (transcripts with new letters for the decks, script 89)
Everything else is the same: the people, the 80/20 split into training and validation (by person), the settings, the starts, the order of the batches, the scale of the outcomes.
The network has more room than script 80's first size: 6 variables for each option, 3 for the task, layers of 16 units, as every registered network (script 113; changed December 28, 2026).
Prices 0.0003, 0.001, 0.003, 0.01 and three starts. Each copy gets its own price by the plan's rule: the largest that keeps 98% of what the best price predicts above chance, on the validation
people, about the thing that this copy learns.
H8: on the 104 IGT players that neither Centaur nor Minitaur was trained on, choices 2 to 100, the copy from Minitaur predicts the person's choices better: z > 1.645, paired over people. The loss
of a choice is the average over the three starts. Described: NOVA and Minitaur itself on the same choices, staying after a loss, and what each copy keeps.

  ~/.venvs/p4/bin/python scripts/102_p4_h8.py rehearse                                       # made-up players only
  ~/.venvs/p4/bin/python scripts/102_p4_h8.py files                                          # are Minitaur's two files whole? Counts only; no network, no scoring
  ~/.venvs/p4/bin/python scripts/102_p4_h8.py score --registered https://osf.io/XXXXX        # trains and scores, once, after script 97's step igt
Reads centaur/minitaur8b_memory.csv, centaur/minitaur8b_scores.csv and data-raw/p4_igt.csv (script 97b, after the registration), so Alejandro runs it. Writes output/p4/score/3_h8.txt and the
weights in output/p4/score/h8/. Needs scripts 80, 86, 95 and 97.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import csv, hashlib, importlib.util, multiprocessing as mp, pickle, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); RES = os.path.join(ROOT, "output", "p4", "score")
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
N = load("p4soft", "80_p4_network.py"); import jax, jax.numpy as jnp
PRICES, STARTS, STEPS, KEEP, Z95, BITS = [3e-4, 1e-3, 3e-3, 1e-2], [0, 1, 2], 3000, .98, 1.645, 1 / np.log(2); COPIES = ("from people", "from Minitaur"); D = {}; WIDE = dict(D=6, E=3, hidden=16)
def objective(p, d, K, key, beta):
    """Script 80's, with a target for every option (the person's choice as 0 0 1 0, or four probabilities)."""
    lp, kl, _ = N.run(p, d, K, key, True); ll = (d["target"] * lp).sum(-1); return -(ll * d["score"]).sum() / d["score"].sum() + beta * sum(k.sum() for k in kl)
N.objective = objective          # this copy of script 80 only
def z_of(x): return x.sum() / (x.std(ddof=1) * np.sqrt(len(x)))
def lps(p, d): return np.concatenate([np.asarray(N.run(p, N.take(d, slice(a, a + 256)), 4, jax.random.PRNGKey(0), False)[0]) for a in range(0, len(d["choice"]), 256)]).astype(float)
def job(a):
    copy, price, start, steps, out = a; f = os.path.join(out, f"{copy.replace(' ', '_')}_{price}_{start}.pkl")
    if os.path.exists(f): return a, 0.
    t0 = time.time(); tr, va = D[copy]; p, _ = N.train([tr], [va], price, seed=start, steps=steps, warmup=steps // 4, every=steps, **WIDE); r = dict(p=jax.tree_util.tree_map(np.asarray, p), loss=float(-(va["target"] * lps(p, va)).sum() / va["score"].sum()), info=[np.asarray(q) for q in N.information(p, va)]); pickle.dump(r, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f); return a, (time.time() - t0) / 60
def ready(d): D.update(d)
def pack(choice, win, loss, scale, target=None):
    n, T = choice.shape; f = lambda v: np.asarray(v, np.float32); one = np.ones((n, T)); reset = 0 * one; reset[:, 0] = 1; return dict(choice=choice.astype(np.int32), gain=f(win / scale), loss=f(loss / scale), left=f(0 * one), reset=f(reset), score=f(one), seen=f(one), target=f(np.eye(4)[choice] if target is None else target), n_options=4, batch=64)
def train(people, teacher, out, prices, starts, steps, say):
    """people: choice, win, loss of the training players (rows x 100); teacher: rows x 100 x 4. Returns the chosen networks of each copy, and the scale."""
    ch, win, loss = people; n = len(ch); order = np.random.default_rng(102).permutation(n); a, b = np.sort(order[:round(.8 * n)]), np.sort(order[round(.8 * n):]); scale = float(np.sqrt((win[a] ** 2 + loss[a] ** 2).mean())); os.makedirs(out, exist_ok=True); say(f"{len(a)} players to learn from, {len(b)} to choose the price with; outcomes divided by {scale:.1f}")
    data = {c: tuple(pack(ch[i], win[i], loss[i], scale, None if c == COPIES[0] else teacher[i]) for i in (a, b)) for c in COPIES}; jobs = [(c, p, s, steps, out) for s in starts for p in prices for c in COPIES]
    with mp.get_context("spawn").Pool(min(len(jobs), max(2, (os.cpu_count() or 2) - 2)), initializer=ready, initargs=(data,)) as P: [print(f"  {i}/{len(jobs)} {j[0]}, price {j[1]:g}, start {j[2]}: {m:.1f} minutes", flush=True) for i, (j, m) in enumerate(P.imap_unordered(job, jobs), 1)]
    chosen = {}
    for c in COPIES:
        R = {p: [pickle.load(open(os.path.join(out, f"{c.replace(' ', '_')}_{p}_{s}.pkl"), "rb")) for s in starts] for p in prices}; g = {p: np.log(4) - np.mean([r["loss"] for r in R[p]]) for p in prices}; top = max(g.values()); price = max([p for p in prices if g[p] >= KEEP * top] or [max(g, key=g.get)]); chosen[c] = R[price]
        say(f"  {c:14s} predicted above chance, by price (nats per choice): " + ", ".join(f"{p:g}: {v:.4f}" for p, v in g.items()) + f" -> price {price:g}")
    return chosen, scale
def reading(chosen, say):
    own = [f"h{j + 1}" for j in range(WIDE["D"])] + [f"g{j + 1}" for j in range(WIDE["E"])]; IN, GIN = N.IN + own, N.GIN + own; say("\nWhat each copy carries from trial to trial (exploratory): numbers of an option (h) and of the task (g) above 0.1 nats, in bits, and what they are updated with")
    for c in COPIES:
        for s, r in enumerate(chosen[c]): I = r["info"]; h = [j for j in range(len(I[0])) if I[0][j] > .1]; e = [j for j in range(len(I[1])) if I[1][j] > .1]; into = sorted({IN[k] for j in h for k in range(len(IN)) if I[2][j][k] > .1} | {GIN[k] for j in e for k in range(len(GIN)) if I[3][j][k] > .1}, key=IN.index); say(f"  {c}, start {s}: " + (", ".join([f"h{j + 1} {BITS * I[0][j]:.2f}" for j in h] + [f"g{j + 1} {BITS * I[1][j]:.2f}" for j in e]) or "nothing") + "; from " + (", ".join(into) or "nothing"))
def compare(chosen, scale, test, others, say):
    """test: choice, win, loss of the people who are scored; others: {name: log-probability, people x 99}."""
    ch, win, loss = test; d = pack(ch, win, loss, scale); L = {c: np.mean([(d["target"] * lps(r["p"], d)).sum(-1) for r in chosen[c]], 0)[:, 1:] for c in COPIES}; x = (L[COPIES[1]] - L[COPIES[0]]).sum(1); z = z_of(x); lost = (win - loss)[:, :-1] < 0; stay = ch[:, 1:] == ch[:, :-1]; T = ch.shape[1]
    say(f"\n{len(ch)} people, choices 2 to {T}. Log-probability per choice (chance {-np.log(4):.4f})\n  {'':24s}{'all':>9s}{'stays after a loss':>21s}{'leaves after a loss':>21s}{'after a gain':>14s}"); m = lambda v, w: (v * w).sum() / w.sum()
    for k, v in {**{f"copy {c}": L[c] for c in COPIES}, **others}.items(): say(f"  {k:24s}{v.mean():9.4f}{m(v, lost & stay):21.4f}{m(v, lost & ~stay):21.4f}{m(v, ~lost):14.4f}")
    say(f"\nH8. The copy from Minitaur minus the copy from people: {x.sum():+.1f} in all, {x.mean() / (T - 1):+.4f} per choice, better for {np.mean(x > 0):.0%} of the people, z = {z:.2f}: H8 {'holds' if z > Z95 else 'does not hold'}"); return z

# ------------------------------------------------------------------ the files
def minitaur(path, version=None):
    """{person: (decks 0 to 3, probabilities 100 x 4, seen or split)}. A deck that a person never chose may be blank: the mass that is left is shared by the blank decks."""
    R = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if version is None or r["version"] == version: R.setdefault((r["sample"], int(r["subj"])), []).append((int(r["trial"]), int(r["deck"]) - 1, [float(r[f"p{k}"]) if r[f"p{k}"] not in ("", "NA") else np.nan for k in range(1, 5)], r.get("seen", r.get("split"))))
    out = {}
    for k, v in R.items():
        v.sort(); assert [x[0] for x in v] == list(range(1, 101)), "not 100 trials"; P = np.array([x[2] for x in v]); hole = np.isnan(P); rest = np.clip(1 - np.nansum(P, 1), 0, 1); P = np.where(hole, (rest / np.maximum(hole.sum(1), 1))[:, None], P); assert (np.abs(P.sum(1) - 1) < 1e-3).all(), "probabilities do not add up to 1"; out[k] = (np.array([x[1] for x in v]), P / P.sum(1, keepdims=True), v[0][3])
    return out
def teach_and_test():
    A = {k: v for k, v in minitaur(os.path.join(ROOT, "centaur", "minitaur8b_memory.csv"), "new letters").items() if v[2] == "1"}; B = minitaur(os.path.join(ROOT, "centaur", "minitaur8b_scores.csv")); assert len(A) == 496 and len(B) == 104 and not set(A) & set(B), f"{len(A)} and {len(B)} people, expected 496 and 104 others"; return A, B
def igt():
    s = load("p4score", "97_p4_score.py"); X = {}
    with open(os.path.join(ROOT, "data-raw", "p4_igt.csv"), newline="") as f:
        for r in csv.DictReader(f): X.setdefault((r["sample"], int(r["subj"])), None)
    sample, ch, win, loss, nova, wsls = s.igt_people(os.path.join(ROOT, "data-raw", "p4_igt.csv")); return {k: (ch[i], win[i], loss[i], nova[i]) for i, k in enumerate(sorted(X))}

# ------------------------------------------------------------------ the rehearsal
def players(n, rng, wrong=False, T=100):
    """Players with a value for each deck, a pull to stay, and own settings. Returns choices, wins, losses and the true chances (or those of another rule)."""
    a, b, c = rng.uniform(.1, .5, n), rng.uniform(1, 3, n), rng.uniform(-.5, 1.5, n); Q, r, last = np.zeros((n, 4)), np.arange(n), np.zeros((n, 4)); ch, W, L, P = np.zeros((n, T), int), np.zeros((n, T)), np.zeros((n, T)), np.zeros((n, T, 4)); size, chance = np.array([250, 1250, 50, 250.]), np.array([.5, .1, .5, .1])
    for t in range(T): z = b[:, None] * Q + c[:, None] * last; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), 3); w, l = np.where(j < 2, 100., 50.), size[j] * (rng.random(n) < chance[j]); ch[:, t], W[:, t], L[:, t] = j, w, l; P[:, t] = (.4 * np.roll(p, 1, 1) + .15) if wrong else p; Q[r, j] += a * ((w - l) / 100 - Q[r, j]); last[:] = 0; last[r, j] = 1
    return ch, W, L, P / P.sum(-1, keepdims=True)
def rehearse(say):
    import shutil
    say("Rehearsal of H8 on made-up players. No person's data."); base = os.path.join(RES, "h8_rehearsal"); shutil.rmtree(base, ignore_errors=True); good = True
    d = pack(*players(8, np.random.default_rng(0))[:3], 100.); p = N.init(jax.random.PRNGKey(1)); k = jax.random.PRNGKey(2); plain = load("p4plain", "80_p4_network.py"); b = N.take(d, slice(0, 8)); diff = abs(float(objective(p, b, 4, k, 1e-3)) - float(plain.objective(p, b, 4, k, 1e-3))); good &= diff < 1e-5; say(f"  {'PASS' if diff < 1e-5 else 'FAIL'}  with the person's choice as the target, the training is script 80's (difference {diff:.0e})")
    for wrong, name in ((False, "a teacher who knows every player's true chances"), (True, "a teacher with a wrong idea of the players")):
        say(f"\n{name}"); rng = np.random.default_rng([102, int(wrong)]); ch, W, L, P = players(60, rng, wrong); te = players(60, rng); chosen, scale = train((ch, W, L), P, os.path.join(base, str(int(wrong))), [1e-3, 1e-2], [0], 500, say); true = np.log(np.take_along_axis(te[3], te[0][..., None], -1)[..., 0])[:, 1:]; z = compare(chosen, scale, te[:3], {"the true chances": true}, say); ok = z < Z95 if wrong else z > 0; good &= bool(ok); say(f"  {'PASS' if ok else 'FAIL'}  " + ("H8 does not hold when the teacher is wrong" if wrong else "the copy of a perfect teacher is the better one"))
    reading(chosen, say); say("\n" + ("THE REHEARSAL PASSED" if good else "THE REHEARSAL FAILED")); return good

def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; os.makedirs(RES, exist_ok=True); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); write = lambda f: (open(os.path.join(RES, f), "w").write("\n".join(S) + "\n"), print("-> output/p4/score/" + f)); say(f"Paper 4, H8: a copy of Minitaur against a copy of people, {time.strftime('%Y-%m-%d %H:%M')}")
    if what == "rehearse": ok = rehearse(say); write("h8_rehearsal.txt"); sys.exit(not ok)
    if what == "files": A, B = teach_and_test(); say(f"PASS: Minitaur's probabilities for {len(A)} people to learn from and {len(B)} others to be scored, 100 choices each; fingerprint of the two lists {hashlib.sha256(repr([sorted(A), sorted(B)]).encode()).hexdigest()[:16]}"); write("h8_files.txt"); return
    if what != "score": sys.exit("Say rehearse, files or score.")
    url = next((a for a in sys.argv[2:] if re.search(r"osf\.io/[a-z0-9]{5}", a.lower())), None)
    if "--registered" not in sys.argv or not url: sys.exit("No network sees an IGT choice before the registration: add --registered https://osf.io/XXXXX")
    if os.path.exists(os.path.join(RES, "3_h8.txt")): sys.exit("output/p4/score/3_h8.txt exists. Every step is scored once.")
    if not os.path.exists(os.path.join(RES, "2_igt.txt")): sys.exit("H1 to H4 come first (script 97, steps test and igt).")
    import p4_guard; p4_guard.check()          # the scripts and Minitaur's two files are the registered ones
    A, B = teach_and_test(); X = igt(); assert set(X) == set(A) | set(B), "the people are not the same as in data-raw/p4_igt.csv"
    for Q in (A, B): assert all((Q[k][0] == X[k][0]).all() for k in Q), "Minitaur's file and the IGT file do not hold the same choices"
    say(f"Registered: {url}\n"); a, b = sorted(A), sorted(B); col = lambda ks, i: np.array([X[k][i] for k in ks]); chosen, scale = train((col(a, 0), col(a, 1), col(a, 2)), np.array([A[k][1] for k in a]), os.path.join(RES, "h8"), PRICES, STARTS, STEPS, say)
    itself = np.log(np.maximum(np.take_along_axis(np.array([B[k][1] for k in b]), col(b, 0)[..., None], -1)[..., 0], 1e-6))[:, 1:]; compare(chosen, scale, (col(b, 0), col(b, 1), col(b, 2)), {"NOVA": col(b, 3), "Minitaur itself": itself}, say); reading(chosen, say); write("3_h8.txt")
if __name__ == "__main__": main()
