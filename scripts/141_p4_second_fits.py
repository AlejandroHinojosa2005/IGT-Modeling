#!/usr/bin/env python3
"""Paper 4, beside Test 5: the three steps fitted once more, from another starting point and until the fits have settled. Written December 29, 2026, before the blind data were downloaded.

The registration (https://osf.io/nxe5z, "Other planned analysis") promises it. The verdict of Test 5 comes from the registered fits (script 103); if these fits disagree, the paper says so beside it.
The same data, rules, folds and models as script 103 (its own functions). Only the start and the stop of the group prior differ
  settled   script 103's start (NOVA from its usual values; each larger model from the settled fit of the smaller one, with the new piece at zero), but it goes on until no group mean or spread moves by .001 (at most 400 rounds)
  far       everybody starts at the group means and spreads of the 438 people of the replication sample (script 104's fits), where the new pieces are already in use; the same stop
Two starts meet in a step if their gains differ by less than a tenth of the standard error (paper 3's rule, script 136). If they do not meet, both are given, and the one that is worse for the new piece leads

  ~/.venvs/p4/bin/python scripts/141_p4_second_fits.py check      # made-up players, at the size of the blind data: do both starts find what is there, and nothing else?
  ~/.venvs/p4/bin/python scripts/141_p4_second_fits.py score      # once, after output/p4/score/4_h7.txt
Writes output/p4/score/second_fits_check.txt and 4b_second_fits.txt
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import importlib.util, multiprocessing as mp, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
H = load("p4h7", "103_p4_h7.py"); W = H.W; STOP, ROUNDS = .001, 400; STARTS = ("settled", "far")

def settle(m, ch, net, use, X, mu, s2):
    """Script 99's eb, from any start, until no group value moves by STOP."""
    both, val, every = (W.TOOLS[m] if m in W.TOOLS else W.TOOLS.setdefault(m, W.tools(m)))[:3]
    for r in range(ROUNDS):
        X, V = W.newton(X, both, val, (ch, net, use), mu, s2, 40 if r == 0 else 12); m2 = X.mean(0); v2 = np.maximum((X ** 2 + V).mean(0) - m2 ** 2, 1e-4); change = max(np.abs(m2 - mu).max(), np.abs(np.sqrt(v2) - np.sqrt(s2)).max()); mu, s2 = m2, v2
        if change < STOP: break
    return X, mu, s2, np.array(every(X, ch, net)), r + 1, change < STOP
def begin(m, how, n, small):
    at = W.to_x(W.spec(m)[4], *(np.array(v, float) for v in W.spec(m)[2:4]))
    if how == "far": Z = H.numbers(m); return np.tile(Z.mean(0), (n, 1)), Z.mean(0), np.maximum(Z.var(0), 1e-2)
    X, mu, s2 = np.tile(at, (n, 1)), at.copy(), np.ones(len(at))
    if small is not None: q = small[0].shape[1]; X[:, :q] = small[0]; mu[:q], s2[:q] = small[1], small[2]
    return X, mu, s2
def fold_job(a):
    """All four models for one fold and one start: held-out log-probabilities, group values, rounds."""
    f, how, (ch, net, on) = a; F = H.folds(ch.shape[1])[f - 1]; out, small = {}, None
    for m in H.CHAIN:
        X, mu, s2, lp, r, done = settle(m, ch, net, on * ~F, *begin(m, how, len(ch), small)); small = (X, mu, s2); names, lo, hi = W.spec(m)[1:4]; lo, hi = np.array(lo, float), np.array(hi, float); out[m] = dict(held=lp * on * F, group=dict(zip(names, lo + (hi - lo) / (1 + np.exp(-mu)))), spread=dict(zip(names, np.sqrt(s2))), rounds=r, done=done)
    return f, how, out
def everything(data, P=None):
    jobs = [(f, how, data) for how in STARTS for f in range(1, 12)]; got = {(f, how): out for f, how, out in (P.imap_unordered(fold_job, jobs) if P else map(fold_job, jobs))}
    return {how: {m: dict(held=sum(got[f, how][m]["held"] for f in range(1, 11)), forward=got[11, how][m]["held"], fits=[got[f, how][m] for f in range(1, 11)]) for m in H.CHAIN} for how in STARTS}
def gains(R): return {how: {m: (R[how][m]["held"] - R[how][b]["held"]).sum(1) for m, b in H.STEPS} for how in STARTS}
def se(d): return d.std(ddof=1) * np.sqrt(len(d))
def tell(R, say, first=None):
    G = gains(R); lead = {}; say(f"  {'':34s}" + "".join(f"{h + ' start':>26s}" for h in STARTS) + f"{'they':>14s}" + (f"{'registered z':>14s}" if first else ""))
    for m, b in H.STEPS: g = {h: G[h][m] for h in STARTS}; gap = abs(g["settled"].sum() - g["far"].sum()); meet = gap < .1 * min(se(g[h]) for h in STARTS); worse = min(STARTS, key=lambda h: H.z_of(g[h])); lead[m] = H.z_of(g["settled" if meet else worse]); say(f"  {H.NAMES[m]:34s}" + "".join(f"{f'{g[h].sum():+.1f}  z = {H.z_of(g[h]):5.2f}':>26s}" for h in STARTS) + f"{'meet' if meet else 'do not meet':>14s}" + (f"{first.get(m, float('nan')):>14.2f}" if first else ""))
    say("  Forward (numbers from the first 70% of the choices, judged on the rest): " + "; ".join(f"{H.NAMES[m].strip(' +')} " + ", ".join(f"{h} z = {H.z_of((R[h][m]['forward'] - R[h][b]['forward']).sum(1)):.2f}" for h in STARTS) for m, b in H.STEPS)); late = {h: [sum(not q["done"] for q in R[h][m]["fits"]) for m in H.CHAIN] for h in STARTS}; say("  Rounds until the fits settled, most in ten folds: " + "; ".join(f"{h} " + ", ".join(f"{H.NAMES[m].strip(' +')} {max(q['rounds'] for q in R[h][m]['fits'])}" for m in H.CHAIN) for h in STARTS) + ("" if not any(map(sum, late.values())) else f". NOT SETTLED after {ROUNDS} rounds: " + "; ".join(f"{h} {late[h]}" for h in STARTS)))
    say("  Group middle of the new numbers (median of ten folds): " + "; ".join(f"{h} " + ", ".join(f"{k} {np.median([q['group'][k] for q in R[h][H.CHAIN[-1]]['fits']]):.2f}" for k in ("bm", "tau", "bT", "tT", "bW")) for h in STARTS)); return lead
def check(say, P, n=59, T=200, worlds=6):
    """Made-up samples as in script 103's rehearsal."""
    say(f"Check on made-up players: {worlds} samples of {n} people and {T} choices for each kind of player. Share of the samples in which each step holds, by the settled fits from each start"); ch0, net0, _ = H.G.people("replication438"); cards = [net0[:, :99][ch0[:, :99] == k] for k in range(4)]; jobs, made = [], {}
    for truth in H.CHAIN:
        for s in range(worlds): rng = np.random.default_rng([141, s, H.CHAIN.index(truth)]); X = H.numbers(truth); ch, net, _ = H.play(H.natural(truth, X[rng.choice(len(X), n, replace=False)]), T, cards, rng); jobs += [((truth, s), (f, how, (ch, net, np.ones(ch.shape)))) for how in STARTS for f in range(1, 11)]
    for i, (k, (f, how, out)) in enumerate(P.imap_unordered(tagged, jobs), 1): made[k + (how, f)] = {m: out[m]["held"] for m in H.CHAIN}; i % 40 or print(f"  {i}/{len(jobs)}", flush=True)
    good = True; say(f"  {'the players have':28s}" + "".join(f"{H.NAMES[m].strip(' +') + ', ' + h:>28s}" for m, _ in H.STEPS for h in STARTS) + f"{'the starts meet':>18s}")
    for k, truth in enumerate(H.CHAIN):
        z = {(s, h, m): [(sum(made[truth, s, h, f][m] - made[truth, s, h, f][b] for f in range(1, 11))).sum(1)][0] for s in range(worlds) for h in STARTS for m, b in H.STEPS}; share = {(m, h): np.mean([H.z_of(z[s, h, m]) > H.Z95 for s in range(worlds)]) for m, _ in H.STEPS for h in STARTS}; meet = np.mean([abs(z[s, "settled", m].sum() - z[s, "far", m].sum()) < .1 * min(se(z[s, h, m]) for h in STARTS) for s in range(worlds) for m, _ in H.STEPS]); say(f"  {H.NAMES[truth].strip(' +'):28s}" + "".join(f"{share[m, h]:>28.0%}" for m, _ in H.STEPS for h in STARTS) + f"{meet:>18.0%}")
        good &= all(share[H.STEPS[i][0], h] >= .8 for i in range(min(k, 2)) for h in STARTS) and (k == 3 or all(share[H.STEPS[k][0], h] <= 1 / 3 for h in STARTS))
    say("\n" + ("THE CHECK PASSED: momentum and routes are found where they are, from both starts, and the first piece that is not there is not" if good else "THE CHECK FAILED. The second fits are reported with this beside them")); return good
def tagged(a): return a[0], fold_job(a[1])
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; cores = int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2))); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); t0 = time.time()
    if what not in ("check", "score"): sys.exit("Say check or score.")
    out = os.path.join(H.RES, {"check": "second_fits_check.txt", "score": "4b_second_fits.txt"}[what]); say(f"Paper 4, beside Test 5: the second fits, {what}, {time.strftime('%Y-%m-%d %H:%M')}")
    if what == "score":
        first = os.path.join(H.RES, "4_h7.txt")
        if not os.path.exists(first): sys.exit("The registered step comes first: output/p4/score/4_h7.txt is not there yet.")
        if os.path.exists(out): sys.exit("output/p4/score/4b_second_fits.txt exists. Every step runs once.")
        line = [l for l in open(first).read().splitlines() if l.startswith("H7: ")][0]; reg = {m: float(re.search(re.escape(H.NAMES[m].strip(" +")) + r" [a-z ,]+\(z = (-?[\d.]+)\)", line).group(1)) for m, _ in H.STEPS}
    with mp.get_context("spawn").Pool(cores) as P:
        if what == "check": check(say, P, worlds=int(os.environ.get("P4_WORLDS", 6)))
        else:
            ch, net, on, note = H.blind(os.path.join(ROOT, "data-raw", "p4_blind.csv")); say(note + "\n"); R = everything((ch, net, on), P); lead = tell(R, say, reg); a, b = H.steps_hold(reg), H.steps_hold(lead); same = all(a[m] == b[m] for m in a); word = lambda q: ", ".join(f"{H.NAMES[m].strip(' +')} {'holds' if q[m] else 'does not hold'}" for m in q); say(f"\nRegistered fits, which give the verdict: {word(a)}\nSecond fits: {word(b)}\n" + ("THE SECOND FITS AGREE WITH THE VERDICT OF TEST 5" if same else "THE SECOND FITS DISAGREE WITH THE VERDICT OF TEST 5. The paper says so beside it"))
    say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(out, "w").write("\n".join(S) + "\n"); print("->", os.path.relpath(out, ROOT))
if __name__ == "__main__": main()
