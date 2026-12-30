#!/usr/bin/env python3
"""Paper 4: one table of everything that was registered (https://osf.io/nxe5z), whatever came out. Written December 29, 2026, before anything was scored.

  details    after the exams: what the registration describes beside Tests 1, 3 and 4, from script 132's saved models. Nothing is trained: exact p-values; Test 1, the lead over each hand-built model; Test 3, two, three and four
             options apart; how far the law is from the best rival, person by person (only sums over people are written)
  table      reads the result files and writes the table: the five tests, the ten other predictions, Holm's correction for each family, the small law and the second fits beside them. A step that is not scored yet is shown as "not yet"
The verdicts are never decided here: they are read from the files of the registered scripts. This script only adds p-values and Holm's correction, and it stops if its own numbers do not agree with a registered verdict.
Rules set now
  p-value of a test with several parts: the largest of its parts. z: one-sided normal. Shares (H1a, Tests 3 and 4): the part of the 10,000 draws of people that lies on the wrong side
  Holm: the p-values of a family from small to large, against .05 / 5, .05 / 4 ... (ten predictions: .05 / 10 ...); the first one that fails ends it. Test 5 enters with its first step. Its later
             steps keep their registered fixed order at 5%, and Holm's correction says nothing about them: to judge them at Test 5's level too would push the chance of a false claim in the family above 5% (to about 6%)
  Rounded numbers: some files give z with one decimal. Then the p-value is known only within limits, and Holm is worked out at both ends. If the two ends disagree, the table says "too close" and decides nothing. A p-value never
             contradicts the registered verdict: a prediction that failed enters with p = .05 or more, and if the limits and the verdict cannot both be right, the script stops
  H1a enters with its printed share and limit (normal approximation from rounded numbers, not exact; its verdict comes from the registered draws), the other nine with their printed z-values. H6c has a second condition without a p-value (closes a third): if it fails, p = 1

  ~/.venvs/p4/bin/python scripts/142_p4_report.py details      # once the exams are scored; run it again after each exam
  ~/.venvs/p4/bin/python scripts/142_p4_report.py table        # needs only the result files
Writes output/p4/report/details_exam1.txt (exam2, exam3), .json files with the p-values, and table.txt
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import importlib.util, json, math, re, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); P4 = os.path.join(ROOT, "output", "p4"); OUT = os.path.join(P4, "report"); Z95 = 1.645
FILES = {"1": ("exam", "1_exam1.txt"), "2": ("exam", "2_six_games.txt"), "3": ("exam", "3_exam2.txt"), "4": ("exam", "4_exam3.txt"), "5": ("score", "4_h7.txt"), "people": ("score", "1_test_people.txt"), "igt": ("score", "2_igt.txt"), "second": ("score", "4b_second_fits.txt"), "check": ("score", "1b_check_task.txt")}
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
EXAM = load("p4exam", "132_p4_exam.py") if "details" in sys.argv else None          # here and not in a function: its worker processes must find it too
p_of = lambda z: .5 * math.erfc(z / math.sqrt(2))
def text(k, base=P4): f = os.path.join(base, *FILES[k]); return open(f, encoding="utf-8").read() if os.path.exists(f) else None
def near(z, digits): h = .5 * 10 ** -digits; return p_of(z + h), p_of(z), p_of(z - h)          # the p-value of a printed z: the smallest it can be, as printed, the largest
def settle(r, name, exact=True):
    """Brings the limits of p to the side of the registered verdict. exact: stop if they cannot both be right (H1a's verdict comes from other draws than its p-value, so there it is only brought over)."""
    if r is None or r[2] is None: return r
    what, holds, p, more = r; low, mid, high = p if isinstance(p, tuple) else (p, p, p); room = .0001 if isinstance(p, tuple) else .002          # draws and rounding in the exams' own verdicts get a little more room
    if exact and (low > .05 + room if holds else high < .05 - room): sys.exit(f"{name}: the registered file says {'HOLDS' if holds else 'DOES NOT HOLD'}, but p lies between {low:.4f} and {high:.4f}. Something is wrong; no table is written.")
    side = (lambda x: min(x, .0499)) if holds else (lambda x: max(x, .05)); return what, holds, (side(low), side(mid), side(high)), more
def show(p): p = p[1] if isinstance(p, tuple) else p; return "-" if p is None else "< .0001" if p < 1e-4 else f"{p:.4f}"

# ------------------------------------------------------------------ what the exams describe, from the saved models
def shares(X, L, k, draws=10000):
    """Script 132's keeps(), with all its draws."""
    a, b = L["chance"] - L[k], L["chance"] - L["network"]; i = np.random.default_rng(132).integers(0, len(a), (draws, len(a))); return a.sum() / b.sum(), a[i].sum(1) / b[i].sum(1)
def parts(X, name, L):
    """The p-value of every part of a test of script 132, and whether the part holds by that script's own rule."""
    law, fit = "law, nothing fitted", "law, fitted"; w = X.lead(L["rival"], L[law], L["choices"]); se = max((w["lead"] - w["low"]) / Z95, 1e-12)
    if name == "exam1": return {"the lead is more than the margin": (p_of((w["lead"] - X.MARGIN) / se), w["low"] > X.MARGIN), "better for more than half of the people": (p_of(w["most"]), w["most"] > Z95)}
    k0, v0 = shares(X, L, law); k1, v1 = shares(X, L, fit)
    if name == "exam2": return {"nothing fitted, below 80%": (float(np.mean(v0 >= .8)), X.keeps(L, law)[2] < .8), "fitted, above 90%": (float(np.mean(v1 <= .9)), X.keeps(L, fit)[1] > .9)}
    return {"nothing fitted, above 80%": (float(np.mean(v0 <= .8)), X.keeps(L, law)[1] > .8), "worse than the best hand-built model": (p_of(-w["z"]), w["z"] < -Z95)}
def saved(X, name, raw, laws, how=None, folder=None, rivals=None):
    how, folder, rivals = how or X.HOW, folder or os.path.join(X.OUT, name), rivals or X.RIVALS[name]; G = [(K, f) for K in raw for f in ([0] if "locked" in raw[K] else range(X.FOLDS))]; need = [("rival", K, f, r, k) for K, f in G for r in rivals for k in X.sizes(r, how)] + [("network", K, f, "", s) for K, f in G for s in range(how["starts"])] + [("fitted", K, f, k, s) for K, f in G for k in laws for s in range(how["refits"])] + [("nothing fitted", K, f, k, 0) for K, f in G for k in laws]
    lack = [a for a in need if not os.path.exists(os.path.join(folder, "models", re.sub(r"[^\w.-]+", "-", "_".join(map(str, a))) + ".pkl"))]
    if lack: sys.exit(f"{len(lack)} of script 132's models are missing, for example {lack[0]}. Nothing is trained here.")
    return X.fit_all(raw, laws, how, folder, rivals)
def detail(X, name, raw, laws, said, say, **k):
    """said: the text of the registered result file. Stops if the verdict is not the same."""
    rivals = k.get("rivals") or X.RIVALS[name]; L, best = saved(X, name, raw, laws, **k); P = parts(X, name, L); ok = all(v[1] for v in P.values()); told = re.search(r"TEST \d[^\n:]*? (HOLDS|DOES NOT HOLD):", said).group(1) == "HOLDS"
    if ok != told: sys.exit(f"The parts say {ok}, the registered file says {told}. Something is wrong; nothing is written.")
    law = "law, nothing fitted"; n = L["choices"]; say(f"{name}: {len(n)} people, {int(n.sum())} choices. The parts of the test"); [say(f"  {t:46s} p = {show(p):>8s}  {'yes' if o else 'NO'}") for t, (p, o) in P.items()]
    row = lambda t, w: say(f"  {t:46s}{w['lead']:+.4f} nats per choice (lower limit {w['low']:+.4f}), z = {w['z']:.1f}, better for {w['people']:.0%} of the people"); say("The law, nothing fitted, against each hand-built model that was fitted there")
    for r in rivals: row(r, X.lead(L[r], L[law], n))
    row("the best one, group by group", X.lead(L["rival"], L[law], n)); say("The model beside it (small NOVA), nothing fitted"); row("against the best hand-built model", X.lead(L["rival"], L["beside, nothing fitted"], n)); row("against the law", X.lead(L[law], L["beside, nothing fitted"], n))
    if len(raw) > 1:
        say("Each number of options apart (described)")
        for K in raw: l, _ = saved(X, name, {K: raw[K]}, laws, **k); a, b = X.keeps(l, law), X.keeps(l, "law, fitted"); w = X.lead(l["rival"], l[law], l["choices"]); say(f"  {K} options, {len(l['choices'])} people: nothing fitted {a[0]:.1%} ({a[1]:.1%} to {a[2]:.1%}); fitted {b[0]:.1%} ({b[1]:.1%} to {b[2]:.1%}); lead over the best hand-built model {w['lead']:+.4f}, z = {w['z']:.1f}")
    x = (L["rival"] - L[law]) / n; say("The law's lead per choice, over people: " + ", ".join(f"{q}% {np.percentile(x, q):+.3f}" for q in (5, 25, 50, 75, 95))); return {t: p for t, (p, _) in P.items()}
def details():
    X = EXAM; laws = {k: X.get(os.path.join(X.FROZEN, f"{k}.pkl")) for k in ("law", "beside")}; X.as_registered(); did = 0
    for name, t in (("exam1", "1"), ("exam2", "3"), ("exam3", "4")):
        said = text(t); f = os.path.join(OUT, f"details_{name}.txt")
        if said is None or os.path.exists(f): continue
        S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4, beside the registered result {FILES[t][1]}, {time.strftime('%Y-%m-%d %H:%M')}"); P = detail(X, name, X.exam3(True) if name == "exam3" else X.read(os.path.join(ROOT, "data-raw", f"p4_{name}.csv")), laws, said, say); json.dump(P, open(f.replace(".txt", ".json"), "w"), indent=1); open(f, "w").write("\n".join(S) + "\n"); print("->", os.path.relpath(f, ROOT)); did += 1
    if not did: print("Nothing new: no exam is scored that has no details yet.")

# ------------------------------------------------------------------ the table
def numbers(line): return [float(x) for x in re.findall(r"(?<![\w.])[-+]?\d+\.\d+", line)]
def block(t, h): return re.search(rf"^{h}\. .*?: (HOLDS|DOES NOT HOLD)\n(.*?)(?=^\S|\Z)", t, re.S | re.M)
def rows(body, start, only=None):
    """The z-values of one row; only: the columns that count (the others say "described" or "-")."""
    l = next(x for x in body.splitlines() if x.strip().startswith(start)); return [float(a) for a, b in re.findall(r"([-+]?\d+\.\d+)%? (yes|NO)", l)]
def others(people, igt):
    """The ten other predictions: {name: (what, holds, p, number)}."""
    R = {}
    if people:
        B = {h: block(people, h) for h in ("H1a", "H1b", "H2", "H6a", "H6b", "H6c")}; holds = {h: b.group(1) == "HOLDS" for h, b in B.items()}; body = {h: b.group(2) for h, b in B.items()}; keep = [x / 100 for x in numbers(next(l for l in body["H1a"].splitlines() if l.strip().startswith("keeps")))]; low = [x / 100 for x in rows(body["H1a"], "lower limit")]; q = [[p_of((k + a - .9) / max((k + a - l - b) / Z95, 1e-6)) for a, b in ((0, 0), (.0005, .0005), (.0005, -.0005), (-.0005, .0005), (-.0005, -.0005))] for k, l in zip(keep, low)]; q = [(min(x), x[0], max(x)) for x in q]; assert len(keep) == len(low) == 6
        R["H1a"] = ("one network for all six games keeps 90%", holds["H1a"], tuple(max(x) for x in zip(*q)), f"smallest lower limit {min(low):.1%}"); z = rows(body["H1b"], "z"); assert len(z) == 6; R["H1b"] = ("each game's network beats the hand-built model", holds["H1b"], near(min(z), 1), f"smallest z = {min(z):.1f}"); z = float(re.search(r"z = ([-+]?\d+\.\d+)", body["H2"]).group(1)); R["H2"] = ("told the true number of choices left", holds["H2"], near(z, 2), f"z = {z:.2f}")
        z = rows(body["H6a"], "z"); assert len(z) == 5; R["H6a"] = ("the rule beats the hand-built model in five games", holds["H6a"], near(min(z), 1), f"smallest z = {min(z):.1f}"); z = rows(body["H6b"], "z, worse without momentum") + rows(body["H6b"], "z, worse without routes"); assert len(z) == 6; R["H6b"] = ("the long games need momentum and routes", holds["H6b"], near(min(z), 1), f"smallest z = {min(z):.1f}"); z = rows(body["H6c"], "z"); assert len(z) == 6; third = "NO" not in next(l for l in body["H6c"].splitlines() if l.strip().startswith("closed")); R["H6c"] = ("three kinds of player beat one, and close a third", holds["H6c"], near(min(z), 1) if third else 1., f"smallest z = {min(z):.1f}; closes a third: {'yes' if third else 'NO'}")
    if igt:
        b = igt.split("both samples (")[1].split("described\n")[0]; said = dict(re.findall(r"(H3a|H3b|H3c|H4) (holds|does not hold)", igt.split("The registered tests")[1])); z = {h: float(re.search(rf"{h}, .*?z = ([-+]?\d+\.\d+)", b).group(1)) for h in ("H3a", "H3b", "H3c", "H4")}; z["H3b"] *= -1
        for h, w in (("H3a", "IGT without IGT training: beats win-stay/lose-shift"), ("H3b", "IGT: worse than NOVA"), ("H3c", "IGT: NOVA's lead is larger after a loss"), ("H4", "the loss games help after a loss")): R[h] = (w, said[h] == "holds", near(z[h], 2), f"z = {-z[h] if h == 'H3b' else z[h]:.2f}")
    order = ["H1a", "H1b", "H2", "H3a", "H3b", "H3c", "H4", "H6a", "H6b", "H6c"]; return {h: settle(R.get(h), h, h != "H1a") for h in order}
NAMES5 = ("NOVA + momentum", "route", "two-step route")
def five(base=P4, rep=OUT):
    """The five tests: {number: (what, holds, p, the sentence of the registered file)}; Test 5 with its steps."""
    R = {}; W = {"1": "a new game with points that drift (main test)", "2": "unseen people in the six games", "3": "win or nothing", "4": "the player knows how many choices are left", "5": "the law's memories in the IGT, first step: momentum"}
    for t in "1234":
        s = text(t, base)
        if s is None: R[t] = None; continue
        m = re.search(rf"^TEST {t}[^\n:]*? (HOLDS|DOES NOT HOLD):.*$", s, re.M); ok, m = m.group(1) == "HOLDS", m.group(0)
        if t == "2": head = next(l.split() for l in s.splitlines() if l.split()[:1] == ["bahrami"]); z = numbers(next(l for l in s.splitlines() if "the law against the standard model: z" in l)); assert len(z) == len(head) == 6; z = [z[head.index(g)] for g in ("bahrami", "restless", "four-losses")]; p = near(min(z), 1); m += f"; z = {z[0]:.1f}, {z[1]:.1f}, {z[2]:.1f}"
        else: f = os.path.join(rep, f"details_{ {'1': 'exam1', '3': 'exam2', '4': 'exam3'}[t]}.json"); p = max(json.load(open(f)).values()) if os.path.exists(f) else None
        R[t] = settle((W[t], ok, p, m), f"Test {t}")
    s = text("5", base); R["5"] = None; steps = {}
    if s:
        l = next(x for x in s.splitlines() if x.startswith("H7: ")); part = {n: re.search(rf"(?:H7: |; ){re.escape(n)} (holds|does not hold|does not count[a-z ,]*) \(z = ([-+]?\d+\.\d+)\)", l) for n in NAMES5}; steps = {n: float(m.group(2)) for n, m in part.items()}; hold = {n: m.group(1) == "holds" for n, m in part.items()}; R["5"] = settle((W["5"], hold[NAMES5[0]], near(steps[NAMES5[0]], 2), l), "Test 5"); steps = {n: (steps[n], hold[n]) for n in NAMES5}
    return R, steps
def holm(P, a=.05):
    """{name: (holds under Holm, the level it was judged at)}. A family is only judged when every p-value is there."""
    if any(p is None for p in P.values()): return {}
    out, on = {}, True
    for i, k in enumerate(sorted(P, key=P.get)): level = a / (len(P) - i); on = on and P[k] < level; out[k] = (on, level)
    return out
def judged(R):
    """{name: what the table says under Holm}. Worked out with every p-value at its smallest and at its largest."""
    ends = [holm({n: (None if r is None or r[2] is None else r[2][i]) for n, r in R.items()}) for i in (0, 2)]; return {n: "holds" if ends[1][n][0] else "too close" if ends[0][n][0] else "does not hold" for n in ends[0]}
def table(base=P4, rep=OUT):
    S = []; say = S.append; R, steps = five(base, rep); say(f"Paper 4: everything that was registered (https://osf.io/nxe5z), {time.strftime('%Y-%m-%d %H:%M')}. The verdicts come from the files of the registered scripts\n"); H = judged(R); say(f"THE FIVE TESTS\n  {'':60s}{'p':>10s}{'at 5%':>18s}{'under Holm':>18s}")
    line = lambda n, r, H: say(f"  {n + '  ' + r[0]:60s}{show(r[2]):>10s}{'holds' if r[1] else 'DOES NOT HOLD':>18s}{H.get(n, '-'):>18s}") if r else say(f"  {n + '  not yet':60s}")
    for t in "12345": line(t, R[t], H)
    if steps:
        say("     Test 5, step by step, in the registered fixed order at 5%: " + "; ".join(f"{n}: z = {steps[n][0]:.2f}, {'holds' if steps[n][1] else 'does not hold'}" for n in NAMES5) + ". Holm's correction above is about the first step only")
    say("\n  In the words of the registered files"); [say(f"    {R[t][3]}") for t in "12345" if R[t]]
    O = others(text("people", base), text("igt", base)); H = judged(O); say(f"\nWHAT ELSE WAS PREDICTED (no claim of the paper rests on these)\n  {'':60s}{'p':>10s}{'at 5%':>18s}{'under Holm':>18s}"); [(line(h, r, H), r and say(f"       {r[3]}")) for h, r in O.items()]; n = [r[1] for r in O.values() if r]; say(f"  {sum(n)} of {len(n)} hold" + ("" if len(n) == 10 else f"; {10 - len(n)} are not scored yet"))
    if "too close" in [*H.values(), *judged(R).values()]: say('  "too close": the result file rounds its numbers, and Holm\'s correction comes out differently at the two ends of the rounding')
    say("\nBESIDE THEM, EXPLORATORY OR DESCRIBED"); small = os.path.join(base, "small_law")
    for k in ("six", "exam1", "exam2", "exam3"):
        f = os.path.join(small, f"scores_{k}.txt")
        if os.path.exists(f): t = open(f).read(); x = [l.strip() for l in t.splitlines() if "THE SMALL LAW, nothing fitted" in l or "the small law against the law" in l or re.match(r"\s*THE LAW  ", l) or l.startswith("TEST 2")]; say(f"  The small law, {k}: " + (" | ".join(re.sub(r"\s{2,}", "  ", l) for l in x)))
    s = text("second", base); say("  The second fits of Test 5: " + (next(l for l in s.splitlines() if l.startswith("THE SECOND FITS")) if s else "not yet")); s = text("check", base); say("  The check task (script 101): " + ("scored" if s else "not yet")); return "\n".join(S)

def check(say):
    """The statistics on numbers whose answers are known."""
    ok = holm({"a": .001, "b": .04, "c": .012, "d": .02, "e": .3}); good = [k for k in ok if ok[k][0]] == ["a", "c"] and abs(ok["c"][1] - .0125) < 1e-9 and holm({"a": None, "b": .01}) == {} and abs(p_of(1.645) - .05) < 1e-4; r = lambda ok, p: settle(("", ok, p, ""), "x"); good &= judged({"a": r(True, near(2.0, 1)), "b": r(False, near(1.2, 1))}) == {"a": "too close", "b": "does not hold"} and judged({"a": r(True, near(3.0, 1)), "b": r(True, near(1.6, 1))}) == {"a": "holds", "b": "holds"} and r(False, near(1.6, 1))[2][0] == .05
    for bad in ((True, near(1.0, 2)), (False, near(1.7, 1)), (True, .06), (False, .04)):
        try: r(*bad); good = False
        except SystemExit: pass
    say("PASS  Holm and the p-values" if good else "FAIL  Holm and the p-values"); return good
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""; os.makedirs(OUT, exist_ok=True)
    if what == "check": sys.exit(not check(print))
    if what == "details": details()
    elif what == "table": s = table(); print(s); open(os.path.join(OUT, "table.txt"), "w").write(s + "\n"); print("->", os.path.relpath(os.path.join(OUT, "table.txt"), ROOT))
    else: sys.exit("Say details, table or check.")
if __name__ == "__main__": main()
