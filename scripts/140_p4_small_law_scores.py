#!/usr/bin/env python3
"""Paper 4, exploratory: the small law (script 139) in Tests 1 to 4, beside the registered results. Written December 29, 2026, before any test person was scored.

The registration (https://osf.io/nxe5z, "Other planned analysis") promises it: described, and no test depends on it. Every step waits for the registered result of the same step, reads it and does not change it.
  six      the test people of the six games (after output/p4/exam/2_six_games.txt)
  exam1    after 1_exam1.txt;  exam2  after 3_exam2.txt;  exam3  after 4_exam3.txt
The small law plays with nothing fitted, on the same people and the same scale of outcomes as the law (script 132's own code). The numbers of the hand-built models, the networks and the law are read from script 132's saved models

  ~/.venvs/p4/bin/python scripts/140_p4_small_law_scores.py six       # then exam1, exam2, exam3; each runs once
Writes output/p4/small_law/scores_<step>.txt
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import hashlib, importlib.util, multiprocessing as mp, pickle, re, subprocess, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "output", "p4", "small_law"); sys.path.insert(0, HERE)
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
X = load("p4exam", "132_p4_exam.py"); RESULT = {"six": "2_six_games.txt", "exam1": "1_exam1.txt", "exam2": "3_exam2.txt", "exam3": "4_exam3.txt"}; get = X.get
def small_law():
    f = os.path.join(OUT, "small_law.pkl"); r = os.path.relpath(f, ROOT); g = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    if not os.path.exists(f): sys.exit(f"{r} is missing: script 139 found no small law, or did not run.")
    if g("ls-files", "--error-unmatch", r).returncode or g("diff", "--quiet", "HEAD", "--", r).returncode: sys.exit(f"Commit {r} first.")
    when = g("log", "-1", "--format=%ct", "--", r).stdout.strip()
    if not when.isdigit(): sys.exit(f"Git does not say when {r} was committed.")
    return get(f), hashlib.sha256(open(f, "rb").read()).hexdigest(), int(when)
def beside(name, raw, laws, small, say, how=None, folder=None, rivals=None, out=None):
    """One exam: the registered models from their files, and the small law."""
    how, folder, rivals = how or X.HOW, folder or os.path.join(X.OUT, name), rivals or X.RIVALS[name]; G = [(K, f) for K in raw for f in ([0] if "locked" in raw[K] else range(X.FOLDS))]; file = lambda *a: os.path.join(folder, "models", re.sub(r"[^\w.-]+", "-", "_".join(map(str, a))) + ".pkl")
    lack = [a for K, f in G for a in [("rival", K, f, r, k) for r in rivals for k in X.sizes(r, how)] + [("network", K, f, "", s) for s in range(how["starts"])] + [("nothing fitted", K, f, k, 0) for k in laws] + [("fitted", K, f, k, s) for k in laws for s in range(how["refits"])] if not os.path.exists(file(*a))]
    if lack: sys.exit(f"{len(lack)} of script 132's models are missing, for example {lack[0]}. Nothing is trained here.")
    L, best = X.fit_all(raw, laws, how, folder, rivals); mine = out or os.path.join(OUT, name); jobs = [("nothing fitted", K, f, "small", 0) for K, f in G]
    with mp.get_context("spawn").Pool(min(X.CORES, len(jobs)), initializer=X.ready, initargs=(raw, {"small": small}, how, mine)) as P: list(P.imap_unordered(X.job, jobs, 1))
    X.people.cache_clear(); X.ready(raw, {"small": small}, how, mine); who, x = [], []
    for K, f in G: who += list(X.people(K, f)[3]); x.append(get(os.path.join(mine, "models", re.sub(r"[^\w.-]+", "-", f"nothing fitted_{K}_{f}_small_0") + ".pkl"))["judged"])
    _, i = np.unique(who, return_inverse=True); L["small"] = np.bincount(i.ravel(), np.concatenate(x)); n = L["choices"].sum(); say(f"{len(L['choices'])} people judged, {int(n)} choices\n\n  {'':44s}{'nats per choice':>16s}{'share of the network':>28s}{'against the best rival: z':>27s}")
    for k, t in (("network", "network, trained there"), ("rival", "the best hand-built model, fitted there"), ("law, nothing fitted", f"the law, nothing fitted ({laws['law']['numbers']} numbers)"), ("beside, nothing fitted", f"small NOVA, nothing fitted ({laws['beside']['numbers']})"), ("small", f"THE SMALL LAW, nothing fitted ({small['numbers']})")): s = X.keeps(L, k); say(f"  {t:44s}{L[k].sum() / n:>16.4f}{f'{s[0]:.1%} ({s[1]:.1%} to {s[2]:.1%})':>28s}" + (f"{X.lead(L['rival'], L[k], L['choices'])['z']:>27.1f}" if k != "rival" else ""))
    w = X.lead(L["law, nothing fitted"], L["small"], L["choices"]); say(f"\n  the small law against the law: {w['lead']:+.4f} nats per choice (above 0: the small law is better), z = {w['z']:.1f}; better for {w['people']:.0%} of the people")
    if name == "exam2": k = X.keeps(L, "small"); say(f"  the first half of Test 3 with the small law in the law's place: it keeps {k[0]:.1%} (upper limit {k[2]:.1%}; below 80% was predicted)")
    else: ok, t = X.verdict(name, {**L, "law, nothing fitted": L["small"], "law, fitted": L["small"]}); say("  with the small law in the law's place (exploratory): " + t.format("WOULD HOLD" if ok else "WOULD NOT HOLD"))
    return L
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in RESULT: sys.exit("Say six, exam1, exam2 or exam3.")
    done, f = os.path.join(X.OUT, RESULT[what]), os.path.join(OUT, f"scores_{what}.txt")
    if not os.path.exists(done): sys.exit(f"The registered step comes first: {os.path.relpath(done, ROOT)} is not there yet.")
    if os.path.exists(f): sys.exit(f"{os.path.relpath(f, ROOT)} exists. Every step runs once.")
    small, sha, born = small_law(); score = os.path.join(ROOT, "output", "p4", "score"); first = min(os.path.getmtime(r) for r in [os.path.join(X.OUT, r) for r in RESULT.values()] + [os.path.join(score, r) for r in ("1_test_people.txt", "1b_check_task.txt", "2_igt.txt", "4_h7.txt")] if os.path.exists(r))
    if born > first: sys.exit("The small law was committed, or changed, after the first scoring. That is not what the registration says.")
    X.as_registered(); laws = {k: get(os.path.join(X.FROZEN, f"{k}.pkl")) for k in ("law", "beside")}; S = []; say = lambda s="": (S.append(s), print(s, flush=True)); t0 = time.time(); say(f"Paper 4, exploratory: the small law beside the registered results, {what}, {time.strftime('%Y-%m-%d %H:%M')}\n{small['name']}, committed before the first scoring; SHA-256 {sha}\n")
    if what == "six": T = X.load("p4tasks", "93_p4_tasks.py"); say("Script 132's table once more, with the small law in the place of the law and the law in the place of the model beside it. The registered verdict on Test 2 is the one in 2_six_games.txt\n"); X.six({t: T.load(t, "test", allow_test=True) for t in X.TASKS}, {"law": small, "beside": laws["law"]}, say)
    else: beside(what, X.exam3(True) if what == "exam3" else X.read(os.path.join(ROOT, "data-raw", f"p4_{what}.csv")), laws, small, say)
    say(f"\n{(time.time() - t0) / 60:.0f} minutes."); open(f, "w").write("\n".join(S) + "\n"); print("->", os.path.relpath(f, ROOT))
if __name__ == "__main__": main()
