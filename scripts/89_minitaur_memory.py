#!/usr/bin/env python3
"""Does Minitaur remember the Iowa Gambling Task players it was trained on? (exploratory; decides if H8 of paper 4 makes sense)

Written December 23, 2026, before Minitaur was run on any of these 496 people. The idea of H8: a small network that copies Minitaur's probabilities may
learn more than one trained on people's choices. The copy would learn from the 496 IGT players in Psych-101's training half, and Minitaur was trained on those same
players. If it partly remembers their choices, its probabilities are close to the choices themselves, and copying them teaches little that is new. (Memory cannot
make H8 come out true by mistake, because H8 is scored on other people. It can make a "no" meaningless.)

Everyone's first 100 choices are scored three times, each choice from the ones before it, as in script 77:
  original      the transcript as it stands in Psych-101
  new letters   the same game, with four other deck letters
  new amounts   the same new letters, and every amount doubled
People: the 496 it was trained on ("seen"; the match file has 498 rows, because two people are in our data twice, and paper 2 dropped
those second records), and the 64 from the same studies that it was not ("unseen"). The 64 show what new letters and amounts do by
themselves; only what the seen people lose beyond that is memory.

  1  memory of the exact text        (original - new letters), seen minus unseen
  2  memory of the amounts           (new letters - new amounts), seen minus unseen
  3  any memory that is left         with new letters: is Minitaur better on seen people than their old scores (NOVA + habit, NOVA, win-stay/lose-shift
                                     and both mixes, none of which saw them) lead us to expect from the unseen people?
All in log-probability per choice, trials 2 to 100, with the study held constant and errors that allow unequal spread. The yardstick is Minitaur's edge: how much better it
predicts the 64 unseen people than NOVA + habit does (0.11 per choice on December 22).

The rule, set before the run. The copy would learn from the transcripts with new letters, so 2 and 3 count; 1 is reported.
  PASS     2 is below a tenth of the edge, and 3 is below a third of it (upper ends of one-sided 95% intervals). A third, because with 64 unseen people the
           error of 3 is about 11% of the edge. In a simulation with these group sizes, no memory passed 82% of the time, and memory worth half
           the edge failed 92% of the time
  FAIL     2 is above a tenth, or 3 is above a third, by their best estimates, and that one is also clearly above zero (lower end)
  UNCLEAR  anything else

  ~/.venvs/minitaur/bin/python scripts/89_minitaur_memory.py --limit 4        # a test on two seen and two unseen people
  ~/.venvs/minitaur/bin/python scripts/89_minitaur_memory.py                  # everyone, about 80 minutes. If it stops, run it again: it goes on
It reads data-raw/, so Alejandro runs it. Writes centaur/minitaur8b_memory.csv (never committed) and output/centaur/minitaur_memory.txt (averages only).
"""
import argparse, csv, importlib.util, json, math, os, random, re, sys, time
from collections import Counter, defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); os.chdir(ROOT); sys.path[:0] = [os.path.join(ROOT, "centaur"), os.path.join(ROOT, "rnn")]
OLD = {"horstmann": "output/forward/compare_horstmann_prior-replication438_habit.rds", "replication": "output/forward/compare_replication438_habit.rds"}; COLS = ["nova_habit", "nova", "wsls", "mix_eight", "mix_five_nova"]
VERSIONS = ("original", "new letters", "new amounts"); TEXT, REST = 1 / 10, 1 / 3; SEED = 20261223
CHOICE = re.compile(r"<<\s*([A-Za-z])\s*>>"); LABELS = re.compile(r"labeled\s+([A-Za-z]),\s*([A-Za-z]),\s*([A-Za-z]),?\s*and\s+([A-Za-z])"); AMOUNT = re.compile(r"\d+(?:\.\d+)?(?=\s*\$)")

def retell(text, new=None, times=1):
    """The same game with other deck letters (in the order of the old ones) and amounts multiplied. Only the sentence that names the decks, the letters pressed
    and the amounts of the trials change."""
    old = LABELS.search(text).groups(); new = list(new or old); to = dict(zip(old, new)); start = text.index("You press"); head, body = text[:start], text[start:]
    m = LABELS.search(head); s = m.group(0); parts = []; at = 0
    for g in range(1, 5): a = m.start(g) - m.start(0); parts += [s[at:a], new[g - 1]]; at = a + 1
    head = head[:m.start(0)] + "".join(parts) + s[at:] + head[m.end(0):]
    body = CHOICE.sub(lambda c: c.group(0).replace(c.group(1), to[c.group(1)]), body)
    if times != 1: body = AMOUNT.sub(lambda a: f"{float(a.group(0)) * times:.{len(a.group(0).split('.')[1]) if '.' in a.group(0) else 0}f}", body)
    return head + body, new

def people():
    """key, study, seen or not, transcript. From Psych-101's own files, through the match of centaur/match_psych101.py."""
    match = {}; out = []
    for m in csv.DictReader(open("centaur/psych101_igt_match.csv")):
        if m["split"] in ("train", "test"): match.setdefault((m["experiment"], m["participant"]), m)          # the first record of a person, as in paper 2
    for half in ("train", "test"):
        with open(f"data-raw/psych101/{half}.jsonl") as f:
            for line in f:
                if "steingroever" not in line.lower(): continue
                r = json.loads(line); m = match.get((r.get("experiment"), str(r.get("participant"))))
                if m and m["split"] == half: out.append(((m["sample"], int(m["subj"])), m["study"], half == "train", r["text"]))
    return sorted(out, key=lambda x: x[0])

def run_model(a, todo, path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    s = importlib.util.spec_from_file_location("check77", os.path.join(HERE, "77_minitaur_check.py")); C = importlib.util.module_from_spec(s); s.loader.exec_module(C); import score_centaur as sc
    ours = sc.load_ours(); done = Counter(); header = ["sample", "subj", "study", "seen", "version", "trial", "deck", "lp_4", "p1", "p2", "p3", "p4"]
    if os.path.exists(path):          # keep only versions that were finished
        rows = list(csv.DictReader(open(path))); done = Counter((r["sample"], int(r["subj"]), r["version"]) for r in rows); rows = [r for r in rows if done[r["sample"], int(r["subj"]), r["version"]] == 100]
        with open(path, "w", newline="") as f: w = csv.DictWriter(f, header); w.writeheader(); w.writerows(rows)
        done = {k for k, n in done.items() if n == 100}
    else:
        with open(path, "w", newline="") as f: csv.writer(f).writerow(header)
    left = [p for p in todo if any((*p[0], v) not in done for v in VERSIONS)]
    if not left: return
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"; tok = AutoTokenizer.from_pretrained(a.model); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval(); print(f"{len(left)} people to score, three times each, on {device}", flush=True)          # eager: script 77 found that the faster way is wrong on this Mac
    for i, (key, study, seen, text) in enumerate(left, 1):
        old = list(LABELS.search(text).groups()); assert retell(text)[0] == text, "retelling with the same letters changes the text"
        new = random.Random(f"{SEED}-{key}").sample([c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in [o.upper() for o in old]], 4); decks = [c for c, _, _ in ours[key]]
        for v, (t, L) in zip(VERSIONS, ((text, old), retell(text, new), retell(text, new, 2))):
            if (*key, v) in done: continue
            got = C.score(sc, torch, model, tok, t, L, device); assert len(got) == 100, "fewer than 100 choices"; col, _ = C.by_deck(L, got, decks)
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                for n, ((x, _, lp4), d) in enumerate(zip(got, decks), 1): w.writerow([*key, study, int(seen), v, n, d, f"{lp4[L.index(x)]:.6f}"] + [f"{math.exp(lp4[col[k]]):.6f}" if k in col else "" for k in range(1, 5)])
        if i % 20 == 0 or i == len(left) or a.limit: print(f"  {i}/{len(left)} people, {(time.time() - t0) / 60:.1f} min", flush=True)

def ols(y, X):
    """Coefficients and standard errors that allow unequal spread (HC3)."""
    B = np.linalg.pinv(X.T @ X); b = B @ X.T @ y; h = (X @ B * X).sum(1); e = (y - X @ b) / (1 - h); return b, np.sqrt(np.diag(B @ (X * (e ** 2)[:, None]).T @ X @ B))
def seen_effect(y, seen, study, more=None):
    """The first coefficient: seen people minus unseen people, with the study held constant."""
    names = sorted(set(study)); D = np.column_stack([np.asarray(seen, float)] + [np.array([s == n for s in study], float) for n in names] + ([more - more.mean(0)] if more is not None else [])); b, se = ols(y, D); return b[0], se[0]
def verdict(text, rest, edge):
    """text, rest: (estimate, SE) of 2 and 3."""
    hi = lambda x: x[0] + 1.645 * x[1]; lo = lambda x: x[0] - 1.645 * x[1]
    if hi(text) < TEXT * edge and hi(rest) < REST * edge: return "PASS"
    if (text[0] > TEXT * edge and lo(text) > 0) or (rest[0] > REST * edge and lo(rest) > 0): return "FAIL"
    return "UNCLEAR"

def report(path, limit):
    import rds
    T = defaultdict(float); info = {}; S = []; say = lambda s="": (S.append(s), print(s, flush=True))
    for r in csv.DictReader(open(path)):
        k = (r["sample"], int(r["subj"])); info[k] = (r["study"], int(r["seen"]))
        if int(r["trial"]) > 1: T[k, r["version"]] += float(r["lp_4"]) / 99
    P = {}
    for smp, f in OLD.items():
        p = rds.read(f)["per"]; rows, cols = p.attrs["dimnames"]
        for i, s in enumerate(rows): P[smp, int(s)] = [float(p[i, cols.index(c)]) / 99 for c in COLS]
    K = sorted(info); seen = np.array([info[k][1] for k in K]); study = [info[k][0] for k in K]; Y = {v: np.array([T[k, v] for k in K]) for v in VERSIONS}; say(f"Does Minitaur remember the IGT players it was trained on? {time.strftime('%Y-%m-%d %H:%M')}" + ("  TEST on a few people, not a result" if limit else "")); say(f"{seen.sum()} people it was trained on (seen), {(1 - seen).sum()} it was not (unseen), {len(set(study))} studies. The rule is at the top of scripts/89_minitaur_memory.py.")
    if os.path.exists("centaur/minitaur8b_scores.csv"):
        A = defaultdict(float)
        for r in csv.DictReader(open("centaur/minitaur8b_scores.csv")):
            if r["split"] == "test" and int(r["trial"]) > 1: A[r["sample"], int(r["subj"])] += float(r["lp_4"]) / 99
        both = [k for k in K if k in A]; say(f"Check: the original transcripts give the scores of December 22 for {len(both)} unseen people; largest difference {max([abs(A[k] - T[k, 'original']) for k in both] or [0]):.4f} per choice")
    say("\nAverage log-probability per choice (higher is better)"); say(f"  {'':14s}{'seen':>9s}{'unseen':>9s}"); [say(f"  {v:14s}{Y[v][seen == 1].mean():9.4f}{Y[v][seen == 0].mean():9.4f}") for v in VERSIONS]
    if limit: say("\nEverything ran."); return
    ok = np.array([k in P for k in K]); X = np.array([P.get(k, [np.nan] * len(COLS)) for k in K]); u = ok & (seen == 0); edge = (Y["new letters"][u] - X[u, 0]).mean(); say(f"  {'NOVA + habit':14s}{X[ok & (seen == 1), 0].mean():9.4f}{X[u, 0].mean():9.4f}"); say(f"\nThe yardstick: with new letters, Minitaur predicts the {u.sum()} unseen people better than NOVA + habit by {edge:.4f} per choice.")
    if edge <= 0: sys.exit("Minitaur has no edge with new letters. Show Claude.")
    st = np.array(study); one = seen_effect(Y["original"] - Y["new letters"], seen, study); two = seen_effect(Y["new letters"] - Y["new amounts"], seen, study); three = seen_effect(Y["new letters"][ok], seen[ok], list(st[ok]), X[ok])
    say("\nWhat seen people have beyond unseen people, per choice (one-sided 95% limits on either side), and as a share of the edge")
    for name, (b, se) in (("1  memory of the exact text", one), ("2  memory of the amounts", two), ("3  any memory that is left", three)): say(f"  {name:28s} {b:+.4f} ({b - 1.645 * se:+.4f} to {b + 1.645 * se:+.4f})   {b / edge:+5.0%} ({(b - 1.645 * se) / edge:+.0%} to {(b + 1.645 * se) / edge:+.0%})")
    v = verdict(two, three, edge); say(f"\nRule: 2 below {TEXT:.0%} and 3 below {REST:.0%} of the edge -> {v}"); say({"PASS": "Its probabilities on the seen people, with new letters, are fit to teach. H8 can go into the registration.", "FAIL": "It remembers too much. H8 stays out, or the copy learns from other people.", "UNCLEAR": "The data do not decide. Look at the numbers together before H8 goes in."}[v])
    os.makedirs("output/centaur", exist_ok=True); open("output/centaur/minitaur_memory.txt", "w").write("\n".join(S) + "\n"); print("-> output/centaur/minitaur_memory.txt")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--model", default="marcelbinz/Llama-3.1-Minitaur-8B"); a = ap.parse_args()
    need = ["data-raw/igt_trials.csv", "data-raw/psych101/train.jsonl", "data-raw/psych101/test.jsonl", "centaur/psych101_igt_match.csv", *OLD.values()]; missing = [p for p in need if not os.path.exists(p)]
    if missing: sys.exit("Missing: " + ", ".join(missing))
    todo = people(); n = Counter(p[2] for p in todo); print(f"found {n[True]} seen and {n[False]} unseen people", flush=True)
    if (n[True], n[False]) != (496, 64): sys.exit("Expected 496 and 64. Nothing was run. Show Claude.")
    if a.limit: todo = [p for p in todo if p[2]][:a.limit // 2] + [p for p in todo if not p[2]][:a.limit - a.limit // 2]
    path = "centaur/minitaur8b_memory_test.csv" if a.limit else "centaur/minitaur8b_memory.csv"
    if a.limit and os.path.exists(path): os.remove(path)
    run_model(a, todo, path); report(path, a.limit)
if __name__ == "__main__": main()
