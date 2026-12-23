#!/usr/bin/env python3
"""Paper 4: lock the split. Who trains the networks, who validates them, and who stays unread until the scoring?

Written December 22, 2026, before any network was trained on people. Every person in each training data set gets one group, by
a fixed seed: 60% training, 20% validation, 20% test. A person who plays several tasks (Witte et al.) has the same group in all.
Everyone gets a group, also people who will be excluded later, so a change in the exclusion rules cannot move anyone.
Bahrami & Navajas is split within each of its payoff schedules (payoff_group), so that every schedule is in every group.
Witte et al. is split within three layers: played both sessions, played only the first, and no task data in the files (left out by the
authors). Added after the first look (December 22, 21:17; nothing was locked): 357 people are listed, but only 236 have choices, and a
split of all 357 at once would leave the number of players in each group to chance.

It reads only who the people are, the payoff schedule, and whether a choice is there or missing. It does not look at what
anyone chose or earned. One fact about the tasks is printed too: whether any payoff on offer is below zero (are there losses?).

Usage, from the project folder (it reads data-raw/, so Alejandro runs it):
  python3 scripts/79_p4_split.py            # a look: counts only, in output/p4/split_draft.txt; nothing is locked
  python3 scripts/79_p4_split.py lock       # locks it, once. Run again, it only checks that nothing has changed
Lock writes data-raw/p4_split.csv (never pushed: it lists people) and output/p4/split_summary.txt (counts and checksums only).

Later scripts ask this file who they may read:
  from p4_split import people               # through the small file scripts/p4_split.py
  people("bahrami", "train")                # a set of ids; "test" is refused unless allow_test=True, which only the scoring script uses
Standard library only.
"""
import csv, glob, hashlib, os, random, re, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SEED = 20261222; SHARES = (("train", .6), ("validation", .2), ("test", .2))
RAW = os.path.join(ROOT, "data-raw"); SPLIT = os.path.join(RAW, "p4_split.csv"); SUMMARY = os.path.join(ROOT, "output", "p4", "split_summary.txt")
MISSING = {"", "NA", "NaN", "nan", "null"}

def rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f: yield from csv.DictReader(f)
def find(pattern):
    p = sorted(glob.glob(os.path.join(RAW, pattern), recursive=True))
    if not p: sys.exit(f"Not found: data-raw/{pattern}")
    return p

def below(r): return any(v not in MISSING and float(v) < 0 for k, v in r.items() if k and re.fullmatch(r"reward_?c?\d", k))          # payoffs on offer, not what was earned
def bahrami():
    """id -> (payoff schedule, trials, trials with a choice)"""
    out, loss = {}, False
    for r in rows(find("bahrami_navajas_2020/**/DataAllSubjectsRewards.csv")[0]):
        g, n, v = out.get(r["id"], (r["payoff_group"], 0, 0)); out[r["id"]] = (g, n + 1, v + (r["choice"] not in MISSING)); loss = loss or below(r)
    return out, [f"DataAllSubjectsRewards.csv; payoffs below zero: {'yes' if loss else 'no'}"]
def witte():
    """Everyone in any of the task files, both sessions. The three tasks share their ids."""
    out, seen, played = {}, [], {1: set(), 2: set()}
    for p in find("witte_2025/**/data/exclusions*.csv") + find("witte_2025/**/data/final*.csv"):          # the first list everyone who took part
        ids, loss, offer = {}, False, False
        for r in rows(p):
            k = next((c for c in r if c and c.lower() in ("id", "subj", "subject")), None)
            if k is None: break
            c = next((x for x in r if x and x.lower() in ("chosen", "choice")), None); n, v = ids.get(r[k], (0, 0)); ids[r[k]] = (n + 1, v + (c is None or r[c] not in MISSING)); loss = loss or below(r); offer = offer or "reward1" in r
        seen.append(f"{os.path.basename(p)}: " + (f"{len(ids)} people, {sum(n for n, _ in ids.values())} rows" + (f"; payoffs below zero: {'yes' if loss else 'no'}" if offer else "") if ids else "no id column, left out"))
        for i, (n, v) in ids.items(): a, b, c_ = out.get(i, ("", 0, 0)); out[i] = ("", b + n, c_ + v)
        m = re.search(r"final(2armedBandit|Horizon|Restless)Session([12])\.csv$", p)
        if m: played[int(m.group(2))] |= set(ids)
    layer = lambda i: "no task data" if i not in played[1] | played[2] else "both sessions" if i in played[1] and i in played[2] else "one session"
    return {i: (layer(i), b, c_) for i, (_, b, c_) in out.items()}, seen
def dubois():
    """One file per person; only the file names are read."""
    out = {re.search(r"user_(\d+)\.mat$", p).group(1): ("", 0, 0) for p in find("dubois_hauser_2022/**/raw/user_*.mat")}
    return out, [f"raw/user_*.mat: {len(out)} files"]
SETS = {"bahrami": bahrami, "witte": witte, "dubois": dubois}

def assign(name, info):
    """Shuffle the people of each layer with a seed made from the data set's name, then cut 60/20/20."""
    out = {}
    for layer in sorted({g for g, _, _ in info.values()}):
        ids = sorted(i for i in info if info[i][0] == layer); random.Random(f"{SEED}-{name}-{layer}").shuffle(ids); n = len(ids); a = round(SHARES[0][1] * n); b = a + round(SHARES[1][1] * n)
        for k, i in enumerate(ids): out[i] = "train" if k < a else "validation" if k < b else "test"
    return out

def main():
    lines, S = [], []; say = lambda s="": (S.append(s), print(s))
    for name, f in SETS.items():
        info, seen = f(); g = assign(name, info); count = {k: sum(v == k for v in g.values()) for k, _ in SHARES}
        say(f"{name}: {len(info)} people -> " + ", ".join(f"{k} {n}" for k, n in count.items()))
        for s in seen: say(f"    {s}")
        layers = sorted({v[0] for v in info.values()})
        if len(layers) > 1:
            for l in layers: say(f"    {'schedule ' if name == 'bahrami' else ''}{l}: " + ", ".join(f"{k} {sum(info[i][0] == l and g[i] == k for i in g)}" for k, _ in SHARES))
        if any(n for _, n, _ in info.values()): say(f"    fewer than 80% of their choices there: {sum(v < .8 * n for _, n, v in info.values() if n)} people (they keep their group; the exclusion comes later)")
        lines += [(name, i, g[i]) for i in sorted(g)]
    text = "data,id,group\n" + "".join(f"{a},{b},{c}\n" for a, b, c in lines); test = "".join(f"{a},{b}\n" for a, b, c in lines if c == "test"); h = lambda t: hashlib.sha256(t.encode()).hexdigest()
    say(f"\nSHA-256 of the list of test people: {h(test)}"); say(f"SHA-256 of the whole split:          {h(text)}"); say(f"seed {SEED}; shares {', '.join(f'{k} {s:.0%}' for k, s in SHARES)}")
    if "lock" not in sys.argv[1:] and not os.path.exists(SPLIT):
        os.makedirs(os.path.dirname(SUMMARY), exist_ok=True); open(os.path.join(os.path.dirname(SUMMARY), "split_draft.txt"), "w").write("A look, not locked. " + time.strftime("%Y-%m-%d %H:%M") + "\n\n" + "\n".join(S) + "\n")
        print("\nA look only: nothing is locked. -> output/p4/split_draft.txt (Claude can read it). To lock: python3 scripts/79_p4_split.py lock"); return
    if os.path.exists(SPLIT):
        old = open(SPLIT, encoding="utf-8").read()
        if old == text: print("\nThe split is locked already, and it is the same. Nothing was written."); return
        sys.exit("\nSTOP: the locked split differs from this one. The data or this script changed. The locked file was NOT touched. Tell Claude.")
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    with open(SPLIT, "w", encoding="utf-8", newline="") as f: f.write(text)
    with open(SUMMARY, "w") as f: f.write(f"Paper 4: the split of the training data sets, locked {time.strftime('%Y-%m-%d %H:%M')} by scripts/79_p4_split.py\n\n" + "\n".join(S) + "\n")
    print("\nLocked. -> data-raw/p4_split.csv (stays on this Mac), output/p4/split_summary.txt (commit this one)")

if __name__ == "__main__": main()
