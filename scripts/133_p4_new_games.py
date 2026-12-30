#!/usr/bin/env python3
"""Paper 4, after the registration (https://osf.io/nxe5z): gets the data of the new games and brings them into the common form of script 132. Written December 29, 2026, before anything was downloaded.

It renames and copies, and it calculates nothing. It runs only after the small law (script 139) is finished and committed, because the registration says so.
  get exam1      Eckstein et al. (2026), OSF 8xz3w: only openSourceRawDataset_v2.csv. (openSourceRawDataset.csv is taken only if v2 does not hold what the public page describes: get exam1 old)
  get exam2      Zid et al. (2026), figshare 32193990, version 5: all files
  look exam1     the form of the files: columns, numbers of rows, numbers of different values, smallest and largest value, missing values. No names of people, and nothing about which choice follows what
  look exam2     the same
  bring exam1    -> data-raw/p4_exam1.csv. Checks first that 862 people and the blocks of the public page are there: 76 people with 3 blocks of 150, 786 with one block of 50 and five of 150
  bring exam2    -> data-raw/p4_exam2.csv: experiments 1, 3 and 4. The names of its columns are filled in below after "look exam2", and that change is committed before it runs
  list blind     Test 5 (Chavez-Sanchez et al., 2026, Mendeley Data 2pw2m39yct, version 1): the names and sizes of its files, nothing else. Only after everything else is scored. Its download and its reader are written then, in this script,
                 for the choice files alone; the EEG files stay where they are
The common form: person, options, round, trial, choice (1 to options; empty = missed), outcome (empty = not shown), free (1), left (empty: nobody is told)
Exam 1: a choice that was not made has no action, or an action outside 0 to 3, and no points. It becomes an empty choice with an empty outcome. Blocks are rounds, in the order of their numbers. The step stops and writes nothing if
             a trial without an action from 0 to 3 has points, if one of the four actions never occurs (then the options may be counted from 1), if a trial has an action but 0 points, or if the points are not the ones
             that the file lists for the chosen option, or it lists none (then we decide what it is, write it here and commit it first)
Exam 2: every trial must have both, a choice that exists and an outcome, or neither. Every option must be chosen by somebody. How a missed trial is written in the file is filled in at EXAM2 ("missed")
Every download is logged with date, size and SHA-256 in data-raw/download_log.txt and in output/p4/exam_data.txt, which is committed.

  python3 scripts/133_p4_new_games.py get exam1          # from the project folder. Needs curl. All steps need only Python 3
"""
import collections, csv, datetime, glob, hashlib, importlib.util, os, subprocess, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RAW = os.path.join(ROOT, "data-raw"); P4 = os.path.join(ROOT, "output", "p4"); LOG = os.path.join(P4, "exam_data.txt")
s_ = importlib.util.spec_from_file_location("getdata", os.path.join(HERE, "82_get_loss_data.py")); G = importlib.util.module_from_spec(s_); s_.loader.exec_module(G)
FOLDER = {"exam1": os.path.join(RAW, "eckstein_2026"), "exam2": os.path.join(RAW, "zid_2026")}; COLUMNS = ("person", "options", "round", "trial", "choice", "outcome", "free", "left"); NEW, OLD = "openSourceRawDataset_v2.csv", "openSourceRawDataset.csv"
EXAM2 = None          # filled in after "look exam2": for each experiment, its file and the names of its columns: {"exp1": dict(file=, person=, trial=, choice=, outcome=, options= a number or a column, first= the code of the first option, people=, and if needed round=, only={column: values}, missed= the values of the choice column that mean "no choice")}

def committed(path): f = os.path.relpath(path, ROOT); g = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True).returncode == 0; return g("ls-files", "--error-unmatch", f) and g("diff", "--quiet", "HEAD", "--", f)
def small_law_first():
    f = os.path.join(P4, "small_law", "summary.txt"); need = [f] + ([] if os.path.exists(f) and "NOTHING COULD BE TAKEN AWAY" in open(f).read() else [os.path.join(P4, "small_law", "small_law.pkl")])
    for x in need:
        if not os.path.exists(x): sys.exit(f"{os.path.relpath(x, ROOT)} is missing. The small law (script 139) comes before any new data.")
        if not committed(x): sys.exit(f"Commit {os.path.relpath(x, ROOT)} first. The small law must be fixed before any new data are downloaded.")
def note(path, source, more):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M}  {os.path.relpath(path, RAW)}  {os.path.getsize(path):,} bytes  SHA-256 {G.digest(path)}  {source}  {more}"; print("  " + line)
    for f in (LOG, os.path.join(RAW, "download_log.txt")): open(f, "a").write(line + "\n")
def osf_files(url):
    while url:
        c = G.api(url)
        for x in c["data"]:
            if x["attributes"]["kind"] == "folder": yield from osf_files(x["relationships"]["files"]["links"]["related"]["href"])
            else: yield x
        url = c["links"].get("next")
def get(what, old=False):
    small_law_first(); to = FOLDER[what]; os.makedirs(to, exist_ok=True)
    if what == "exam1":
        name = OLD if old else NEW; out = os.path.join(to, name)
        if os.path.exists(out): sys.exit(f"{os.path.relpath(out, ROOT)} is there already.")
        hit = [x for x in osf_files("https://api.osf.io/v2/nodes/8xz3w/files/osfstorage/") if x["attributes"]["name"] == name]
        if len(hit) != 1: sys.exit(f"{name} was found {len(hit)} times in the OSF project.")
        a = hit[0]["attributes"]; G.curl(hit[0]["links"]["download"], out + ".part"); want = a["extra"]["hashes"]["sha256"]
        if G.digest(out + ".part") != want: sys.exit("The file arrived damaged: its checksum is not the one that OSF gives.")
        os.replace(out + ".part", out); note(out, "https://osf.io/8xz3w", f"changed {str(a.get('date_modified'))[:10]}")
    else:
        if os.listdir(to): sys.exit(f"{os.path.relpath(to, ROOT)} is not empty.")
        for path, source, title, licence, version in G.figshare("32193990", to): note(path, source, f"{licence}, {version}")

SCORED = [("exam", "2_six_games.txt"), ("score", "1_test_people.txt"), ("exam", "1_exam1.txt"), ("exam", "3_exam2.txt"), ("exam", "4_exam3.txt"), ("score", "1b_check_task.txt"), ("score", "2_igt.txt")]
def list_blind():
    left = ["/".join(x) for x in SCORED if not os.path.exists(os.path.join(P4, *x))]
    if left: sys.exit("The blind data come last. Still to score: " + ", ".join(left))
    at = "https://data.mendeley.com/public-api/datasets/2pw2m39yct"; name = lambda x: x.get("filename") or x.get("name") or "?"
    try: folders = G.api(f"{at}/folders/1"); up = {x["id"]: (x["name"], x.get("parent_id")) for x in folders}; files = [(w, x) for w in ["root", *up] for x in G.api(f"{at}/files?folder_id={w}&version=1")]
    except (G.Failed, KeyError, TypeError) as e: sys.exit(f"The list could not be read ({e}). Open https://data.mendeley.com/datasets/2pw2m39yct/1 in the browser and look at the names there; download nothing yet.")
    def path(w): return "" if w not in up else path(up[w][1]) + up[w][0] + "/"
    out = [f"Files of Mendeley Data 2pw2m39yct, version 1, {datetime.datetime.now():%Y-%m-%d %H:%M}: names and sizes only"] + sorted(f"{path(w)}{name(x)}  {(x.get('content_details') or {}).get('size', x.get('size', 0)):,} bytes" for w, x in files); print("\n".join(out)); f = os.path.join(P4, "files_blind.txt"); open(f, "w").write("\n".join(out) + "\n"); print("->", os.path.relpath(f, ROOT))

def number(x):
    """None if there is no number; "nan" and "inf" are not numbers here."""
    try: v = float(x)
    except ValueError: return None
    return v if v - v == 0 else None
def place(x, k):
    """The number of a round or a trial. Without one the order is unknown."""
    v = number(x[k] or ""); return v if v is not None else sys.exit(f"{k} is {x[k]!r} in one row, and that is no number. Nothing was written. Show this to Claude.")
def look(what):
    out = []; say = lambda s: (out.append(s), print(s)); say(f"The form of the files, {what}, {datetime.datetime.now():%Y-%m-%d %H:%M}. No names of people; nothing about which choice follows what"); files = sorted(f for f in glob.glob(os.path.join(FOLDER[what], "**", "*"), recursive=True) if os.path.isfile(f)); say(f"{len(files)} files")
    for f in files:
        say(f"\n{os.path.relpath(f, FOLDER[what])}  ({os.path.getsize(f):,} bytes)")
        if not f.lower().endswith((".csv", ".tsv", ".txt")) or os.path.getsize(f) > 2e9: continue
        with open(f, newline="", encoding="utf-8-sig", errors="replace") as h:
            head = h.readline(); h.seek(0); r = csv.DictReader(h, delimiter="\t" if head.count("\t") > head.count(",") else ";" if head.count(";") > head.count(",") else ","); vals = collections.defaultdict(set); empty = collections.Counter(); low, high, words, n = {}, {}, collections.Counter(), 0
            if not r.fieldnames or len(r.fieldnames) < 2: say("  not a table"); continue
            for row in r:
                n += 1
                for k in r.fieldnames:
                    x = (row[k] or "").strip()
                    if x in ("", "NA", "NaN", "nan", "None", "null"): empty[k] += 1; continue
                    v = number(x); len(vals[k]) < 20000 and vals[k].add(x)
                    if v is None: words[k] += 1
                    else: low[k] = min(low.get(k, v), v); high[k] = max(high.get(k, v), v)
        say(f"  {n:,} rows"); private = lambda k: any(w in k.lower() for w in ("id", "subj", "partic", "worker", "prolific", "name", "ip"))
        for k in r.fieldnames: d = len(vals[k]); few = sorted(vals[k], key=lambda x: (number(x) is None, number(x) or 0, x))[:14]; say(f"  {str(k)[:34]:34s} {d if d < 20000 else 'very many'} different values" + (f", {low[k]:g} to {high[k]:g}" if k in low and not private(k) else "") + (": " + ", ".join(few) if d <= 14 and not private(k) else "") + (f"; {empty[k]:,} empty" if empty[k] else "") + (f"; {words[k]:,} are words" if words[k] and k in low else ""))
    f = os.path.join(P4, f"look_{what}.txt"); open(f, "w").write("\n".join(out) + "\n"); print("->", os.path.relpath(f, ROOT))

def write(rows, what, lines):
    f = os.path.join(RAW, f"p4_{what}.csv")
    if os.path.exists(f): sys.exit(f"{os.path.relpath(f, ROOT)} is there already.")
    with open(f + ".part", "w", newline="") as h: w = csv.writer(h); w.writerow(COLUMNS); w.writerows(rows)
    os.replace(f + ".part", f); lines += [f"{len(rows):,} rows, SHA-256 {G.digest(f)}"]; print("\n".join(lines)); open(LOG, "a").write(f"{datetime.datetime.now():%Y-%m-%d %H:%M}  data-raw/p4_{what}.csv written\n" + "".join(f"    {x}\n" for x in lines)); print("->", os.path.relpath(f, ROOT))
def in_order(P):
    """{person: {round: [(trial, choice, outcome)]}} -> rows, rounds and trials counted from 1 in the order of their numbers."""
    for i, w in enumerate(sorted(P), 1):
        for r, b in enumerate(sorted(P[w]), 1):
            t = sorted(P[w][b]); assert len({x[0] for x in t}) == len(t), "a trial is there twice"
            for j, (_, K, c, y) in enumerate(t, 1): yield [f"p{i:04d}", K, r, j, c, y, 1, ""]
def bring1():
    f = [x for x in (os.path.join(FOLDER["exam1"], n) for n in (OLD, NEW)) if os.path.exists(x)]; f = f[0] if f else sys.exit("Get the file first: get exam1"); P = {}; made = none = zero = other = odd = listed = bare = 0; seen = collections.Counter()
    with open(f, newline="", encoding="utf-8-sig") as h:
        r = csv.DictReader(h); need = ("s_id", "block", "trial_id", "action", "reward", "payout_0", "payout_1", "payout_2", "payout_3"); miss = [c for c in need if c not in (r.fieldnames or [])]
        if miss: sys.exit(f"{os.path.basename(f)} has no column {', '.join(miss)}. Its columns: {', '.join(r.fieldnames or [])}")
        for x in r:
            a, y = number(x["action"] or ""), number(x["reward"] or ""); ok = a in (0, 1, 2, 3); seen[x["action"]] += 1; odd += not ok and bool(y); lost = ok and not y; zero += lost; listed += bool(lost and number(x[f"payout_{int(a)}"] or "")); ok = ok and not lost; made += ok; none += not ok
            pay = number(x[f"payout_{int(a)}"] or "") if ok else None; bare += ok and pay is None; other += pay is not None and abs(pay - y) > .5
            P.setdefault(x["s_id"], {}).setdefault(place(x, "block"), []).append((place(x, "trial_id"), 4, int(a) + 1 if ok else "", f"{y:g}" if ok else ""))
    kinds = collections.Counter(tuple(len(b[k]) for k in sorted(b)) for b in P.values()); lines = [f"exam 1 from {os.path.basename(f)}: {len(P)} people; {made:,} choices, {none:,} trials without one ({zero:,} of them have an action but no points, and {listed:,} of these list more than 0 points for that option); {other:,} choices whose points are not the ones listed for that option, {bare:,} choices for which none are listed", "actions in the file: " + ", ".join(f"{k!r} {v:,}" for k, v in sorted(seen.items())[:12]), "blocks of trials for one person: " + "; ".join(f"{n} people {' + '.join(map(str, k))}" for k, n in kinds.most_common(8))]
    if len(P) != 862 or kinds.get((150,) * 3) != 76 or kinds.get((50,) + (150,) * 5) != 786: print("\n".join(lines)); sys.exit("This is not what the public page describes (862 people: 76 with 3 x 150, 786 with 50 + 5 x 150). Nothing was written. If this is version 2, the registration says: take the older file (get exam1 old), and say so.")
    why = [t for t, bad in ((f"{odd:,} trials have points but no action from 0 to 3", odd), ("not every action from 0 to 3 occurs: are the options counted from 1?", not {0, 1, 2, 3} <= {number(k or "") for k in seen}), (f"{zero:,} trials have an action but no points", zero), (f"{other:,} choices have other points than the ones listed for that option", other), (f"{bare:,} choices have no points listed for that option", bare)) if bad]
    if why: print("\n".join(lines)); sys.exit("Nothing was written: " + "; ".join(why) + ". Show this to Claude. The decision goes into this script and is committed before the step runs again.")
    write(list(in_order(P)), "exam1", lines)
def bring2():
    if EXAM2 is None: sys.exit('Run "look exam2" first. Then the names of its columns are filled in at EXAM2, and that is committed before this step.')
    P, lines = {}, []
    for exp, m in EXAM2.items():
        n = odd = 0; who, chosen, there = set(), set(), set()
        with open(os.path.join(FOLDER["exam2"], m["file"]), newline="", encoding="utf-8-sig") as h:
            for x in csv.DictReader(h):
                if any(x[k] not in v for k, v in m.get("only", {}).items()): continue
                K = m["options"] if isinstance(m["options"], int) else int(float(x[m["options"]])); a, y = (None, None) if x[m["choice"]] in m.get("missed", ()) else (number(x[m["choice"]] or ""), number(x[m["outcome"]] or "")); real = a is not None and a - m["first"] in range(K); ok = real and y is not None; w = f"{exp}-{x[m['person']]}"; who.add(w); n += ok; odd += real != (y is not None); there |= {(K, k) for k in range(K)}; ok and chosen.add((K, int(a - m["first"])))
                P.setdefault(w, {}).setdefault(place(x, m["round"]) if m.get("round") else 1., []).append((place(x, m["trial"]), K, int(a - m["first"]) + 1 if ok else "", f"{y:g}" if ok else ""))
        lines.append(f"{exp}: {len(who)} people, {n:,} choices; expected {m['people']} people"); len(who) == m["people"] and not odd and chosen == there or sys.exit(lines[-1] + f"; {odd:,} trials have an outcome without a choice that exists, or a choice without an outcome; {len(there - chosen)} options were never chosen by anybody. Nothing was written. Show this to Claude.")
    write(list(in_order(P)), "exam2", lines)
def main():
    a = sys.argv[1:]
    if a == ["list", "blind"]: list_blind(); return
    if len(a) < 2 or a[0] not in ("get", "look", "bring") or a[1] not in FOLDER: sys.exit("Say get, look or bring, and then exam1 or exam2.")
    if a[0] == "get": get(a[1], "old" in a[2:])
    elif a[0] == "look": look(a[1])
    else: small_law_first(); committed(os.path.abspath(__file__)) or sys.exit("Commit this script first."); (bring1 if a[1] == "exam1" else bring2)()
if __name__ == "__main__": main()
