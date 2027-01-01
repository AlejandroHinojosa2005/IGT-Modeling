#!/usr/bin/env python3
"""Paper 4, after the registration (https://osf.io/nxe5z): gets the data of the new games and brings them into the common form of script 132. Written December 29, 2026, before anything was downloaded.

It renames and copies, and it calculates nothing. It runs only after the small law (script 139) is finished and committed, because the registration says so.
  get exam1      Eckstein et al. (2026), OSF 8xz3w: only openSourceRawDataset_v2.csv. (openSourceRawDataset.csv is taken only if v2 does not hold what the public page describes: get exam1 old)
  get exam2      Zid et al. (2026), figshare 32193990, version 5: all files
  look exam1     the form of the files: columns, numbers of rows, numbers of different values, smallest and largest value, missing values. No names of people, and nothing about which choice follows what
  look exam2     the same
  look inside    exam 2 comes as Matlab and Python files: the same about what lies inside the files of experiments 1, 3 and 4. Needs Python with scipy, h5py and pandas (~/.venvs/read, an environment of its own)
  bring exam1    -> data-raw/p4_exam1.csv. Checks first that 862 people and their blocks are there: 76 people with 3 blocks of 150, 786 with five of 150. Then the authors' own exclusion, as the registration says: blocks with more than
                 15 missed trials of 150 are left out (Eckstein et al., 2026, Methods: 24 blocks). It writes only if 862 people, 4,134 blocks and 617,871 choices are left, the numbers of the paper
  bring exam2    -> data-raw/p4_exam2.csv: experiments 1, 3 and 4. Needs scipy (~/.venvs/read). Written on December 30, 2026, after "look inside" (output/p4/look_exam2_inside.txt: names of the parts and sizes) and before Test 3 was scored
  list blind     Test 5 (Chavez-Sanchez et al., 2026, Scientific Data, 10.1038/s41597-026-06662-0; Mendeley Data 2pw2m39yct, version 1, the version that the paper cites): the names and sizes of its files, nothing else. Only after
                 everything else is scored
  get blind      only the 59 choice files (s-01/IGT.csv to s-59/IGT.csv) and dataset-description.txt. The EEG files and the files about the people (participants, obstetrics, substance use) stay where they are. Only after the first test
                 of the Minitaur paper is scored (script 102; output/p4/score/3_h8.txt), because script 103 asks for that file, and only after the registration of NOVA's match on these 59 people (its address in
                 output/nova_rematch/registration.txt, committed): its rules must stand before anybody here has the data (Alejandro, December 31, 2026)
  look blind     the form of the 59 files together: names of the columns, numbers of rows, which columns count the trials. The values themselves are shown only for a column whose name says deck, choice, card, win, loss, block or trial, and only
                 if they are codes (at most six) or amounts (at most 40, all multiples of 5). For every other column it says only if there are numbers or words, also if a column holds one value for a whole person. Of empty cells it says only that there are some. The description is not shown:
                 its authors may tell a result there. No counts, no order, no ranges, nothing about a person: how people chose is not seen before the scoring
  bring blind    to be written after "look blind", before the scoring -> data-raw/p4_blind.csv for script 103: subj, trial, choice (1 to 4; empty = no choice), win, loss. It may only rename and copy
                 Published exclusions: 66 people took part, and those who reported a psychological, neurological or psychiatric condition were left out by the authors; the 59 files are the people who stayed. So nobody is left out here,
                 and the registered rule of script 103 follows: fewer than 80% valid choices
The common form: person, options, round, trial, choice (1 to options; empty = missed), outcome (empty = not shown), free (1), left (empty: nobody is told)
Exam 1: a choice that was not made has no action, or an action outside 0 to 3, and no points. It becomes an empty choice with an empty outcome. Blocks are rounds, in the order of their numbers. The step stops and writes nothing if
             a trial without an action from 0 to 3 has points, if one of the four actions never occurs (then the options may be counted from 1), if a trial has an action but 0 points, or if the points are not the ones
             that the file lists for the chosen option, or it lists none (then we decide what it is, write it here and commit it first)
Exam 2 (Zid et al., 2026, Nature Communications, 10.1038/s41467-026-75773-4): the main trials only; the practice trials are marked in the files or stand apart. The options are counted from 0 in the files. It writes only if every trial
             has a choice of an option that exists and an outcome of 0 or 1, if the trials stand in the order of their numbers, if the chance of the chosen option is the one that the file lists for that option, and if the people are
             those of the paper (258, 270 and 50 + 50 + 50)
             Left out, 1: the authors' own exclusion, as the registration says: people who chose one option in all main trials (Methods: 4, 1 and 3 people, left out of the analyses with models). In the files it is 4, 1 and 1
             (or more, if a record out of order was one of them); the rule is applied as it is written in the paper, and both numbers are printed
             Left out, 2: copies. The time stamps of the files repeat in blocks (in the three-option game of experiment 4, 600 of 15,000), so some records stand there twice, perhaps under two names. A record with the same
             time stamps, or the same choices and outcomes from the first to the last trial, as an earlier one is a copy and is left out: a person must not be judged by a model that was fitted to the same record. It stops if
             two records share more than 30 time stamps and are no copies
             Out of order: in some records the numbers of the trials do not rise. Then rows that stand twice (same number, same time stamp) are left out, and the clock gives the order. If the numbers still do not rise, the record
             is no single session and is left out. It stops if there are more than three of those
             Left out, 3: the registration takes first sessions only. If somebody took part twice with the same number of options, the later record is left out (the clock says which). Somebody who took part with different numbers of options is one person
             in the scoring (script 132 adds up what belongs to one name), so both records get the same name. Names are new numbers; nothing else about a person is read or kept
Changed December 30, 2026, after the download, when only the form of the file was known (number of rows, columns, sizes of blocks; output/p4/look_exam1.txt) and before Test 1 was scored:
  the block of 50   The public page says that 786 people played one block of 50 trials and then five blocks of 150. The block of 50 was the training block (Methods of the paper) and is not in version 2. The registration takes the older
                    file only if version 2 lacks the 862 people or the columns; it has both, so it is used. This script had stopped there: its check was stricter than the registration
  24 blocks         The first version of this script did not know the authors' exclusion of blocks, which stands in the Methods. The registration says that published exclusions come first
  exam 2 stopped    The first run of "bring exam2" stopped on December 30, 2026, 14:35 (logs of the queue, away_3): records out of order, 6 people who played the same game twice, and 1 person in experiment 4 who chose one option, where the
                    paper has 3. The rules for the first two were added after that. Nothing about choices was seen apart from the number of people who chose one option
  seen too early    Before it stopped, it printed how often each of the four options was chosen in the whole file. Nobody asked for that, and it was seen before Test 1 was scored; the paper says so. It no longer prints it
                    (outside audit, Gemini)
Every download is logged with date, size and SHA-256 in data-raw/download_log.txt and in output/p4/exam_data.txt, which is committed.

  python3 scripts/133_p4_new_games.py get exam1          # from the project folder. Needs curl. All steps need only Python 3
"""
import collections, csv, datetime, glob, hashlib, importlib.util, os, re, subprocess, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RAW = os.path.join(ROOT, "data-raw"); P4 = os.path.join(ROOT, "output", "p4"); LOG = os.path.join(P4, "exam_data.txt")
s_ = importlib.util.spec_from_file_location("getdata", os.path.join(HERE, "82_get_loss_data.py")); G = importlib.util.module_from_spec(s_); s_.loader.exec_module(G)
FOLDER = {"exam1": os.path.join(RAW, "eckstein_2026"), "exam2": os.path.join(RAW, "zid_2026"), "blind": os.path.join(RAW, "chavez_2026")}; COLUMNS = ("person", "options", "round", "trial", "choice", "outcome", "free", "left"); NEW, OLD = "openSourceRawDataset_v2.csv", "openSourceRawDataset.csv"
FOUR = "Experiment4_data/Experiment2/cardBandit{}arm.mat"; EXAM2 = [("experiment 1", "singleiti_202203011023_lightweight.mat", 2, 258), ("experiment 3", "Experiment3_data/volatilityLMH_newstates2025.mat", 3, 270)] + [("experiment 4", FOUR.format(K), K, 50) for K in (2, 3, 4)]; ONE_OPTION = {"experiment 1": 4, "experiment 3": 1, "experiment 4": 3}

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
BLIND = "https://data.mendeley.com/public-api/datasets/2pw2m39yct"
def blind_files():
    """[(path, entry)] of version 1, from the public list of Mendeley Data."""
    left = ["/".join(x) for x in SCORED if not os.path.exists(os.path.join(P4, *x))]
    if left: sys.exit("The blind data come last. Still to score: " + ", ".join(left))
    try: folders = G.api(f"{BLIND}/folders/1"); up = {x["id"]: (x["name"], x.get("parent_id")) for x in folders}; files = [(w, x) for w in ["root", *up] for x in G.api(f"{BLIND}/files?folder_id={w}&version=1")]
    except (G.Failed, KeyError, TypeError) as e: sys.exit(f"The list could not be read ({e}). Open https://data.mendeley.com/datasets/2pw2m39yct/1 in the browser and look at the names there; download nothing yet.")
    def path(w): return "" if w not in up else path(up[w][1]) + up[w][0] + "/"
    return [(path(w) + (x.get("filename") or x.get("name") or "?"), x) for w, x in files]
def list_blind():
    out = [f"Files of Mendeley Data 2pw2m39yct, version 1, {datetime.datetime.now():%Y-%m-%d %H:%M}: names and sizes only"] + sorted(f"{p}  {(x.get('content_details') or {}).get('size', x.get('size', 0)):,} bytes" for p, x in blind_files()); print("\n".join(out)); f = os.path.join(P4, "files_blind.txt"); open(f, "w").write("\n".join(out) + "\n"); print("->", os.path.relpath(f, ROOT))
def get_blind():
    """The 59 choice files and the description, each with the checksum that Mendeley gives. What is there already is kept, if it is whole."""
    small_law_first(); h8 = os.path.join(P4, "score", "3_h8.txt")
    if not os.path.exists(h8) or not re.search(r"H8\. .* z = -?[\d.]+: H8 (holds|does not hold)", open(h8).read()): sys.exit("The first test of the Minitaur paper (script 102, score) comes before the blind data.")
    r = os.path.join(ROOT, "output", "nova_rematch", "registration.txt")
    if not os.path.exists(r) or not re.fullmatch(r"https://osf\.io/[a-z0-9]{5}", open(r).read().strip()) or not committed(r): sys.exit("NOVA's match on the 59 people is registered first: its address belongs into output/nova_rematch/registration.txt, committed.")
    F = dict(blind_files()); want = [f"s-{i:02d}/IGT.csv" for i in range(1, 60)]; gone = [p for p in want + ["dataset-description.txt"] if p not in F]
    if gone or sum(p.endswith("IGT.csv") for p in F) != 59: sys.exit(f"The list is not the one of output/p4/files_blind.txt: {len(gone)} files are missing{', for example ' + gone[0] if gone else ''}. Nothing was downloaded.")
    to = FOLDER["blind"]; os.makedirs(to, exist_ok=True)
    for p in want + ["dataset-description.txt"]:
        d = F[p].get("content_details") or {}; url, sha = d.get("download_url"), (d.get("sha256_hash") or "").strip().lower(); out = os.path.join(to, p.replace("/IGT", ""))
        if not url or not sha: sys.exit(f"Mendeley gives no address or no checksum for {p}. Nothing more was downloaded. Show this to Claude.")
        if os.path.exists(out) and G.digest(out) == sha: continue
        G.curl(url, out + ".part")
        if G.digest(out + ".part") != sha: os.remove(out + ".part"); sys.exit(f"{p} arrived damaged: its checksum is not the one that Mendeley gives. Start this step again.")
        os.replace(out + ".part", out); note(out, "https://data.mendeley.com/datasets/2pw2m39yct/1", "CC BY 4.0, version 1")
    print(f"{len(glob.glob(os.path.join(to, 's-*.csv')))} choice files are there. Nothing was opened.")
OPEN = ("deck", "mazo", "baraja", "carta", "card", "choice", "chosen", "selec", "elec", "elig", "decis", "win", "won", "gain", "gan", "reward", "premio", "loss", "lose", "lost", "perd", "penal", "punish", "castigo", "pago", "pay", "block", "bloque", "trial", "ensayo", "round", "ronda", "response", "respuesta", "option", "opcion", "key", "tecla", "button", "boton")
SHUT = ("total", "credit", "saldo", "acum", "accum", "balance", "score", "punt", "time", "tiempo", "sample", "muestra", "eeg", "loan", "prest", "deuda", "debt", "count", "left", "rest", "sum", "net", "resultado", "result", "latenc", "durac", "reac", "react", "date", "fecha", "hora", "final", "cum", "running", "neto", "neta", "money", "dinero", "bank", "banco", "cash", "efectivo", "caja", "earn")
def look_blind():
    import unicodedata
    plain = lambda k: "".join(c for c in unicodedata.normalize("NFD", k.lower()) if not unicodedata.combining(c)); there = os.path.join(FOLDER["blind"], "dataset-description.txt"); files = sorted(glob.glob(os.path.join(FOLDER["blind"], "s-*.csv"))); len(files) == 59 and os.path.exists(there) or sys.exit(f"{len(files)} of 59 files are there, or the description is missing. First: get blind")
    out = []; say = lambda s="": (out.append(s), print(s)); say(f"The form of the 59 choice files of Test 5, {datetime.datetime.now():%Y-%m-%d %H:%M}. No counts, no order, no ranges, nothing about a person"); T, heads, seps, marks = [], collections.Counter(), collections.Counter(), collections.Counter()
    for f in files:
        raw = open(f, "rb").read()
        try: text = raw.decode("utf-8-sig"); marks["utf-8"] += 1
        except UnicodeDecodeError: text = raw.decode("latin-1"); marks["not utf-8, read as latin-1"] += 1
        head = text.splitlines()[0]; sep = max(",;\t", key=head.count); rows = [r for r in csv.reader(text.splitlines(), delimiter=sep) if any(c.strip() for c in r)]; seps[{",": "comma", ";": "semicolon", "\t": "tab"}[sep]] += 1; names = tuple(c.strip() for c in rows[0])
        if any(number(c.replace(",", ".")) is not None for c in names): heads[None] += 1          # no line with names: its first line is a person's first choice and is not shown
        else: heads[names] += 1; T.append((names, rows[1:]))
    count = lambda c: ", ".join(f"{k} ({n} files)" for k, n in c.most_common()); say("\nSeparator: " + count(seps) + ". Text: " + count(marks))
    if heads[None]: say(f"{heads[None]} files have no line with names. Nothing of them is shown")
    del heads[None]
    if not heads: sys.exit("No file has a line with names. Nothing more is shown. Tell Claude.")
    say(f"{len(heads)} kinds of first line"); top = heads.most_common(1)[0][0]; say(f"  the columns of {heads[top]} files: " + " | ".join(top)); others = {k for h in heads for k in h if len(h) > 1} - set(top); say("  names that only other files have: " + ", ".join(sorted(others)[:20])) if others else None
    T = [rows for names, rows in T if names == top]; say("Rows below the first line: " + count(collections.Counter(len(t) for t in T)))
    if any(len(r) != len(top) for t in T for r in t): say("Some rows have more or fewer cells than the first line")
    for i, k in enumerate(top):
        C = [[r[i].strip() if i < len(r) else "" for r in t] for t in T]; vals = {x for c in C for x in c}; empty = "" in vals; vals -= {""}; nums = {x: number(x.replace(",", ".")) for x in vals}; words = [x for x in vals if nums[x] is None]; whole = bool(vals) and not words and all(v == int(v) for v in nums.values()); V = [[nums.get(x) for x in c] for c in C if len(c) > 1]
        steps = [[a is not None and b is not None and b == a + 1 for a, b in zip(v, v[1:])] for v in V]; up = steps and all(all(x) for x in steps); again = steps and all(x.count(False) == 1 and v[0] in (0, 1) and v[x.index(False) + 1] == v[0] for x, v in zip(steps, V)); p = plain(k); parts = re.split(r"[^a-z]+", p)
        s = f"  {k[:30] or '(no name)':30s} " + ("whole numbers" if whole else "numbers, not all whole" if vals and not words else "words" if vals and len(words) == len(vals) else "words and numbers" if vals else "all empty"); person = sum(len(set(c) - {""}) == 1 for c in C) > len(C) / 2 and len(vals) > 1; show = not person and any(w in p for w in OPEN) and not any(w in parts or (len(w) > 3 and w in p) for w in SHUT) and (len(vals) <= 6 or whole and len(vals) <= 40 and all(v % 5 == 0 for v in nums.values()))
        if up: s += "; counts up by one in every file"
        elif again: s += "; counts up by one in every file, and begins again once"
        elif vals and show: s += ": " + ", ".join(sorted(vals, key=lambda x: (nums[x] is None, nums[x] or 0, x)))
        elif vals: s += "; the values are not shown"
        say(s + ("; some cells are empty" if empty and vals else ""))
    say("\ndataset-description.txt is there. It is not shown here, because its authors may tell a result in it")
    f = os.path.join(P4, "look_blind.txt"); open(f, "w").write("\n".join(out) + "\n"); print("->", os.path.relpath(f, ROOT))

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

INSIDE = ("all_sub_2ab.pickle", "singleiti_202203011023_lightweight.mat", "Experiment3_data/volatilityLMH_newstates2025.mat", "Experiment4_data/Experiment2/cardBandit2arm.mat", "Experiment4_data/Experiment2/cardBandit3arm.mat", "Experiment4_data/Experiment2/cardBandit4arm.mat")
def inside():
    """What lies inside the Matlab and Python files: names of the parts, sizes, number of different values, and the values themselves only where they are at most 14 whole numbers (codes). No ranges, no order, no counts of a
    value, no names of people: a part may be a result, such as somebody's points, and that must not be seen before the scoring."""
    import pickle, re
    import h5py, numpy as np, pandas as pd, scipy.io
    out = []; say = lambda s="": (out.append(s), print(s)); say(f"Inside the files, exam2, {datetime.datetime.now():%Y-%m-%d %H:%M}. No names of people; nothing about which choice follows what")
    asked = set(); moved = getattr(__import__("pandas.compat.pickle_compat", fromlist=["x"]), "_class_locations_map", {})          # where older versions of pandas had these parts
    good = {"numpy": {"ndarray", "dtype", "_reconstruct", "scalar", "_frombuffer"}, "builtins": {"slice", "set", "object", "range", "bytearray"}, "__builtin__": {"slice", "set", "object", "bytearray"}, "collections": {"OrderedDict", "defaultdict"}, "copy_reg": {"_reconstructor"}, "copyreg": {"_reconstructor"},
            "_codecs": {"encode"}, "datetime": {"datetime", "date", "timedelta"}, "pandas": {"NA", "DataFrame", "Series", "Index", "RangeIndex", "Int64Index", "Float64Index", "MultiIndex", "DatetimeIndex", "BlockManager", "SingleBlockManager", "_unpickle_block", "new_block", "_new_Index", "_new_DatetimeIndex", "_unpickle_timestamp",
            "__pyx_unpickle_NDArrayBacked", "NumpyExtensionArray", "PandasArray", "StringArray", "StringDtype", "Categorical", "CategoricalDtype", "DatetimeArray", "IntegerArray", "FloatingArray", "BooleanArray", "Int64Dtype", "Float64Dtype", "BooleanDtype"}}
    class Safe(pickle.Unpickler):          # a Python file can carry commands. Only the building blocks of tables are allowed
        def find_class(self, module, name):
            asked.add(f"{module}.{name}"); module, name = moved.get((module, name), (module, name)); top = module.split(".")[0]
            if name in good.get(top, ()) or module == "numpy.dtypes": return super().find_class(module, name)
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
    def named(keys):
        """[(key, what may be shown of it)]. Many names that differ only in their digits stand for people: they are counted together. A name that does not look like a column is not shown."""
        keys = list(keys); stem = lambda q: re.sub(r"\d+", "", str(q)); same = collections.Counter(map(stem, keys)); fine = lambda q: re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,39}", str(q)) and sum(c.isdigit() for c in str(q)) <= 3
        return [(q, "*" if same[stem(q)] > 5 else str(q) if fine(q) else "(a name that is not shown)") for q in keys]
    def part(R, k): return R.setdefault(k, dict(n=0, sizes=collections.Counter(), kinds=set(), vals=set(), empty=0, words=0))
    def walk(R, k, x, file=None, deep=0):
        """x: anything that a file can hold. R collects what is said about each part; the parts of people in a row are counted together."""
        if deep > 12: part(R, k)["kinds"].add("too deep"); return
        if isinstance(x, h5py.Group): [walk(R, f"{k}.{q_}" if k else q_, x[q], file, deep + 1) for q, q_ in named(q for q in x if q != "#refs#")]; return
        if isinstance(x, h5py.Dataset):
            text = x.attrs.get("MATLAB_class", b"") == b"char"
            if x.dtype == h5py.ref_dtype: p = part(R, k); p["n"] += 1; p["sizes"][x.shape] += 1; p["kinds"].add("cells"); [walk(R, k + "{}", file[r], file, deep + 1) for r in x[()].ravel() if r]; return
            x = "text" if text else np.asarray(x[()])
        if isinstance(x, pd.DataFrame): p = part(R, k); p["n"] += 1; p["sizes"][x.shape] += 1; p["kinds"].add("table"); [walk(R, f"{k}.{c_}", x[c].to_numpy(), file, deep + 1) for c, c_ in named(x)]; return
        if isinstance(x, pd.Series): walk(R, k, x.to_numpy(), file, deep + 1); return
        if isinstance(x, dict): p = part(R, k); p["n"] += 1; p["sizes"][(len(x),)] += 1; p["kinds"].add("named parts"); [walk(R, f"{k}.{'*' if len(x) > 40 else q_}", x[q], file, deep + 1) for q, q_ in named(x)]; return
        if isinstance(x, (list, tuple)) and any(isinstance(v, (list, tuple, dict, np.ndarray, pd.DataFrame, pd.Series)) for v in x): p = part(R, k); p["n"] += 1; p["sizes"][(len(x),)] += 1; p["kinds"].add("list"); [walk(R, k + "{}", v, file, deep + 1) for v in x]; return
        if isinstance(x, np.void) and x.dtype.names: [walk(R, f"{k}.{q_}", x[q], file, deep + 1) for q, q_ in named(x.dtype.names)]; return
        a = np.asarray(x); p = part(R, k); p["n"] += 1; p["sizes"][a.shape] += 1
        if a.dtype.names: p["kinds"].add("structure"); [walk(R, f"{k}.{q_}", v[q], file, deep + 1) for q, q_ in named(a.dtype.names) for v in a.ravel()]; return
        if a.dtype == object:
            p["kinds"].add("cells"); rest = []
            for v in a.ravel(): walk(R, k + "{}", v, file, deep + 1) if isinstance(v, (np.ndarray, np.void, list, tuple, dict, pd.DataFrame, pd.Series)) else rest.append(v)
            for v in rest:
                if v is None or pd.isna(v) is True: p["empty"] += 1
                elif not isinstance(v, (int, float, bool, np.number, np.bool_)): p["words"] += 1
            values(p, np.array([v for v in rest if isinstance(v, (int, float, bool, np.number, np.bool_)) and v == v], float)); return
        p["kinds"].add(str(a.dtype) if a.dtype.kind in "biufc" else "text")
        if a.dtype.kind in "biuf": values(p, a.astype(float).ravel())
        else: p["words"] += a.size
    def values(p, v):
        p["empty"] += int(np.isnan(v).sum()); v = v[~np.isnan(v)]
        if len(p["vals"]) < 20000: p["vals"].update(np.unique(v).tolist())
    private = lambda k: any(w in k.lower() for w in ("id", "subj", "partic", "worker", "prolific", "name", "ip", "mturk", "sona", "email", "user", "anon"))
    for f in INSIDE:
        g = os.path.join(FOLDER["exam2"], f); asked.clear(); say(f"\n{f}  ({os.path.getsize(g):,} bytes)"); R = {}
        try:
            if f.endswith(".pickle"):
                try:
                    with open(g, "rb") as h: x = Safe(h, encoding="latin1").load()
                finally: say("  built from: " + ", ".join(sorted(asked)[:14]))
                walk(R, "all", x)
            elif open(g, "rb").read(10) == b"MATLAB 7.3" or h5py.is_hdf5(g):
                with h5py.File(g, "r") as h: walk(R, "", h, h)
            else: x = {k: v for k, v in scipy.io.loadmat(g, squeeze_me=True).items() if not k.startswith("__")}; [walk(R, k_, x[k]) for k, k_ in named(x)]
        except Exception as e: say(f"  could not be read to the end: {type(e).__name__}: {str(e)[:300]}")
        for k, p in list(R.items())[:400]:
            d = len(p["vals"]); whole = all(v == int(v) for v in p["vals"] if abs(v) != float("inf")); sizes = ", ".join(" x ".join(map(str, s)) or "one value" for s, _ in p["sizes"].most_common(4)) + (f" and {len(p['sizes']) - 4} other sizes" if len(p["sizes"]) > 4 else "")
            say(f"  {k[:60]:60s} {p['n']:>6,} times; {sizes}; {'/'.join(sorted(p['kinds']))}" + (f"; {d if d < 20000 else 'very many'} different {'whole numbers' if whole else 'numbers, not all whole'}" if d else "") + (": " + ", ".join(f"{v:g}" for v in sorted(p["vals"])) if 0 < d <= 14 and whole and not private(k) else "") + (f"; {p['empty']:,} empty" if p["empty"] else "") + (f"; {p['words']:,} are words" if p["words"] else ""))
        if len(R) > 400: say(f"  and {len(R) - 400} more parts")
    f = os.path.join(P4, "look_exam2_inside.txt"); 
    with open(f + ".part", "w") as h: h.write("\n".join(out) + "\n")
    os.replace(f + ".part", f); print("->", os.path.relpath(f, ROOT))

def write(rows, what, lines):
    f = os.path.join(RAW, f"p4_{what}.csv")
    if os.path.exists(f): sys.exit(f"{os.path.relpath(f, ROOT)} is there already.")
    with open(f + ".part", "w", newline="") as h: w = csv.writer(h); w.writerow(COLUMNS); w.writerows(rows)
    os.replace(f + ".part", f); lines += [f"{len(rows):,} rows, SHA-256 {G.digest(f)}"]; print("\n".join(lines)); open(LOG, "a").write(f"{datetime.datetime.now():%Y-%m-%d %H:%M}  data-raw/p4_{what}.csv written\n" + "".join(f"    {x}\n" for x in lines)); print("->", os.path.relpath(f, ROOT))
def in_order(P):
    """{person: {round: [(trial, choice, outcome)]}} -> rows, rounds and trials counted from 1 in the order of their numbers."""
    for i, w in enumerate(sorted(P), 1):
        for r, b in enumerate(sorted(P[w]), 1):
            t = sorted(P[w][b], key=lambda x: x[0]); len({x[0] for x in t}) == len(t) or sys.exit("A trial is there twice. Nothing was written. Show this to Claude.")
            for j, (_, K, c, y) in enumerate(t, 1): yield [f"p{i:04d}", K, r, j, c, y, 1, ""]
def bring1():
    f = [x for x in (os.path.join(FOLDER["exam1"], n) for n in (NEW, OLD)) if os.path.exists(x)]; f = f[0] if f else sys.exit("Get the file first: get exam1"); P = {}; made = none = zero = other = odd = listed = bare = far = 0; seen = collections.Counter()
    with open(f, newline="", encoding="utf-8-sig") as h:
        r = csv.DictReader(h); need = ("s_id", "block", "trial_id", "action", "reward", "payout_0", "payout_1", "payout_2", "payout_3"); miss = [c for c in need if c not in (r.fieldnames or [])]
        if miss: sys.exit(f"{os.path.basename(f)} has no column {', '.join(miss)}. Its columns: {', '.join(r.fieldnames or [])}")
        for x in r:
            a, y = number(x["action"] or ""), number(x["reward"] or ""); ok = a in (0, 1, 2, 3); seen[x["action"]] += 1; odd += not ok and bool(y); lost = ok and not y; zero += lost; listed += bool(lost and number(x[f"payout_{int(a)}"] or "")); ok = ok and not lost; made += ok; none += not ok
            pay = number(x[f"payout_{int(a)}"] or "") if ok else None; bare += ok and pay is None; other += pay is not None and abs(pay - y) > .5; far += ok and not 1 <= y <= 100
            P.setdefault(x["s_id"], {}).setdefault(place(x, "block"), []).append((place(x, "trial_id"), 4, int(a) + 1 if ok else "", f"{y:g}" if ok else ""))
    kinds = collections.Counter(tuple(len(b[k]) for k in sorted(b)) for b in P.values()); lines = [f"exam 1 from {os.path.basename(f)}: {len(P)} people; {made:,} choices, {none:,} trials without one ({zero:,} of them have an action but no points, and {listed:,} of these list more than 0 points for that option); {other:,} choices whose points are not the ones listed for that option, {bare:,} choices for which none are listed", "actions that occur in the file: " + ", ".join(repr(k) for k in sorted(seen)[:12]), "blocks of trials for one person: " + "; ".join(f"{n} people {' + '.join(map(str, k))}" for k, n in kinds.most_common(8))]
    if len(P) != 862 or kinds.get((150,) * 3) != 76 or kinds.get((150,) * 5) != 786 or any(sorted(b) != list(range(1, len(b) + 1)) for b in P.values()): print("\n".join(lines)); sys.exit("This is not the form that was seen on December 30, 2026 (862 people: 76 with blocks 1 to 3, 786 with blocks 1 to 5, 150 trials in each). Nothing was written. Show this to Claude.")
    lines.append("the block of 50 trials that the public page names for 786 people was a training block (Methods of the paper) and is not in this file")
    why = [t for t, bad in ((f"{odd:,} trials have points but no action from 0 to 3", odd), ("not every action from 0 to 3 occurs: are the options counted from 1?", not {0, 1, 2, 3} <= {number(k or "") for k in seen}), (f"{zero:,} trials have an action but no points", zero), (f"{other:,} choices have other points than the ones listed for that option", other), (f"{bare:,} choices have no points listed for that option", bare), (f"{far:,} choices have points outside 1 to 100", far)) if bad]
    if why: print("\n".join(lines)); sys.exit("Nothing was written: " + "; ".join(why) + ". Show this to Claude. The decision goes into this script and is committed before the step runs again.")
    left_out = 0          # the authors' own exclusion
    for w in P:
        for b in [b for b, t in P[w].items() if sum(x[2] == "" for x in t) > 15]: del P[w][b]; left_out += 1
    P = {w: b for w, b in P.items() if b}; blocks = sum(map(len, P.values())); kept = sum(x[2] != "" for b in P.values() for t in b.values() for x in t); lines.append(f"left out by the authors' rule: {left_out} blocks with more than 15 missed trials of 150; {len(P)} people, {blocks:,} blocks and {kept:,} choices are left (the paper: 862, 4,134 and 617,871)")
    if (len(P), blocks, kept) != (862, 4134, 617871): print("\n".join(lines)); sys.exit("These are not the numbers of the paper. Nothing was written. Show this to Claude.")
    write(list(in_order(P)), "exam1", lines)
def bring2():
    import numpy as np, scipy.io
    def one(v):
        """The single value in a box of boxes, as scipy gives it."""
        while isinstance(v, np.ndarray) and v.size == 1: v = v.ravel()[0]
        return v
    def real(v): v = one(v); return float(v) if isinstance(v, (int, float, np.number, np.bool_)) and v - v == 0 else None
    rising = lambda a: all(q > p for p, q in zip(a, a[1:])); name_ = lambda x: str(one(np.atleast_1d(one(x["header"]) if x["header"].size == 1 else x["header"])["workerid"])).strip(); back = 0
    records, lines, bad, order, broken = [], [], [], [], 0
    for exp, file, K, people in EXAM2:
        T = np.atleast_1d(scipy.io.loadmat(os.path.join(FOLDER["exam2"], file), squeeze_me=True)["trials"]); n = odd = gaps = wrong = unlisted = practice = long_ = short = turned = 0; chosen = set()
        for x in T:
            t = np.atleast_1d(one(x["trials"]) if x["trials"].size == 1 else x["trials"])
            if "practice" in t.dtype.names:
                kind = [real(v) for v in t["practice"]]; main_ = np.array([k == 0 for k in kind], bool); practice += int((~main_).sum()); t = t[main_]
                if any(k not in (0, 1) for k in kind): bad.append(f"{exp}, {K} options: a trial is marked neither as practice nor as main")
            at, c, y = ([real(v) for v in t[k]] for k in ("trial_index", "choice", "reward")); ok = [a is not None and b in range(K) and w in (0, 1) for a, b, w in zip(at, c, y)]; odd += len(ok) - sum(ok); n += len(ok)
            if not ok: bad.append(f"{exp}, {K} options: a person without main trials")
            if not all(ok) or not ok: continue
            stamp = [real(v) for v in t["array_on_t"]]
            if not rising(at):          # out of order: the clock decides
                there_ = set(); way = [i for i, q in enumerate(zip(at, stamp, c, y)) if q[1] is None or q not in there_ and not there_.add(q)]; twice_ = len(at) - len(way); way = way if rising([at[i] for i in way]) else sorted(way, key=lambda i: stamp[i]) if None not in stamp else way; fine = rising([at[i] for i in way])
                order.append(f"{exp}, {K} options: {len(at)} rows, {len(set(at))} different trial numbers, {len(set(stamp))} different time stamps, {twice_} rows that stand twice: " + ("put in order (rows that stand twice left out, then the clock)" if fine else "no order can be found, left out")); broken += not fine
                if not fine: records.append(dict(exp=exp, K=K, who=name_(x), times=[min(v for v in stamp if v is not None)] if any(v is not None for v in stamp) else [None], rows=None)); continue
                t = t[way]; at, c, y = ([real(v) for v in t[k]] for k in ("trial_index", "choice", "reward")); stamp = [real(v) for v in t["array_on_t"]]
            long_ += len(at) > 300; short += max(300 - len(at), 0); back += any(None in (p, q) or q < p for p, q in zip(stamp, stamp[1:])); gaps += int(at[-1] - at[0]) + 1 - len(at); chosen |= set(c)
            before = None
            for k, p, v in zip(c, t["p_reward"], t["reward_seed"]): p, v = real(p), [real(q) for q in np.atleast_1d(v)]; turned += None not in v and before is not None and v != before and sorted(v) == sorted(before); before = None if None in v else v; none = p is None or len(v) != K or v[int(k)] is None; unlisted += none; wrong += not none and abs(p - v[int(k)]) > 1e-9
            records.append(dict(exp=exp, K=K, who=name_(x), times=stamp, rows=[(a, K, int(k) + 1, f"{v:g}") for a, k, v in zip(at, c, y)]))
        lines.append(f"{exp}, {K} options: {len(T)} people, {n:,} main trials ({practice:,} practice trials left out); {short:,} trials fewer than 300 for everybody ({gaps:,} of them inside a session: they are not in the file, and no empty trials are put in, because no model learns from a missed trial); for {unlisted:,} trials the file lists no chance of the chosen option; in {turned:,} trials the chances of the options changed places (options that swap places on the screen would do that in half of the trials or more)")
        for t, stop in ((f"{people} people were expected", len(T) != people), (f"{odd:,} trials without a choice that exists or an outcome of 0 or 1", odd), (f"{wrong:,} trials in which the chance is not the one listed for the chosen option", wrong), (f"for {unlisted:,} of {n:,} trials no chance is listed", unlisted > .01 * n), (f"{long_} people have more than the 300 main trials of the paper", long_), (f"in {turned:,} trials the chances of the options changed places, so the number of an option may be a place on the screen", turned > .2 * n), ("an option was never chosen by anybody", chosen != set(map(float, range(K)))), ("a person has no name", any(r["who"].lower() in ("", "[]", "none", "nan", "na", "null", "anonymous") for r in records if (r["exp"], r["K"]) == (exp, K)))):
            if stop: bad.append(f"{exp}, {K} options: {t}")
    alone = lambda r: r["rows"] is not None and len({x[2] for x in r["rows"]}) == 1; found = collections.Counter(r["exp"] for r in records if alone(r)); lines.append("chose one option in all main trials, left out as in the paper: " + ", ".join(f"{e} {found[e]} (paper {k})" for e, k in ONE_OPTION.items()))
    lines += [f"trials out of order in one record. {q}" for q in order]
    if broken > 3: bad.append(f"{broken} records in which no order can be found")
    keep, copies, by_time = [], collections.Counter(), {}
    for r in records:          # copies, by content
        if r["rows"] is None: keep.append({**r, "rows_": None}); continue
        r["rows_"] = (r["K"], tuple(x[2:] for x in r["rows"])); stamps = collections.Counter(by_time[(r["K"], v)] for v in r["times"] if v is not None and (r["K"], v) in by_time); i, shared = stamps.most_common(1)[0] if stamps else (None, 0); same = shared >= .9 * len(r["rows"]) or any(q["rows_"] == r["rows_"] for q in keep if q["rows"] is not None and not alone(q))
        if same: copies[r["exp"], r["K"]] += 1; continue
        if shared > 30: bad.append(f"{r['exp']}, {r['K']} options: two records share {shared} time stamps and are no copies")
        for v in r["times"]: by_time.setdefault((r["K"], v), len(keep))
        keep.append(r)
    lines.append("copies of a record that stands there already, left out: " + (", ".join(f"{n} in {e} with {K} options" for (e, K), n in copies.items()) or "none")); uses = collections.Counter((r["who"], r["exp"], r["K"]) for r in keep)
    lines.append(f"{sum(n > 1 for n in uses.values())} people played the same game of one experiment more than once (counted among the records of people who had taken part before)")
    spans = {}; [spans.setdefault((r["who"], r["K"]), []).append((min(v for v in r["times"] if v is not None), max(v for v in r["times"] if v is not None))) for r in keep if any(v is not None for v in r["times"])]; pairs = [(a, b) for q in map(sorted, spans.values()) for a, b in zip(q, q[1:])]
    lines.append(f"of the {len(pairs)} pairs of sessions of one person with the same number of options, {sum(b[0] < a[1] for a, b in pairs)} overlap in time; {back} records whose numbers rise have a clock that goes back or is missing")
    if sum(b[0] < a[1] for a, b in pairs) > 2 or back > 3: bad.append("too many sessions of one name overlap in time, or too many clocks go back")
    if max(uses.values(), default=0) > 3: bad.append("one name stands for more than three records of the same game: is it a name?")
    clock = all(r["times"][0] and r["times"][0] > 1e12 for r in keep); keep = sorted(keep, key=lambda r: r["times"][0]) if clock else keep; P, twice = {}, 0; there = set()
    for r in keep:
        again = (r["who"], r["K"]) in there; there.add((r["who"], r["K"])); twice += again
        if not again and r["rows"] is not None and not alone(r): P.setdefault(r["who"], {})[r["K"]] = r["rows"]
    if twice and not clock: bad.append(f"{twice} people took part before with the same number of options, and the files do not say when")
    few = [(w, K) for w, b in P.items() for K, t in b.items() if len(t) < 240]
    for w, K in few: del P[w][K]
    P = {w: b for w, b in P.items() if b}; lines.append(f"fewer than 80% of the 300 main trials, left out as registered: {len(few)}")
    if twice > 10: bad.append(f"{twice} people took part before with the same number of options: too many to be true")
    lines.append(f"{twice} records of people who had taken part before with the same number of options, left out (the order is {'that of the clock' if clock else 'that of the experiments in the paper'}); {sum(len(b) > 1 for b in P.values())} people took part with several numbers of options"); lines.append(f"left: {len(P)} people, " + ", ".join(f"{sum(K in b for b in P.values())} with {K} options" for K in (2, 3, 4)) + f", {sum(len(t) for b in P.values() for t in b.values()):,} choices")
    if bad: print("\n".join(lines)); sys.exit("Nothing was written: " + "; ".join(dict.fromkeys(bad)) + ". Show this to Claude. The decision goes into this script and is committed before the step runs again.")
    write(list(in_order(P)), "exam2", lines)
def main():
    a = sys.argv[1:]
    if a == ["list", "blind"]: list_blind(); return
    if a == ["look", "inside"]: inside(); return
    if a[1:] == ["blind"] and a[0] in ("get", "look"): committed(os.path.abspath(__file__)) or sys.exit("Commit this script first."); (get_blind if a[0] == "get" else look_blind)(); return
    if a == ["bring", "blind"]: sys.exit("The reader is written after look blind.")
    if len(a) < 2 or a[0] not in ("get", "look", "bring") or a[1] not in ("exam1", "exam2"): sys.exit("Say get, look or bring, and then exam1 or exam2; or list, get or look, and then blind.")
    if a[0] == "get": get(a[1], "old" in a[2:])
    elif a[0] == "look": look(a[1])
    else: small_law_first(); committed(os.path.abspath(__file__)) or sys.exit("Commit this script first."); (bring1 if a[1] == "exam1" else bring2)()
if __name__ == "__main__": main()
