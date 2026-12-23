#!/usr/bin/env python3
"""Paper 4: structure check of the new downloads in data-raw/.

It prints file names, sizes, column names, row counts and counts of distinct values, so we can see whether each
data set has what paper 4 needs (one row per trial, a participant column, the choice, the outcome, and for Witte et
al. a session and a task column). It prints no participant IDs and no outcomes. Only task-structure columns with
12 values or fewer show their values (for example choices 1-4, sessions 1-2, task names). README, codebook and
description files that are plain text are printed, because they describe the data. Nothing is changed or copied.

Run it from the project folder (Python 3 standard library; scipy only for MATLAB files). For MATLAB files, make a
small environment once:  python3 -m venv ~/.venvs/datacheck && ~/.venvs/datacheck/bin/pip install scipy h5py
and run the script with ~/.venvs/datacheck/bin/python instead of python3.
    python3 scripts/71_check_downloads.py              # folders in data-raw/ changed on or after 2026-12-20
    python3 scripts/71_check_downloads.py NAME ...     # only the named folders in data-raw/
It writes output/download_check.txt.
"""
import csv, datetime, io, json, os, re, sys, zipfile
import xml.etree.ElementTree as ET

ROOT, OUT = "data-raw", os.path.join("output", "download_check.txt")
SINCE = datetime.datetime(2026, 12, 20).timestamp()
MAX_BYTES = 200 * 1024 * 1024
ID = re.compile(r"(^id$|_id$|^id_|sub|participant|worker|prolific|pid|subject|user)", re.I)
STRUCT = re.compile(r"(choice|choose|option|arm|deck|bandit|session|task|block|cond|version|horizon|forced|free|"
                    r"trial|game|round|schedule|context|feedback|valence|type|stage|phase|order)", re.I)
DOC = re.compile(r"(readme|codebook|description|dictionary|variables|info)", re.I)
lines = []
def say(s=""):
    lines.append(s); print(s)

def size(n):
    for u in ("B", "kB", "MB", "GB"):
        if n < 1024: return f"{n:.0f} {u}"
        n /= 1024
    return f"{n:.1f} TB"

def describe_table(rows_iter, header, where):
    cols = {h: set() for h in header}
    nrow = 0
    for r in rows_iter:
        nrow += 1
        for h, v in zip(header, r):
            s = cols[h]
            if len(s) < 200001: s.add(v.strip() if isinstance(v, str) else v)
    say(f"    {nrow} rows x {len(header)} columns")
    for h in header:
        vals = cols[h]; n = len(vals)
        missing = sum(1 for v in vals if v in ("", "NA", "NaN", "nan", None))
        tag = ""
        if ID.search(h or ""):
            tag = "  [participant-like column: values not shown]"
        elif STRUCT.search(h or "") and n <= 12:
            tag = "  values: " + ", ".join(sorted(map(str, vals)))
        elif STRUCT.search(h or ""):
            nums = []
            for v in vals:
                try: nums.append(float(v))
                except (TypeError, ValueError): pass
            if nums and len(nums) == n - missing:
                tag = f"  range {min(nums):g} to {max(nums):g}"
        say(f"      - {h!r}: {n} distinct{' (has missing)' if missing else ''}{tag}")

def check_csv(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        head = f.read(65536); f.seek(0)
        try: dialect = csv.Sniffer().sniff(head, delimiters=",;\t|")
        except csv.Error: dialect = csv.excel
        r = csv.reader(f, dialect)
        header = next(r, [])
        if len(header) < 2:
            say(f"    one column or not a table; {1 + sum(1 for _ in r)} lines"); return
        describe_table(r, header, path)

def check_xlsx(path):
    z = zipfile.ZipFile(path)
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    for i, sh in enumerate(wb.find("m:sheets", ns).findall("m:sheet", ns), start=1):
        name = sh.get("name"); p = f"xl/worksheets/sheet{i}.xml"
        if p not in z.namelist(): say(f"    sheet {name!r}: not found"); continue
        x = ET.fromstring(z.read(p))
        dim = x.find("m:dimension", ns)
        rows = x.find("m:sheetData", ns).findall("m:row", ns)
        hdr = []
        if rows:
            for c in rows[0].findall("m:c", ns):
                v = c.find("m:v", ns)
                t = v.text if v is not None else ""
                hdr.append(shared[int(t)] if c.get("t") == "s" and t else t)
        say(f"    sheet {name!r}: {len(rows)} rows, range {dim.get('ref') if dim is not None else '?'}")
        say(f"      header: {hdr}")

def check_json(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        d = json.load(f)
    def shape(x, depth=0):
        if isinstance(x, dict):
            ks = list(x.keys())
            return f"object with {len(ks)} keys" + (f"; first keys: {[k for k in ks[:15] if not ID.search(str(k))]}" if depth == 0 else "")
        if isinstance(x, list):
            return f"list of {len(x)}" + (f"; first item: {shape(x[0], depth + 1)}" if x else "")
        return type(x).__name__
    say("    " + shape(d))
    if isinstance(d, list) and d and isinstance(d[0], dict):
        say(f"      keys of first item: {list(d[0].keys())[:40]}")

def check_mat(path):
    try:
        import scipy.io
        m = scipy.io.loadmat(path, squeeze_me=False)
        def show(name, v, ind):
            names = getattr(getattr(v, "dtype", None), "names", None)
            if names:
                say(f"{ind}- {name}: struct {getattr(v, 'shape', '?')} with fields:")
                first = v.flat[0] if v.size else None
                for fn in names:
                    if ID.search(fn): say(f"{ind}    - {fn} [participant-like: not shown]"); continue
                    fv = first[fn] if first is not None else None
                    if fv is not None and getattr(getattr(fv, "dtype", None), "names", None) and len(ind) < 12:
                        show(fn, fv, ind + "    ")
                    else:
                        say(f"{ind}    - {fn}: {getattr(fv, 'shape', '?')} {getattr(fv, 'dtype', '')}")
            else:
                say(f"{ind}- {name}: {getattr(v, 'shape', '?')} {getattr(v, 'dtype', '')}")
                if name.lower().endswith("desc") and getattr(getattr(v, "dtype", None), "kind", "") == "O" and v.size <= 60:
                    labels = []
                    for e in v.flat:
                        try: labels.append(str(e.flat[0]) if hasattr(e, "flat") and e.size else str(e))
                        except Exception: labels.append("?")
                    say(f"{ind}    labels: {labels}")
        for k, v in m.items():
            if not k.startswith("__"): show(k, v, "      ")
    except ImportError:
        say("    MATLAB file: scipy is not installed, so only its name is listed (see the docstring)")
    except NotImplementedError:
        say("    MATLAB v7.3 (HDF5) file: needs h5py; only its name is listed")

def check_doc(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read(6000)
    say("    --- start of text ---")
    for l in text.splitlines()[:60]: say("    | " + l)
    say("    --- end of excerpt ---")

def check_folder(folder):
    say(f"\n=== {folder}")
    files = []
    for d, _, fs in os.walk(folder):
        for fn in fs:
            if fn.startswith("."): continue
            files.append(os.path.join(d, fn))
    files.sort()
    exts = {}
    for p in files: exts[os.path.splitext(p)[1].lower()] = exts.get(os.path.splitext(p)[1].lower(), 0) + 1
    say(f"  {len(files)} files; by type: {dict(sorted(exts.items()))}")
    per_dir = {}
    for p in files:
        rel, ext, n = os.path.relpath(p, ROOT), os.path.splitext(p)[1].lower(), os.path.getsize(p)
        d = os.path.dirname(p); per_dir[d] = per_dir.get(d, 0) + 1
        if per_dir[d] > 3:
            continue
        say(f"  {rel}  ({size(n)})")
        shown = 0
        try:
            if n > MAX_BYTES: say("    larger than 200 MB: listed only")
            elif DOC.search(os.path.basename(p)) and ext in (".md", ".txt", ".rst", ""): check_doc(p)
            elif ext in (".csv", ".tsv", ".txt", ".dat"): check_csv(p); shown += 1
            elif ext == ".xlsx": check_xlsx(p); shown += 1
            elif ext == ".json": check_json(p); shown += 1
            elif ext == ".mat": check_mat(p); shown += 1
            elif ext == ".zip": say(f"    zip with {len(zipfile.ZipFile(p).namelist())} members (not opened)")
        except Exception as e:
            say(f"    could not read: {type(e).__name__}: {e}")
    for d, k in sorted(per_dir.items()):
        if k > 3: say(f"  ... {os.path.relpath(d, ROOT)}/: {k} files in all; the first 3 are shown above")

if __name__ == "__main__":
    if not os.path.isdir(ROOT): sys.exit("Run this from the project folder (data-raw/ not found).")
    KNOWN = re.compile(r"(bahrami|navajas|f3t2a|witte|ra7su|gagne|8mzuj|model_fits|dubois|hauser|mfweb)", re.I)
    tops = sorted(os.listdir(ROOT))
    names = sys.argv[1:] or [n for n in tops if os.path.isdir(os.path.join(ROOT, n)) and
                             (os.path.getmtime(os.path.join(ROOT, n)) >= SINCE or KNOWN.search(n))]
    names = [n for n in names if "chavez" not in n.lower() and "chávez" not in n.lower()]
    say(f"Download check, {datetime.datetime.now():%Y-%m-%d %H:%M}.")
    say(f"Top level of data-raw/ (names only): {tops}")
    say(f"Folders checked: {names}")
    for n in names: check_folder(os.path.join(ROOT, n))
    os.makedirs("output", exist_ok=True)
    with open(OUT, "w") as f: f.write("\n".join(lines) + "\n")
    print(f"\nWrote {OUT}")
