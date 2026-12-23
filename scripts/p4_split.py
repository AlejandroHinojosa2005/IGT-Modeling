"""Who may a paper 4 script read? The groups are locked by scripts/79_p4_split.py (bahrami, witte, dubois) and scripts/84_p4_split_more.py (the sets
added later, each with its own lock)."""
import csv, hashlib, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RAW, OUT = os.path.join(ROOT, "data-raw"), os.path.join(ROOT, "output", "p4"); FIRST = ("bahrami", "witte", "dubois")

def people(data, group, allow_test=False):
    """The ids of one group ("train" or "validation"). "test" needs allow_test=True: only the registered scoring script passes it."""
    if group not in ("train", "validation", "test"): raise ValueError(f"no such group: {group}")
    if group == "test" and not allow_test: raise PermissionError("Test people stay unread until the registered scoring.")
    split, summary = (os.path.join(RAW, "p4_split.csv"), os.path.join(OUT, "split_summary.txt")) if data in FIRST else (os.path.join(RAW, f"p4_split_{data}.csv"), os.path.join(OUT, f"split_{data}.txt"))
    if not os.path.exists(split): raise FileNotFoundError(f"The split of {data} is not locked yet (scripts 79 and 84)")
    text = open(split, encoding="utf-8").read(); want = re.search(r"whole split:\s+([0-9a-f]{64})", open(summary).read()).group(1)
    if hashlib.sha256(text.encode()).hexdigest() != want: raise RuntimeError(f"{os.path.basename(split)} is not the locked split (its checksum differs)")
    ids = {r["id"] for r in csv.DictReader(text.splitlines()) if r["data"] == data and r["group"] == group}
    if not ids: raise ValueError(f"no data set called {data} in the split")
    return ids
