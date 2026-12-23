"""Who may a paper 4 script read? The groups come from data-raw/p4_split.csv, locked by scripts/79_p4_split.py."""
import csv, hashlib, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT, SUMMARY = os.path.join(ROOT, "data-raw", "p4_split.csv"), os.path.join(ROOT, "output", "p4", "split_summary.txt")

def people(data, group, allow_test=False):
    """The ids of one group ("train" or "validation"). "test" needs allow_test=True: only the registered scoring script passes it."""
    if group not in ("train", "validation", "test"): raise ValueError(f"no such group: {group}")
    if group == "test" and not allow_test: raise PermissionError("Test people stay unread until the registered scoring.")
    if not os.path.exists(SPLIT): raise FileNotFoundError("The split is not locked yet: python3 scripts/79_p4_split.py")
    text = open(SPLIT, encoding="utf-8").read(); want = re.search(r"whole split:\s+([0-9a-f]{64})", open(SUMMARY).read()).group(1)
    if hashlib.sha256(text.encode()).hexdigest() != want: raise RuntimeError("data-raw/p4_split.csv is not the locked split (its checksum differs)")
    ids = {r["id"] for r in csv.DictReader(text.splitlines()) if r["data"] == data and r["group"] == group}
    if not ids: raise ValueError(f"no data set called {data} in the split")
    return ids
