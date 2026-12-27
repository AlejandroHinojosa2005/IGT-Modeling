#!/usr/bin/env python3
"""Paper 4: what do the files of the other training tasks look like? Column names, kinds of values and counts, so that the loader (script 87) can be written. Written December 27, 2026.
Reads training and validation people only (scripts 79 and 84 locked the groups). Prints no person's id and no person's choices. First sessions only.

  ~/.venvs/p4/bin/python scripts/92_p4_look.py          # a few seconds; writes output/p4/look_tasks.txt
"""
import collections, csv, glob, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RAW = os.path.join(ROOT, "data-raw"); sys.path.insert(0, HERE)
from p4_split import people
MISSING = {"", "NA", "NaN", "nan", "null"}; S = []
def say(s=""): S.append(s); print(s, flush=True)
def find(p):
    f = sorted(glob.glob(os.path.join(RAW, p), recursive=True))
    if not f: say(f"  NOT FOUND: {p}")
    return f
def num(v):
    try: return float(v)
    except ValueError: return None
def table(path, data, who):
    text = open(path, newline="", encoding="utf-8-sig"); first = text.readline(); text.seek(0); sep = "\t" if "\t" in first else "," if "," in first else " "; ok = people(data, "train") | people(data, "validation"); R = list(csv.DictReader(text, delimiter=sep)); cols = [c for c in R[0] if c is not None]
    k = next((c for c in cols if c.lower() == who.lower()), None); say(f"\n{os.path.basename(path)}: separator {sep!r}, {len(R)} rows, columns {cols}"); return R, cols, k, ok
def describe(R, cols, k):
    say(f"  {len(set(r[k] for r in R))} people read here; rows for each person: {sorted(collections.Counter(collections.Counter(r[k] for r in R).values()).items())[:6]} (rows, people)")
    for c in cols:
        if c in (k, "") or "prolific" in c.lower(): continue
        v = [r[c] for r in R]; miss = sum(x in MISSING for x in v); d = set(v) - MISSING; n = [num(x) for x in d]; numeric = all(x is not None for x in n) and n
        say(f"    {c!r}: {len(d)} different values, {miss} missing" + (f", from {min(n):g} to {max(n):g}" if numeric else "") + (": " + ", ".join(sorted(d, key=lambda x: (num(x) is None, num(x) or 0, x))) if len(d) <= 12 else ""))
def cross(R, a, b, what, top=40):
    say(f"  {what}: " + "; ".join(f"{x}/{y} {n}" for (x, y), n in sorted(collections.Counter((r[a], r[b]) for r in R).items(), key=lambda q: [num(z) if num(z) is not None else z for z in q[0]] if all(num(z) is not None for z in q[0]) else [0])[:top]))

def main():
    say(f"Paper 4: the files of the other training tasks, {time.strftime('%Y-%m-%d %H:%M')}. Training and validation people only; no ids.")
    for p in find("bahrami_navajas_2020/**/DataAllSubjectsRewards.csv")[:1]:
        R, cols, k, ok = table(p, "bahrami", "id"); order = [r[k] for r in R]; say(f"  each person's rows are together: {'yes' if len([1 for a, b in zip(order, order[1:]) if a != b]) + 1 == len(set(order)) else 'NO'}"); R = [r for r in R if r[k] in ok]; describe(R, cols, k)
        say(f"  choice missing but reward there: {sum(r['choice'] in MISSING and r['reward'] not in MISSING for r in R)}; choice there but reward missing: {sum(r['choice'] not in MISSING and r['reward'] in MISSING for r in R)}")
        same = [r["reward"] == r.get(f"reward_c{int(float(r['choice']))}") for r in R if r["choice"] not in MISSING and r["reward"] not in MISSING]; say(f"  the reward is the one of the chosen option: {sum(same)} of {len(same)}")
    for f in ("Horizon", "Restless", "2armedBandit"):
        for p in find(f"witte_2025/**/data/final{f}Session1.csv")[:1]:
            R, cols, k, ok = table(p, "witte", "id")
            if k is None: say("  NO ID COLUMN"); continue
            R = [r for r in R if r[k] in ok]; describe(R, cols, k); low = {c.lower(): c for c in cols}; ch = low.get("chosen") or low.get("choice"); t = low.get("trial"); b = low.get("block")
            if t and ch: n = collections.Counter(r[t] for r in R); m = collections.Counter(r[t] for r in R if r[ch] in MISSING); say(f"  missing choices by {t}: " + ", ".join(f"{x}: {m[x]} of {n[x]}" for x in sorted(n, key=lambda x: num(x) or 0)[:12]))
            for c in cols:          # which columns tell short games from long ones, and forced picks from free ones?
                if t and c not in (t, k, "", ch) and 2 <= len(set(r[c] for r in R)) <= 4: cross(R, c, t, f"rows by {c}/{t}")
            if b and t and ch: g = collections.Counter(collections.Counter((r[k], r[b]) for r in R if r[ch] not in MISSING).values()); say(f"  choices in a game: {sorted(g.items())} (choices, games)"); one = sorted(set(r[k] for r in R))[0]; q = [(num(r[b]), num(r[t])) for r in R if r[k] == one]; say(f"  rows of a person are in order of {b} and {t}: {'yes' if q == sorted(q) else 'NO'}")
    for c in ("Safe", "Threat"):
        for g in ("HC", "Anx"):
            for p in find(f"aylward_2019/**/BanditDataforR{c}{g}Anon.txt")[:1]:
                R, cols, k, ok = table(p, "aylward", "subjID"); R = [r for r in R if f"{g}-{r[k]}" in ok]; describe(R, cols, k)          # the split names them Anx-1, HC-1
                say("  gain/loss together: " + ", ".join(f"{x} {n}" for x, n in collections.Counter((r['gain'], r['loss']) for r in R).items()))
    import scipy.io; ok = people("mkrtchian", "train") | people("mkrtchian", "validation"); V = collections.defaultdict(collections.Counter); n = 0; T = collections.Counter()
    for p in find("mkrtchian_2023/**/BanditTask/session1/*.mat"):
        m = re.search(r"[123](\d{3})(_excluded)?\.mat$", p)
        if not m or m.group(1) not in ok: continue
        d = scipy.io.loadmat(p); n += 1; T[tuple(d["choice"].shape)] += 1; [V[c].update(d[c].ravel().tolist()) for c in ("choice", "win", "loss")]; V["win and loss"].update(zip(d["win"].ravel().tolist(), d["loss"].ravel().tolist())); V["excluded by the authors"][bool(m.group(2))] += 1
    say(f"\nMkrtchian, session 1: {n} people, sizes {dict(T)}"); [say(f"    {c}: {dict(sorted(v.items()))}") for c, v in V.items()]
    f = os.path.join(ROOT, "output", "p4", "look_tasks.txt"); open(f, "w").write("\n".join(S) + "\n"); print("->", os.path.relpath(f, ROOT))
if __name__ == "__main__": main()
