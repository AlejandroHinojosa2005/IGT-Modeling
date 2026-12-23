#!/usr/bin/env python3
"""Paper 4: lock the split of the data sets that were added later (tasks with losses, script 82). Written December 23, 2026, before any network was
trained on people.

The same rule as script 79, whose code does the cutting: 60% training, 20% validation, 20% test, by a fixed seed, everyone gets a group. The first split
stays as it was locked. Here every data set has its own lock, so another one can be added without touching the others.
  fan        split within each experiment
  aylward    split within the two groups (anxiety or depression symptoms; healthy). A person's safe and threat trials stay together
  mkrtchian  both sessions of a person stay together
  bavard     split within each experiment
  vrizzi     both sessions of a person stay together
It reads who the people are and whether a choice is there or missing, not what anyone chose or earned.

From the project folder (it reads data-raw/, so Alejandro runs it):
  ~/.venvs/datacheck/bin/python scripts/84_p4_split_more.py          # a look: counts only, in output/p4/split_more_draft.txt; nothing is locked
  ~/.venvs/datacheck/bin/python scripts/84_p4_split_more.py lock     # locks the ones that are not locked yet. Run again, it only checks
Lock writes data-raw/p4_split_NAME.csv (never pushed) and output/p4/split_NAME.txt (counts and checksums; commit these).
Needs scipy for one data set (MATLAB files).
"""
import glob, hashlib, importlib.util, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); s = importlib.util.spec_from_file_location("split79", os.path.join(HERE, "79_p4_split.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
RAW, OUT = m.RAW, os.path.join(m.ROOT, "output", "p4")

def table(path, who, choice):
    """id -> (trials, trials with a choice). Commas or tabs."""
    with open(path, encoding="utf-8-sig") as f: tab = "\t" in f.readline()
    out = {}; import csv
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t" if tab else ","): n, v = out.get(r[who], (0, 0)); out[r[who]] = (n + 1, v + (r[choice].strip() not in m.MISSING))
    return out
def fan():
    """In both files a person is a number, and many numbers are in both. The same number is the same person only if age and gender agree too: that is
    tested here (for different people they agree by chance about one time in twenty). The paper does not say if anyone could take part in both."""
    import csv
    E = []
    for k in (1, 2):
        out = {}
        with open(m.find(f"fan_2023/**/exp{k}_bandit_task_scale.csv")[0], newline="", encoding="utf-8-sig") as f:
            r = csv.reader(f); h = next(r); who, c, age, sex = (h.index(x) for x in ("sub", "C", "age", "gender"))
            for x in r: n, v, *a = out.get(x[who], (0, 0, x[age], x[sex])); out[x[who]] = (n + 1, v + (x[c].strip() not in m.MISSING), *a)
        E.append(out)
    def agree(a, b):
        try: return abs(float(a[2]) - float(b[2])) <= 1 and a[3] == b[3]
        except ValueError: return False
    both = sorted(set(E[0]) & set(E[1])); hit = sum(agree(E[0][i], E[1][i]) for i in both) / max(1, len(both)); luck = sum(agree(E[0][i], E[1][j]) for i in both for j in both if i != j) / max(1, len(both) * (len(both) - 1))
    if .3 < hit < .7: sys.exit(f"STOP: age and gender agree for {hit:.0%} of the numbers that are in both of Fan's files, which is not clear. Nothing was written. Tell Claude.")
    same = hit >= .7; out = {}
    for k, e in enumerate(E, 1):
        for i, (n, v, *_) in e.items():
            if same: g, a, b = out.get(i, ("", 0, 0)); out[i] = ("both experiments" if i in E[2 - k] else f"experiment {k}", a + n, b + v)
            else: out[f"{k}-{i}"] = (f"experiment {k}", n, v)
    return out, [f"exp{k}_bandit_task_scale.csv: {len(e)} people, {sum(x[0] for x in e.values())} rows" for k, e in enumerate(E, 1)] + [f"numbers in both files: {len(both)}; age and gender agree for {hit:.0%} of them (by chance: {luck:.0%}) -> {'the SAME people: kept together' if same else 'different people'}"]
def aylward():
    out, seen = {}, []
    for g, label in (("Anx", "symptoms"), ("HC", "healthy")):
        T = {c: table(m.find(f"aylward_2019/**/BanditDataforR{c}{g}Anon.txt")[0], "subjID", "choice") for c in ("Safe", "Threat")}
        if set(T["Safe"]) != set(T["Threat"]): sys.exit(f"STOP: the {label} people of the safe and the threat file are not the same. Nothing was written. Tell Claude.")
        for i in T["Safe"]: out[f"{g}-{i}"] = (label, *(T["Safe"][i][k] + T["Threat"][i][k] for k in (0, 1)))
        seen.append(f"{label}: {len(T['Safe'])} people, {sum(n for t in T.values() for n, _ in t.values())} rows, safe and threat")
    return out, seen
def mkrtchian():
    """Files are named by session and person: 1001.mat and 2001.mat are person 001. Person 054 has 2054 and 3054. The authors marked three people
    "_excluded"; they get a group too. Only the names are read."""
    S = [{re.search(r"[123](\d{3})(_excluded)?\.mat$", p).group(1): "_excluded" in p for p in m.find(f"mkrtchian_2023/**/BanditTask/session{k}/*.mat")} for k in (1, 2)]
    return {i: ("both sessions" if i in S[0] and i in S[1] else "one session", 0, 0) for i in {**S[0], **S[1]}}, [f"session {k}: {len(x)} people, {sum(x.values())} marked as excluded by the authors" for k, x in enumerate(S, 1)]
def bavard():
    from scipy.io import loadmat
    out, seen = {}, []
    for k in (1, 2): n = loadmat(m.find(f"bavard_2018/**/Data_expe{k}.mat")[0], variable_names=["subjects"])["subjects"].size; out.update({f"{k}-{i}": (f"experiment {k}", 0, 0) for i in range(1, n + 1)}); seen.append(f"Data_expe{k}.mat: {n} people (named by their place in the file)")
    return out, seen
def vrizzi():
    T = table(m.find("vrizzi_2025/**/parameter_free/Setup/df.csv")[0], "id", "choice"); return {i: ("", n, v) for i, (n, v) in T.items()}, [f"df.csv: {len(T)} people, {sum(n for n, _ in T.values())} rows"]
SETS = {"fan": ("fan_2023", fan), "aylward": ("aylward_2019", aylward), "mkrtchian": ("mkrtchian_2023", mkrtchian), "bavard": ("bavard_2018", bavard), "vrizzi": ("vrizzi_2025", vrizzi)}

def one(name, f):
    info, seen = f(); g = m.assign(name, info); K = [k for k, _ in m.SHARES]; S = [f"{name}: {len(info)} people -> " + ", ".join(f"{k} {sum(v == k for v in g.values())}" for k in K)] + [f"    {x}" for x in seen]; layers = sorted({v[0] for v in info.values()})
    if len(layers) > 1: S += [f"    {l}: " + ", ".join(f"{k} {sum(info[i][0] == l and g[i] == k for i in g)}" for k in K) for l in layers]
    if any(n for _, n, _ in info.values()): S.append(f"    fewer than 80% of their choices there: {sum(v < .8 * n for _, n, v in info.values() if n)} people (they keep their group; the exclusion comes later)")
    text = "data,id,group\n" + "".join(f"{name},{i},{g[i]}\n" for i in sorted(g)); test = "".join(f"{name},{i}\n" for i in sorted(g) if g[i] == "test"); h = lambda t: hashlib.sha256(t.encode()).hexdigest()
    return text, S + [f"    SHA-256 of the list of test people: {h(test)}", f"    SHA-256 of the whole split:          {h(text)}"], len(info)
def main():
    lock = "lock" in sys.argv[1:]; os.makedirs(OUT, exist_ok=True); draft, total, stop = [], 0, []
    for name, (folder, f) in SETS.items():
        if not os.path.isdir(os.path.join(RAW, folder)): print(f"{name}: not downloaded, skipped\n"); continue
        text, S, n = one(name, f); total += n; path = os.path.join(RAW, f"p4_split_{name}.csv"); print("\n".join(S))
        if os.path.exists(path):
            same = open(path, encoding="utf-8").read() == text; state = "locked already, and it is the same" if same else "STOP: the locked split differs from this one. It was NOT touched. Tell Claude"
            if not same: stop.append(name)
        elif lock:
            with open(path, "w", encoding="utf-8", newline="") as h: h.write(text)
            with open(os.path.join(OUT, f"split_{name}.txt"), "w") as h: h.write(f"Paper 4: the split of {name}, locked {time.strftime('%Y-%m-%d %H:%M')} by scripts/84_p4_split_more.py\n\n" + "\n".join(S) + f"\nseed {m.SEED}\n")
            state = f"LOCKED -> output/p4/split_{name}.txt"
        else: state = "not locked"
        print(f"    {state}\n"); draft += S + [f"    {state}", ""]
    print(f"{total} people in all.")
    if not lock: open(os.path.join(OUT, "split_more_draft.txt"), "w").write(f"A look. {time.strftime('%Y-%m-%d %H:%M')}\n\n" + "\n".join(draft) + f"{total} people in all.\n"); print("-> output/p4/split_more_draft.txt (Claude can read it)")
    sys.exit(bool(stop))
if __name__ == "__main__": main()
