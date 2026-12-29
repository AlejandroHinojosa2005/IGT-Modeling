"""Paper 4: are the scripts and the frozen files still the ones that were registered? Written December 29, 2026, after Alejandro found that script 97 wrote the fingerprints of the scripts down but never
compared them. Every step that scores asks this module first, and stops if anything has changed.

  scripts        the five scoring scripts and every script that one of them loads, found by reading the files, so that none can be forgotten
  frozen files   the trained models in output/p4/frozen/weights
  other files    Minitaur's two lists of probabilities, which H8 learns from
Script 97 writes them into output/p4/registered.json (step settings). The data files have their own check (script 117), the groups of people too (p4_split).
"""
import hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); SETTINGS = os.path.join(ROOT, "output", "p4", "registered.json"); WEIGHTS = os.path.join(ROOT, "output", "p4", "frozen", "weights")
SCORING = ("97_p4_score.py", "97b_p4_igt_csv.R", "101_p4_check_task.py", "102_p4_h8.py", "103_p4_h7.py", "117_p4_data_files.py"); OTHER = ("centaur/minitaur8b_memory.csv", "centaur/minitaur8b_scores.csv")

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def loaded():
    """The scoring scripts and all scripts that they load, one through another."""
    todo, have = list(SCORING) + ["p4_guard.py"], []
    while todo:
        f = todo.pop()
        if f in have or not os.path.exists(os.path.join(HERE, f)): continue
        have.append(f); s = open(os.path.join(HERE, f), encoding="utf-8").read(); todo += re.findall(r'"(\d+\w?_\w+\.py)"', s) + [m + ".py" for m in re.findall(r"(?:from|import) (p4_\w+)", s)]
    return sorted(have)
def scripts(): return {f: sha(os.path.join(HERE, f)) for f in loaded()}
def others(): return {f: sha(os.path.join(ROOT, f)) for f in OTHER if os.path.exists(os.path.join(ROOT, f))}
def frozen(folder=WEIGHTS): return {f: sha(os.path.join(folder, f)) for f in sorted(os.listdir(folder)) if f.endswith(".pkl")} if os.path.isdir(folder) else {}
def problems(S):
    """What differs from the settings S, in words. An empty list: all is as registered."""
    out = []
    for name, now in (("scripts", scripts()), ("frozen files", frozen()), ("other files", others())):
        want = S.get(name)
        if want is None: out.append(f"registered.json has no list of {name}"); continue
        out += [f"{f} has changed" if f in now else f"{f} is missing" for f in want if now.get(f) != want[f]]
        if name == "scripts": out += [f"{f} is used but was not registered" for f in now if f not in want]
    return out
def check(settings=SETTINGS):
    """Stops the program unless everything is as registered. Returns the settings."""
    if not __debug__: sys.exit("Run this without python -O: it switches the checks inside the scripts off.")
    if not os.path.exists(settings): sys.exit("output/p4/registered.json is missing. Run script 97, step settings.")
    S = json.load(open(settings)); bad = problems(S)
    if bad: sys.exit("This is not what was registered, so nothing is scored:\n  " + "\n  ".join(bad))
    return S
