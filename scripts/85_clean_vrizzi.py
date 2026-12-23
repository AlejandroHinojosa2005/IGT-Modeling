#!/usr/bin/env python3
"""Remove from our copy of Vrizzi et al. (2025) what can point to a person, and keep every answer. Written December 23, 2026.

Their public repository (hrl-team/test_retest) holds more than the paper needs. This script changes data-raw/vrizzi_2025/ in this way and no other:
  removed   the column "IP" (full IP addresses) and the column "session_id" (Prolific's number for one visit)
  replaced  the Prolific ID by a player number (1, 2, 3, ...), the same number in every file, so all files can still be joined. The choice files hold the
            Prolific ID too: their "id" is that ID written as an ordinary number and rounded. A few people typed something else as their ID in the
            questionnaires; that gets the player number as well
  deleted   github.zip, the download with the old files inside
Kept as they are: all answers (religion, politics, health, income, ...), the area of the postcode (only the first half was ever there), choices, times.
No list of who is who is written. The numbers follow the order of the choice file, so a new download cleaned again gives the same numbers.

From the project folder (Alejandro runs it):
  ~/.venvs/datacheck/bin/python scripts/85_clean_vrizzi.py          # a look: does everything in memory, checks it, changes nothing
  ~/.venvs/datacheck/bin/python scripts/85_clean_vrizzi.py clean    # the same, then replaces the files
Before a file is replaced, every other cell is compared with the original, and all files are searched for what must be gone. It prints counts only.
"""
import csv, glob, io, os, re, sys, time
import numpy as np
from scipy.io import loadmat, savemat
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RAW = os.path.join(ROOT, "data-raw"); TOP = os.path.join(RAW, "vrizzi_2025")
HEX, IP, MAIL = re.compile(r"(?<![0-9a-f])[0-9a-f]{24}(?![0-9a-f])", re.I), re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])"), re.compile(r"[^\s@]+@[^\s@]+\.\w+")
DROP, WHO = {"IP", "session_id"}, {"Participant id", "participant_id", "id"}

def read(p):
    with open(p, newline="", encoding="utf-8-sig") as f: return list(csv.reader(f))
def text(rows, every): b = io.StringIO(); csv.writer(b, quoting=csv.QUOTE_ALL if every else csv.QUOTE_MINIMAL, lineterminator="\n").writerows(rows); return b.getvalue()
def number(s):
    try: return float(s)
    except ValueError: return 0.

def main():
    base = sorted(glob.glob(os.path.join(TOP, "*", "Data"))); base = os.path.dirname(base[0]) if base else sys.exit("data-raw/vrizzi_2025/*/Data was not found.")
    card, prol, quest = sorted(glob.glob(os.path.join(base, "Data", "Card Game*.csv"))), os.path.join(base, "Data", "prolific.csv"), sorted(glob.glob(os.path.join(base, "Data", "questionnaire_data_*.csv")))
    setup, mat, zipped = sorted(glob.glob(os.path.join(base, "parameter_free", "**", "*.csv"), recursive=True)), os.path.join(base, "Data", "raw_data.mat"), os.path.join(TOP, "github.zip")
    T = {p: read(p) for p in [*card, prol, *quest, *setup]}; M = {k: v for k, v in loadmat(mat).items() if k[0] != "_"}; name = lambda p: os.path.relpath(p, base)
    if not any("IP" in T[p][0] for p in card) and not os.path.exists(zipped): print("Clean already: no IP column and no github.zip. Nothing was changed."); return
    if os.path.exists(os.path.join(RAW, "p4_split_vrizzi.csv")): sys.exit("STOP: the split of vrizzi is locked with the old ids. Nothing was changed. Tell Claude.")

    # who is who: the player number of every Prolific ID
    col = lambda p: next(i for i, c in enumerate(T[p][0]) if c in WHO); ids = {}          # ids: Prolific ID -> the same as an ordinary number
    for v in [r[col(p)] for p in (*card, prol) for r in T[p][1:]] + [r[2] for p in quest for r in T[p]]:
        for h in HEX.findall(v): ids.setdefault(h.lower(), float(int(h, 16)))
    keys, vals = list(ids), np.array(list(ids.values())); player, by_game = {}, {}
    def person(x):
        """The Prolific ID behind a rounded number; exactly one must fit."""
        near = np.flatnonzero(np.abs(vals - x) < 1e-12 * vals)
        if len(near) != 1: sys.exit(f"STOP: {len(near)} Prolific IDs fit one of the numbers in the choice files. Nothing was changed. Tell Claude.")
        return keys[near[0]]
    main_file = next(p for p in setup if os.path.basename(p) == "df.csv"); c, g = T[main_file][0].index("id"), T[main_file][0].index("expid")
    for a, b in dict.fromkeys((r[c], r[g]) for r in T[main_file][1:]): h = person(float(a)); player.setdefault(h, len(player) + 1); by_game[float(b)] = h
    n_choice = len(player)
    for h in keys: player.setdefault(h, len(player) + 1)
    typed, differ = {}, 0
    def who(cell, game=None):
        """A cell that names a person -> the player number, as text."""
        nonlocal differ
        h = HEX.search(cell); h = h.group(0).lower() if h else person(float(cell)) if number(cell) > 1e20 else by_game.get(number(game or ""))
        if h is None: return str(typed.setdefault(cell, len(player) + len(typed) + 1))
        if game and by_game.get(number(game), h) != h: differ += 1
        return str(player[h])

    # the new files, in memory
    new, done = {}, []
    for p, r in T.items():
        if p in quest: new[p] = [x[:2] + [who(x[2], x[1])] + x[3:] for x in r]; done.append(f"{name(p)}: {len(r)} rows, the name of the player replaced"); continue
        if not set(r[0]) & (DROP | WHO): continue
        i = col(p); keep = [j for j, k in enumerate(r[0]) if k not in DROP]; new[p] = [[r[0][j] for j in keep]] + [[who(x[j]) if j == i else x[j] for j in keep] for x in r[1:]]
        gone = [k for k in r[0] if k in DROP]; done.append(f"{name(p)}: {len(r) - 1} rows, {r[0][i]} replaced" + (f", {' and '.join(gone)} removed ({len(r[0])} -> {len(keep)} columns)" if gone else ""))
    N = {k: np.column_stack([[player[person(x)] for x in v[:, 0]], v[:, 1:]]) for k, v in M.items()}; done.append(f"{name(mat)}: {len(N)} tables, first column replaced")
    buf = io.BytesIO(); savemat(buf, N, do_compression=True)

    # checks: nothing else changed, nothing is left
    bad = []
    out = {p: text(r, p in quest) for p, r in new.items()}; back = {p: list(csv.reader(io.StringIO(t))) for p, t in out.items()}
    for p, r in back.items():
        old = T[p]; q = p in quest; i = 2 if q else col(p); keep = [j for j in range(len(old[0])) if q or old[0][j] not in DROP]
        if len(r) != len(old) or any([y for j, y in zip(keep, a) if j != i] != [b[j] for j in keep if j != i] for a, b in zip(r, old)): bad.append(f"{name(p)}: another cell changed")
    m2 = loadmat(io.BytesIO(buf.getvalue()))
    if any(not np.array_equal(m2[k][:, 1:], v[:, 1:], equal_nan=True) for k, v in M.items()) or any((v[:, 0] > 1e20).any() for k, v in m2.items() if k[0] != "_"): bad.append("raw_data.mat")
    left = {"IP addresses": 0, "Prolific IDs": 0, "Prolific IDs as numbers": 0, "mail addresses": 0}
    others = [open(p, encoding="utf-8", errors="replace").read() for p in glob.glob(os.path.join(base, "**", "*"), recursive=True) if os.path.isfile(p) and p not in new and p != mat]          # their scripts, README, ...
    for v in [c for x in back.values() for r in x for c in r] + others: left["IP addresses"] += bool(IP.search(v)); left["Prolific IDs"] += bool(HEX.search(v)); left["Prolific IDs as numbers"] += number(v) > 1e20
    left["mail addresses"] = sum(bool(MAIL.search(c)) for x in back.values() for r in x for c in r)          # not in the README: it may hold the authors' own address
    if len({a for a in player.values()}) != len(player): bad.append("two people share a number")
    choice, card_ids = {r[c] for r in back[main_file][1:]}, {r[col(p) - sum(k in DROP for k in T[p][0][:col(p)])] for p in card for r in back[p][1:]}
    print("\n".join(done)); print(f"\nplayers with choices: {n_choice}; with a row in the Card Game files (religion, health, income, ...): {len(choice & card_ids)}; other people in the files: {len(player) - n_choice + len(typed)}")
    print(f"in the questionnaires, rows whose name does not fit the player's choices: {differ}"); print("left in the new files: " + ", ".join(f"{k} {n}" for k, n in left.items())); print("every other cell the same as before: " + ("yes" if not bad else "NO: " + "; ".join(bad)))
    if bad or any(left.values()): sys.exit("\nSTOP: the check failed. Nothing was changed. Tell Claude.")
    if "clean" not in sys.argv[1:]: print("\nA look only: nothing was changed. To do it: the same line with the word clean at the end."); return
    for p, t in out.items():
        with open(p + ".new", "w", encoding="utf-8", newline="") as f: f.write(t)
    with open(mat + ".new", "wb") as f: f.write(buf.getvalue())
    for p in [*out, mat]: os.replace(p + ".new", p)
    if os.path.exists(zipped): os.remove(zipped)
    with open(os.path.join(RAW, "download_log.txt"), "a") as f: f.write(f"{time.strftime('%Y-%m-%d %H:%M')} | vrizzi_2025 | cleaned by scripts/85_clean_vrizzi.py: IP and session_id removed, Prolific IDs replaced by player numbers, github.zip deleted; the checksum above is of the original download\n")
    print("\nDONE: the files are replaced and github.zip is deleted.")
if __name__ == "__main__": main()
