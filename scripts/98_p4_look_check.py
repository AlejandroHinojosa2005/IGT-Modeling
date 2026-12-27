#!/usr/bin/env python3
"""Paper 4: the format of the check task's files (Dubois & Hauser, 2022), so that its loader can be written before the registration. Written December 27, 2026.
Reads training people only. Prints the names of the columns, the kinds of values and the sizes. No ids, and nothing about how people chose: the task stays closed.

  ~/.venvs/p4/bin/python scripts/98_p4_look_check.py          # under a minute; writes output/p4/look_check_task.txt
"""
import collections, glob, os, re, sys, time
import numpy as np, scipy.io
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from p4_split import people
S = []; say = lambda s="": (S.append(s), print(s, flush=True))
def text(x):
    while isinstance(x, np.ndarray): x = x.ravel()[0] if x.size else ""
    return str(x)
def main():
    ok = people("dubois", "train"); files = [f for f in sorted(glob.glob(os.path.join(ROOT, "data-raw", "dubois_hauser_2022", "**", "raw", "user_*.mat"), recursive=True)) if re.search(r"user_(\d+)\.mat$", f).group(1) in ok][:60]
    say(f"Paper 4: the files of Dubois & Hauser (2022), {time.strftime('%Y-%m-%d %H:%M')}. {len(files)} training people; names, kinds and sizes only."); names, V, rows, NA, fields, shapes = None, collections.defaultdict(set), collections.Counter(), collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for f in files:
        u = scipy.io.loadmat(f)["user"][0, 0]; log = u["log"]; d = [text(x) for x in u["log_desc"].ravel()]; names = names or d; real = ~np.isnan(log).all(1) & (np.nan_to_num(log) != 0).any(1); rows[int(real.sum())] += 1; same = d == names
        if not same: say("  a file with other column names")
        for k in range(log.shape[1]): v = log[real, k]; V[k] |= set(np.round(v[~np.isnan(v)], 3).tolist()); NA[k] += int(np.isnan(v).sum())
        fields.update(u.dtype.names); it = u["item"]; shapes["item"][it.shape] += 1; first = it[0, 0]
        for a in first.dtype.names:
            x = first[a]; shapes[f"item.{a}"][x.shape] += 1
            if x.dtype.names: [shapes[f"item.{a}.{b}"].update([x[0, 0][b].shape]) for b in x.dtype.names]
        for r in range(it.shape[0]):
            for c in range(it.shape[1]):
                q = it[r, c]["initial_apples"][0, 0] if "initial_apples" in it.dtype.names else None
                if q is not None: shapes[f"apples shown before the choice, row {r + 1} of item"][int(np.size(q["size"]))] += 1; V["apple size"] |= set(np.ravel(q["size"]).tolist()); V["apple tree"] |= set(np.ravel(q["tree"]).tolist())
    say(f"\nfields of a file: {dict(fields)}\nrows of the log that hold something: from {min(rows)} to {max(rows)}"); [say(f"  {k}: {dict(v.most_common(8))}") for k, v in shapes.items()]; say("\ncolumns of the log")
    for k, n in enumerate(names): v = sorted(V[k]); say(f"  {k + 1:2d} {n!r}: {len(v)} different values, {NA[k]} missing" + (f", from {v[0]:g} to {v[-1]:g}" if v else "") + (f": {[round(x, 3) for x in v]}" if len(v) <= 12 else ""))
    [say(f"  {k}: {sorted(V[k])[:15]}") for k in ("apple size", "apple tree") if V[k]]; f = os.path.join(ROOT, "output", "p4", "look_check_task.txt"); open(f, "w").write("\n".join(S) + "\n"); print("->", os.path.relpath(f, ROOT))
if __name__ == "__main__": main()
