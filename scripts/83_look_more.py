#!/usr/bin/env python3
"""Paper 4: the structure of every file in a downloaded data set. Script 71 shows only three files of each folder; this shows all of them.
Written December 23, 2026. It prints names, sizes, columns and counts; no participant IDs and no outcomes. Nothing is changed.

  python3 scripts/83_look_more.py fan_2023 [another folder of data-raw/ ...]
Writes output/download_check_NAME.txt.
"""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.dirname(HERE))
s = importlib.util.spec_from_file_location("check71", os.path.join(HERE, "71_check_downloads.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
LOOK = {".csv": m.check_csv, ".tsv": m.check_csv, ".txt": m.check_csv, ".dat": m.check_csv, ".xlsx": m.check_xlsx, ".json": m.check_json, ".mat": m.check_mat, ".md": m.check_doc}
if not sys.argv[1:]: sys.exit("Which folder of data-raw/? For example: python3 scripts/83_look_more.py fan_2023")
for name in sys.argv[1:]:
    folder = os.path.join("data-raw", os.path.basename(name))
    if not os.path.isdir(folder) or "chavez" in name.lower(): print(f"{folder} is not there"); continue
    m.lines.clear(); m.say(f"=== {folder}, every file")
    for d, sub, files in sorted(os.walk(folder)):
        sub.sort()
        for f in sorted(files):
            p = os.path.join(d, f); n = os.path.getsize(p); ext = os.path.splitext(f)[1].lower(); m.say(f"  {os.path.relpath(p, 'data-raw')}  ({m.size(n)})")
            if n > m.MAX_BYTES or ext not in LOOK: continue
            try: (m.check_doc if m.DOC.search(f) and ext == ".txt" else LOOK[ext])(p)
            except Exception as e: m.say(f"    could not read: {type(e).__name__}: {e}")
    out = f"output/download_check_{os.path.basename(name)}.txt"; os.makedirs("output", exist_ok=True); open(out, "w").write("\n".join(m.lines) + "\n"); print(f"\nWrote {out}")
