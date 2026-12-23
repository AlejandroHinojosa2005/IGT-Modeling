#!/usr/bin/env python3
"""Paper 4: download public data sets in which people learn from gains AND losses. Written December 23, 2026.

  python3 scripts/82_get_loss_data.py               # all of them; a data set that is there already is skipped
  python3 scripts/82_get_loss_data.py fan_2023      # only the ones named
Each goes to its own folder in data-raw/ (never pushed). A line for every download goes to data-raw/download_log.txt: source, title, licence,
date, size and SHA-256. Then script 71 prints the structure of the files (names, columns, counts; no participant IDs and no outcomes) to
output/download_check_losses.txt. Nothing here is analyzed. Before the network sees any of these people, they are split and locked.

  fan_2023            Fan, Gershman & Phelps, Nature Human Behaviour. Two-armed bandit, 30 rounds of 10, points won and lost, each arm steady or
                      drifting; 985 people in two experiments. The same game as Witte et al.'s, but with losses
  aylward_2019        Aylward et al., Nature Human Behaviour. Four-armed bandit, gain and loss drift apart, both can come on one trial; 132 people
  mkrtchian_2023      Mkrtchian et al., Computational Psychiatry. The same kind of four-armed bandit; 50 people, twice
  bavard_2018         Bavard et al., Nature Communications. Pairs of options for gains and for losses; 60 people
  salem_garcia_2023   Salem-Garcia et al., Psychological Review. Pairs of options for gains and for losses, ten experiments
  vrizzi_2025         Vrizzi et al., Nature Mental Health. Pairs of options for gains and for losses, each person about 5 months apart
Needs curl (every Mac has it) and Python 3; scipy only to look into MATLAB files.
"""
import datetime, hashlib, importlib.util, json, os, shutil, subprocess, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RAW = os.path.join(ROOT, "data-raw")
SETS = {"fan_2023": ("osf", "y6urc"), "aylward_2019": ("osf", "ub6j7"), "mkrtchian_2023": ("osf", "n7czx"), "bavard_2018": ("github", "sophiebavard/Magnitude"),
        "salem_garcia_2023": ("figshare", "20226138"), "vrizzi_2025": ("github", "hrl-team/test_retest")}

class Failed(Exception): pass
def curl(url, out=None):
    r = subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "--connect-timeout", "30", "--max-time", "7200", "-A", "paper4-download"] + (["-o", out] if out else []) + [url], capture_output=True)
    if r.returncode: raise Failed(f"could not get {url}: {r.stderr.decode(errors='replace').strip()[:200]}")
    return r.stdout
def api(url):
    try: return json.loads(curl(url))
    except ValueError: raise Failed(f"{url} did not answer as expected")
def digest(path, kind="sha256"):
    h = hashlib.new(kind)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def unzip(path, to):
    try:
        with zipfile.ZipFile(path) as z: z.extractall(to)                    # extractall keeps every file inside the folder
    except zipfile.BadZipFile: raise Failed(f"{os.path.basename(path)} is not a complete zip file")

def osf(code, to):
    """The project and all its parts: each part has its own storage."""
    todo, got = [f"https://api.osf.io/v2/guids/{code}/"], []
    while todo:
        d = api(todo.pop(0))["data"]; i, a = d["id"], d["attributes"]; print(f"  OSF {i}: {a.get('title')}", flush=True)
        url = d["relationships"].get("children", {}).get("links", {}).get("related", {}).get("href")
        while url: c = api(url); todo += [x["links"]["self"] for x in c["data"]]; url = c["links"].get("next")
        url = d["relationships"].get("files", {}).get("links", {}).get("related", {}).get("href"); names = [x["attributes"]["name"] for x in api(url)["data"]] if url else ["osfstorage"]
        other = [n for n in names if n != "osfstorage"]
        if other: print(f"    note: this part also links to {', '.join(other)}; not downloaded")
        z = os.path.join(to, f"osf_{i}.zip"); curl(f"https://files.osf.io/v1/resources/{i}/providers/osfstorage/?zip=", z); folder = os.path.join(to, i); os.makedirs(folder, exist_ok=True); unzip(z, folder)
        got.append((z, f"https://osf.io/{i}/", a.get("title"), "see the page", f"changed {str(a.get('date_modified'))[:10]}"))
    return got
def github(repo, to):
    d = api(f"https://api.github.com/repos/{repo}"); print(f"  GitHub {repo}", flush=True); branch = d["default_branch"]; c = api(f"https://api.github.com/repos/{repo}/commits/{branch}")["sha"]
    z = os.path.join(to, "github.zip"); curl(f"https://api.github.com/repos/{repo}/zipball/{c}", z); unzip(z, to)
    return [(z, f"https://github.com/{repo}", d.get("description") or repo, (d.get("license") or {}).get("name") or "none given", f"commit {c[:10]}")]
def figshare(code, to):
    d = api(f"https://api.figshare.com/v2/articles/{code}"); print(f"  figshare {code}: {d['title']}", flush=True); got = []
    for f in d["files"]:
        p = os.path.join(to, os.path.basename(f["name"])); curl(f["download_url"], p); md5 = f.get("supplied_md5") or f.get("computed_md5")
        if md5 and digest(p, "md5") != md5: raise Failed(f"{f['name']} arrived damaged")
        if p.lower().endswith(".zip"): unzip(p, p[:-4])
        got.append((p, d.get("doi") and f"https://doi.org/{d['doi']}" or f"figshare {code}", d["title"], (d.get("license") or {}).get("name") or "none given", f"version {d.get('version')}"))
    return got

def main():
    names = sys.argv[1:] or list(SETS); bad = [n for n in names if n not in SETS]
    if bad: sys.exit(f"Unknown: {', '.join(bad)}. Known: {', '.join(SETS)}")
    if not os.path.isdir(RAW): sys.exit("data-raw/ not found. Run this in the project folder.")
    day = datetime.datetime.now().strftime("%Y-%m-%d %H:%M"); fine, failed = [], []
    for n in names:
        to, part = os.path.join(RAW, n), os.path.join(RAW, n + ".part"); print(f"\n{n}", flush=True)
        if os.path.isdir(to): print("  here already, skipped"); fine.append(n); continue
        shutil.rmtree(part, ignore_errors=True); os.makedirs(part); kind, code = SETS[n]
        try: got = {"osf": osf, "github": github, "figshare": figshare}[kind](code, part)
        except (Failed, KeyError, OSError) as e: print(f"  FAILED: {e}"); failed.append(n); shutil.rmtree(part, ignore_errors=True); continue
        with open(os.path.join(RAW, "download_log.txt"), "a") as log:
            for p, source, title, licence, version in got: log.write(f"{day} | {n} | {source} | {title} | licence: {licence} | {version} | {os.path.basename(p)} | {os.path.getsize(p)} bytes | sha256 {digest(p)}\n")
        os.rename(part, to); fine.append(n); print(f"  done: {sum(os.path.getsize(p.replace(part, to, 1)) for p, *_ in got) / 1e6:.1f} MB")
    if fine:
        s = importlib.util.spec_from_file_location("check71", os.path.join(HERE, "71_check_downloads.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); os.chdir(ROOT); m.lines.clear()
        m.say(f"Structure of the data sets with losses, {day}."); m.say(f"Downloaded: {', '.join(fine)}. Failed: {', '.join(failed) or 'none'}.")
        for n in fine: m.check_folder(os.path.join("data-raw", n))
        os.makedirs("output", exist_ok=True); open("output/download_check_losses.txt", "w").write("\n".join(m.lines) + "\n")
    print(f"\n{len(fine)} of {len(names)} data sets are here." + (f" Failed: {', '.join(failed)}. Run this again for them; the others are kept." if failed else "") + "\nThe structure is in output/download_check_losses.txt (Claude can read it).")
    sys.exit(bool(failed))
if __name__ == "__main__": main()
