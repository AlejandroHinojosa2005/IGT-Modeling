"""Paper 4: the fingerprints of the data files that the registration names. Written December 28, 2026, before it was sent in.

data-raw/download_log.txt holds the checksums of most downloads. Three sets are not in it: Dubois & Hauser (2022), the
Steingroever pool and Ahn et al. (2014). This script adds them, and checks that the files the scripts read today are still
the ones in the log. It takes checksums only. No choice, payoff or person is looked at or printed.

  - One file: its SHA-256, compared with the log (or with the value in registration H3DSB, for the pool).
  - A zip of a whole OSF project: its SHA-256, compared with the log.
  - Dubois & Hauser: GitHub's own fingerprint (blob SHA-1) of each of the 823 files, put in one list by name; the SHA-256 of
    that list must be the one of the public repository at commit acd2f5f (its last commit, August 5, 2021, tag v1.0).
  - Ahn et al.: the SHA-256 of each of the three files.

Usage (from the project folder; it reads data-raw/, so Alejandro runs it; less than a minute):
  python3 scripts/117_p4_data_files.py                  writes output/p4/data_files.txt
"""
import hashlib
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data-raw")
DUBOIS = "2ad8334a91b74e36a475be1e25410b8a441f422f1c48376306a6ae6777218cdf"  # 823 files of github.com/MagDub/MFweb-data, acd2f5f
POOL = "aa65bc273175be91d6e8594f678683c33d10dbecf2fd80353ff6c05932798da2"  # as given in registration H3DSB
W = "witte_2025/ra7su-osfstorage-archive/data/"
SINGLE = [("Bahrami & Navajas (2020)", "bahrami_navajas_2020/f3t2a-osfstorage-archive/DataAllSubjectsRewards.csv"),
          ("Witte et al. (2025), restless bandit, session 1", W + "finalRestlessSession1.csv"),
          ("Witte et al. (2025), two-armed bandit, session 1", W + "final2armedBanditSession1.csv"),
          ("Witte et al. (2025), Horizon task, session 1", W + "finalHorizonSession1.csv")]
ZIPS = [("Fan et al. (2023), the whole OSF project", "fan_2023/osf_y6urc.zip"),
        ("Aylward et al. (2019), the whole OSF project", "aylward_2019/osf_ub6j7.zip"),
        ("Mkrtchian et al. (2023), the whole OSF project", "mkrtchian_2023/osf_n7czx.zip")]
AHN = ["IGTdata_healthy_control.txt", "IGTdata_amphetamine.txt", "IGTdata_heroin.txt"]
out, good = [], True


def say(s=""):
    out.append(s)
    print(s, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def blob(path):
    b = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def result(name, path, got, want, where):
    global good
    good &= got == want
    say(f"{'SAME AS ' + where if got == want else 'DIFFERENT FROM ' + where}: {name}\n    {path}\n    {got}")


if not os.path.isdir(RAW):
    sys.exit("data-raw/ not found. Run this in the project folder.")
log = open(os.path.join(RAW, "download_log.txt"), encoding="utf-8").read()
say(f"Paper 4, the data files (scripts/117_p4_data_files.py), {time.strftime('%Y-%m-%d %H:%M')}. Checksums only.\n")
for name, p in SINGLE + ZIPS:
    h = sha256(os.path.join(RAW, p))
    line = next((x for x in log.splitlines() if h in x and (p in x or os.path.basename(p) in x)), None)
    result(name, p, h, h if line else "", "THE LOG")
top = os.path.join(RAW, "dubois_hauser_2022", "MFweb-data-main")
files = sorted((os.path.relpath(os.path.join(d, f), top).replace(os.sep, "/") for d, _, fs in os.walk(top) for f in fs if f != ".DS_Store"), key=str.encode)
h = hashlib.sha256("".join(f"{blob(os.path.join(top, f))}  {f}\n" for f in files).encode()).hexdigest()
result(f"Dubois & Hauser (2022), {len(files)} files", "dubois_hauser_2022/MFweb-data-main", h, DUBOIS, "THE PUBLIC REPOSITORY AT COMMIT acd2f5f")
result("Steingroever et al. (2015), the pool", "IGTdata.rdata", sha256(os.path.join(RAW, "IGTdata.rdata")), POOL, "REGISTRATION H3DSB")
for f in AHN:
    say(f"NOT RECORDED BEFORE: Ahn et al. (2014)\n    ahn2014/{f}\n    {sha256(os.path.join(RAW, 'ahn2014', f))}")
say("\n" + ("ALL FILES ARE THE ONES THAT WERE DOWNLOADED" if good else "SOME FILES DIFFER: do not register before this is explained"))
with open(os.path.join(ROOT, "output", "p4", "data_files.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
sys.exit(0 if good else 1)  # added December 29, 2026: a job that runs this stops if a file differs
