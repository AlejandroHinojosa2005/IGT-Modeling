#!/usr/bin/env python3
"""Paper 4: load every training task for the networks and the models. Training and validation people only. Written December 27, 2026.
It takes over from script 87, which knows only Fan et al. (and still loads them).

  d = tasks.load("bahrami", "train")          # or "validation". Test people are refused; only the registered scoring script may ask for them
The tasks
  bahrami      four options, payoffs drift, 150 choices, no losses (Bahrami & Navajas, 2020)
  restless     four options, payoffs drift, 200 choices, no losses (Witte et al., 2025, session 1)
  two-armed    two options, 30 games of 10 choices, no losses; each option is labeled steady or fluctuating (Witte et al., session 1)
  horizon      two options, 80 games: 4 forced picks, then 1 or 6 free ones; the player knows how many (Witte et al., session 1)
  fan          the two-armed game with wins and losses (Fan et al., 2023)
  four-losses  four options; each pick can bring a win, a loss, both or nothing; the chances drift. Aylward et al. (2019), 200 choices in safety and 200 under threat of shock,
               and Mkrtchian et al. (2023), session 1, 200 choices. The same kind of game, so they are one task here (few people each); "source" tells them apart
What a dict holds (rows x trials): choice, gain, loss, left, reset, score, seen as in script 80; person (whose row it is); cue (what the screen shows before the choice, for the floor);
screen (the same as numbers, for the ceiling; only where the screen tells something); size (the one number that gains and losses of the task are divided by: root mean square over the
training people); source (which data set a row is from); K = n_options; batch.
Rules of the plan that are kept here: first sessions only; people whom the authors excluded, or with fewer than 80% valid choices, are left out; no questionnaire, symptom or group label
is used. (Aylward's files are split into people with and without symptoms. Both are read; which one a person is in goes nowhere.)

  ~/.venvs/p4/bin/python scripts/93_p4_tasks.py          # loads everything, checks it, and writes counts to output/p4/tasks_check.txt
"""
import collections, csv, glob, importlib.util, os, re, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RAW = os.path.join(ROOT, "data-raw"); sys.path.insert(0, HERE)
from p4_split import people
MISSING = {"", "NA", "NaN", "nan", "null"}; NAMES = ("bahrami", "restless", "two-armed", "horizon", "fan", "four-losses"); LOSSES = ("fan", "four-losses"); SHORT = ("two-armed", "horizon", "fan")

def find(pattern):
    p = sorted(glob.glob(os.path.join(RAW, pattern), recursive=True)); return p if p else sys.exit(f"Not found: data-raw/{pattern}")
def read(path, who, ok, cols, sep=","):
    """{person: rows of the named columns}, in the order of the file, for the people in ok only. Nothing else of a row is looked at."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f, delimiter=sep); h = next(r); w, k = h.index(who), [h.index(c) for c in cols]
        for x in r:
            if x[w] in ok: out.setdefault(x[w], []).append([np.nan if x[c] in MISSING else x[c] if not re.match(r"^-?[0-9.]", x[c]) else float(x[c]) for c in k])
    return out
def pack(choice, gain, loss, who, K, batch, score=None, seen=None, left=None, cue=None, screen=None, source=None, note=""):
    """choice with NaN where nothing was chosen. Drops people with fewer than 80% valid free choices."""
    n, T = choice.shape; ok = ~np.isnan(choice); free = np.ones((n, T)) if score is None else score; real = np.ones((n, T)) if seen is None else seen; names, person = np.unique(who, return_inverse=True); person = person.ravel()
    valid = np.bincount(person, (ok * free).sum(1)) / np.bincount(person, free.sum(1)); keep = (valid >= .8)[person]; again = np.unique(person[keep], return_inverse=True)[1].ravel(); f = lambda v: np.asarray(v, np.float32)[keep]; reset = np.zeros((n, T)); reset[:, 0] = 1
    d = dict(choice=np.where(ok, choice, 0).astype(np.int32)[keep], gain=f(np.where(ok, np.nan_to_num(gain), 0) * real), loss=f(np.where(ok, np.nan_to_num(loss), 0) * real), left=f(np.zeros((n, T)) if left is None else left), reset=f(reset), score=f(free * ok), seen=f(real * ok), n_options=K, batch=batch,
             person=again, cue=np.zeros((n, T), int)[keep] if cue is None else cue[keep], source=(np.zeros(n, int) if source is None else source)[keep], dropped=int((valid < .8).sum()), note=note)
    if screen is not None: d["screen"] = f(screen)
    return d
def rms(d): on = d["seen"] > 0; return float(np.sqrt((d["gain"][on] ** 2 + d["loss"][on] ** 2).mean()))

# ------------------------------------------------------------------ the tasks, in points
def bahrami(ok):
    R = read(find("bahrami_navajas_2020/**/DataAllSubjectsRewards.csv")[0], "id", ok, ["choice", "reward"]); ids = sorted(R); X = np.array([R[i] for i in ids]); assert X.shape[1:] == (150, 2)
    return pack(X[..., 0] - 1, X[..., 1], 0 * X[..., 1], np.array(ids), 4, 64)
def restless(ok):
    R = read(find("witte_2025/**/data/finalRestlessSession1.csv")[0], "ID", ok, ["trial", "chosen", "reward"]); ids = sorted(R); X = np.array([sorted(R[i]) for i in ids]); assert X.shape[1:] == (200, 3) and (X[..., 0] == np.arange(1, 201)).all()
    return pack(X[..., 1], X[..., 2], 0 * X[..., 2], np.array(ids), 4, 64)
def games(R, blocks, name):
    ids = sorted(R); X = np.array([sorted(R[i], key=lambda r: (r[0], r[1])) for i in ids], object); assert X.shape[1] == blocks * 10, f"{name}: not {blocks} games of 10 rows"
    X = X.reshape(len(ids) * blocks, 10, -1); assert (X[..., 1].astype(float) == np.arange(1, 11)).all() and (X[..., 0] == X[:, :1, 0]).all(), f"{name}: the rows are not {blocks} games of trials 1 to 10"; return np.repeat(np.array(ids), blocks), X
def two_armed(ok):
    who, X = games(read(find("witte_2025/**/data/final2armedBanditSession1.csv")[0], "ID", ok, ["block", "trial", "chosen", "reward", "cond"]), 30, "two-armed"); c = X[..., 4]; assert (c == c[:, :1]).all(); code = {"FS": 0, "SF": 1, "FF": 2, "SS": 3}          # as in Fan et al.
    drifts = np.stack([np.vectorize(lambda s: s[k] == "F")(c) for k in (0, 1)], -1); return pack(X[..., 2].astype(float), X[..., 3].astype(float), np.zeros(c.shape), who, 2, 960, cue=np.vectorize(code.get)(c), screen=drifts)
def horizon(ok):
    who, X = games(read(find("witte_2025/**/data/finalHorizonSession1.csv")[0], "ID", ok, ["block", "trial", "chosen", "reward", "Horizon"]), 80, "horizon"); H = X[:, :1, 4].astype(float); assert np.isin(H, (5, 10)).all() and (X[..., 4].astype(float) == H).all(); t = np.arange(10)[None]
    free = H - 4; on = (t < H) * 1.; score = on * (t >= 4); after = np.clip(free - np.maximum(t - 3, 0), 0, 6); before = np.clip(free - np.maximum(t - 4, 0), 0, 6) * on          # choices left after the trial (the network is told this with the outcome); choices left at the choice, itself included
    choice = X[..., 2].astype(float); assert (np.isnan(choice) == (on == 0)).all(); cue = np.where(H == 5, 0, 1 + np.maximum(t - 4, 0)).astype(int)
    return pack(choice, X[..., 3].astype(float), np.zeros(choice.shape), who, 2, 960, score=score, seen=on, left=after / 6, cue=cue, screen=np.stack([before / 6, np.broadcast_to(H == 10, before.shape)], -1))
def four_losses(ok_a, ok_m):
    import scipy.io; C, G, L, who, src, cue, out = [], [], [], [], [], [], 0
    for k, c in enumerate(("Safe", "Threat")):
        for g in ("HC", "Anx"):
            R = read(find(f"aylward_2019/**/BanditDataforR{c}{g}Anon.txt")[0], "subjID", {i[len(g) + 1:] for i in ok_a if i.startswith(g + "-")}, ["choice", "gain", "loss"], "\t")
            for i in sorted(R): x = np.array(R[i]); assert x.shape == (200, 3) and (x[:, 1] >= 0).all() and (x[:, 2] <= 0).all(); C.append(x[:, 0] - 1); G.append(x[:, 1]); L.append(-x[:, 2]); who.append(f"a-{g}-{i}"); src.append(0); cue.append(k)
    for p in find("mkrtchian_2023/**/BanditTask/session1/*.mat"):
        m = re.search(r"[123](\d{3})(_excluded)?\.mat$", p)
        if not m or m.group(1) not in ok_m: continue
        if m.group(2): out += 1; continue
        x = scipy.io.loadmat(p, variable_names=["choice", "win", "loss"]); c, w, l = (x[k].ravel().astype(float) for k in ("choice", "win", "loss")); assert c.shape == (200,) and np.isin(c, (1, 2, 3, 4)).all(); C.append(c - 1); G.append(w); L.append(l); who.append(f"m-{m.group(1)}"); src.append(1); cue.append(2)
    return pack(np.array(C), np.array(G), np.array(L), np.array(who), 4, 64, cue=np.repeat(np.array(cue)[:, None], 200, 1), source=np.array(src), note=f"{out} left out because the authors excluded them")
def fan(part, allow_test):
    s = importlib.util.spec_from_file_location("p4data", os.path.join(HERE, "87_p4_data.py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    if part == "test": people("fan", "test", allow_test); real = m.people; m.people = lambda d, g, *_: real(d, "test", allow_test) if g == "validation" else real(d, g); part = "validation"          # the test people take the place of the validation people; the scale stays the training people's
    d = m.fan(part); return dict(d, source=np.zeros(len(d["choice"]), int), dropped=0, note="")
_size, _have = {}, {}
def load(name, part, allow_test=False):
    if (name, part) in _have: return _have[name, part]
    if name == "fan": d = fan(part, allow_test)
    else:
        def get(g): t = allow_test and g == "test"; return four_losses(people("aylward", g, t), people("mkrtchian", g, t)) if name == "four-losses" else {"bahrami": bahrami, "restless": restless, "two-armed": two_armed, "horizon": horizon}[name](people("bahrami" if name == "bahrami" else "witte", g, t))
        if name not in _size: _size[name] = rms(get("train"))
        d = get(part); s = _size[name]; d = dict(d, gain=d["gain"] / np.float32(s), loss=d["loss"] / np.float32(s), size=s)
    _have[name, part] = d; return d

def main():
    S = []; say = lambda s="": (S.append(s), print(s, flush=True)); ok = True; say(f"Paper 4, what the loader of the training tasks gives, {time.strftime('%Y-%m-%d %H:%M')}. Counts only.")
    for name in NAMES:
        for part in ("train", "validation"):
            d = load(name, part); on = d["seen"] > 0; n = d["person"].max() + 1; say(f"{name}, {part}: {n} people ({d['dropped']} more left out: fewer than 80% valid choices{'; ' + d['note'] if d['note'] else ''}), {int(d['score'].sum())} choices to predict, {d['choice'].shape[0]} rows of {d['choice'].shape[1]}, {d['n_options']} options")
            say(f"    outcomes: a win in {np.mean(d['gain'][on] > 0):.0%}, a loss in {np.mean(d['loss'][on] > 0):.0%}; divided by {d['size']:.3g}; largest after that {max(d['gain'].max(), d['loss'].max()):.2f}; cues on the screen: {len(np.unique(d['cue'][d['score'] > 0]))}; choices left: {sorted(set(np.round(6 * d['left'][on]).astype(int).tolist()))}")
            good = np.isfinite(d["gain"]).all() and d["choice"].min() == 0 and d["choice"].max() == d["n_options"] - 1 and (d["loss"].max() > 0) == (name in LOSSES) and (d["score"] <= d["seen"]).all(); ok &= bool(good); say("" if good else "    PROBLEM: something is not as it should be") if not good else None
        for data in {"fan": ["fan"], "four-losses": ["aylward", "mkrtchian"], "bahrami": ["bahrami"]}.get(name, ["witte"]):
            try: people(data, "test"); say(f"    PROBLEM: test people of {data} were given out"); ok = False
            except PermissionError: say(f"    test people of {data} are refused, as they should be")
    # do the labels of Witte's two-armed game mean what we think? The payoffs of an option called F must move from trial to trial, and choice 0 must be the first option
    R = read(find("witte_2025/**/data/final2armedBanditSession1.csv")[0], "ID", people("witte", "train"), ["block", "trial", "chosen", "reward", "reward1", "reward2", "cond"]); who, X = games(R, 30, "two-armed"); r = X[..., 4:6].astype(float); first = np.mean(X[..., 3].astype(float) == np.where(X[..., 2].astype(float) == 0, r[..., 0], r[..., 1])); c = X[:, 0, 6]; mv = np.abs(np.diff(r, axis=1)).mean(1)
    a, b = mv[:, 0][[x[0] == "F" for x in c]].mean(), mv[:, 0][[x[0] == "S" for x in c]].mean(); a2, b2 = mv[:, 1][[x[1] == "F" for x in c]].mean(), mv[:, 1][[x[1] == "S" for x in c]].mean(); good = first > .99 and a > b and a2 > b2; ok &= bool(good)
    say(f"\nWitte's labels: choice 0 is option 1 in {first:.1%} of the choices; payoffs change from trial to trial by {a:.1f} (option 1 called F), {b:.1f} (called S); {a2:.1f} and {b2:.1f} for option 2 -> {'PASS' if good else 'FAIL'}")
    R = read(find("witte_2025/**/data/finalHorizonSession1.csv")[0], "ID", people("witte", "train"), ["block", "trial", "chosen", "reward", "info", "reward1", "reward2"]); who, X = games(R, 80, "horizon"); ch = X[:, :4, 2].astype(float); n0 = (ch == 0).sum(1); info = X[:, 0, 4].astype(float); say(f"Horizon: shown option 1 once, twice, three times: {[int((n0 == k).sum()) for k in (1, 2, 3)]} games; the file's 'info' there: {[sorted(set(info[n0 == k].tolist())) for k in (1, 2, 3)]}")
    say("\n" + ("ALL CHECKS PASSED" if ok else "SOMETHING FAILED: do not use this loader")); out = os.path.join(ROOT, "output", "p4"); os.makedirs(out, exist_ok=True); open(os.path.join(out, "tasks_check.txt"), "w").write("\n".join(s for s in S if s is not None) + "\n"); sys.exit(not ok)
if __name__ == "__main__": main()
