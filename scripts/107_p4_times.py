#!/usr/bin/env python3
"""Paper 4, exploration: do response times show momentum? Written December 27, 2026, before any response time was looked at.

Momentum was found in choices alone. If the count S of recent stays is something real in the person, it should also show in how fast they are: in a sticky stretch staying is easy and leaving goes
against the pull. So, set before looking:
  the prediction   the higher S is, the faster people stay and the slower they leave: the coefficient of S x (stays or leaves) on log time is negative, z < -1.645, in every task
S comes from the choices before this one only, with the speed that the IGT gave (.23, script 100): nothing is fitted to these data. A count for the option (how long the present run is), the outcome
just seen, how close the choice was, the place in the game and the session, and slow spells are held constant, person by person; the test is over people.
Tasks: Bahrami, restless, two-armed, Fan (training and validation people). In the Horizon game most choices come after the computer's picks, so it is left out; the four-losses files have no times.
Cleaning: a time of zero or below is dropped; so is a time more than 8 robust standard deviations from the person's middle (log scale), and then
one more than 3 from what the person's regression expects; people with fewer than 60 usable choices are left out.

  ~/.venvs/p4/bin/python scripts/107_p4_times.py check      # made-up times: is the effect found where it is, and only there?
  ~/.venvs/p4/bin/python scripts/107_p4_times.py            # the people; some minutes
Writes output/p4/times/. Needs scripts 86, 87, 93 and 95.
"""
import os, sys
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import csv, importlib.util, multiprocessing as mp, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = os.path.join(ROOT, "output", "p4", "times"); PACE = .23; Z95 = 1.645
def load(name, file): s = importlib.util.spec_from_file_location(name, os.path.join(HERE, file)); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
TASKS = {"bahrami": (1, 150), "restless": (1, 200), "two-armed": (30, 10), "fan": (30, 10)}

# ------------------------------------------------------------------ the times, in the order of the loader's rows
def times(task, part):
    """Rows x trials, aligned with script 93's rows (before it drops people); and the choices, to check that they are the same rows."""
    T = load("p4tasks", "93_p4_tasks.py"); from p4_split import people
    if task == "fan":
        ok = people("fan", part); X = {}
        for k in (1, 2):
            with open(T.find(f"fan_2023/**/exp{k}_bandit_task_scale.csv")[0], newline="", encoding="utf-8-sig") as f:
                r = csv.reader(f); h = next(r); who = h.index("sub"); c = [h.index(q) for q in ("block", "trial", "C", "rt")]
                for x in r:
                    if f"{k}-{x[who]}" in ok: X.setdefault(f"{k}-{x[who]}", []).append([float(x[q]) if x[q] not in T.MISSING else np.nan for q in c])
    else:
        pat, who, c, data = {"bahrami": ("bahrami_navajas_2020/**/DataAllSubjectsRewards.csv", "id", ["choice", "rt"], "bahrami"), "restless": ("witte_2025/**/data/finalRestlessSession1.csv", "ID", ["trial", "chosen", "rt"], "witte"), "two-armed": ("witte_2025/**/data/final2armedBanditSession1.csv", "ID", ["block", "trial", "chosen", "rt"], "witte")}[task]; X = T.read(T.find(pat)[0], who, people(data, part), c)
        if task == "bahrami": X = {k: [[1, i + 1, *r] for i, r in enumerate(v)] for k, v in X.items()}
        if task == "restless": X = {k: [[1, *r] for r in v] for k, v in X.items()}
    g, t = TASKS[task]; A = np.array([sorted(X[k], key=lambda r: (r[0], r[1])) for k in sorted(X)], float); assert A.shape[1] == g * t; return A[..., 2], A[..., 3]
def align(task, part):
    """People x (games x trials): choice (from 0), net outcome, usable, time."""
    T = load("p4tasks", "93_p4_tasks.py"); d = T.load(task, part); g, t = TASKS[task]; n = d["person"].max() + 1; f = lambda k: d[k].reshape(n, g * t); ch, rt = times(task, part); base = 1 if task == "bahrami" else 0
    valid = np.isfinite(ch).mean(1) >= .8; ch, rt = ch[valid] - base, rt[valid]; on = f("score") > 0; assert len(ch) == n and (np.where(on, ch, 0) == np.where(on, f("choice"), 0)).all(), f"{task}: the times are not in the order of the choices"; return f("choice"), f("gain") - f("loss"), on, rt

# ------------------------------------------------------------------ the regression, one for each person
NAMES = ["S, when staying or leaving", "stays (against leaves)", "S x stays: THE PREDICTION", "log run x stays", "last outcome", "last outcome was a loss", "last outcome x stays", "how close the choice was", "log place in the game", "log place in the session"]
def design(ch, y, on, rt, games, T, K):
    """For one person: rows of predictors and log time. The closeness of the choice comes from a plain learner (speed .4), the same for everyone."""
    lt = np.full(len(ch), np.nan); good = on & np.isfinite(rt) & (rt > 0); lt[good] = np.log(rt[good]); mid = np.nanmedian(lt); mad = 1.4826 * np.nanmedian(np.abs(lt - mid)); lt[np.abs(lt - mid) > 8 * max(mad, 1e-6)] = np.nan; X, Y, I = [], [], []
    for g in range(games):
        S, run, last, Q = 0., 0, -1, np.full(K, 0.)
        if g == 0: Q0 = 0.
        Q[:] = Q0; yl = 0.
        for t in range(T):
            i = g * T + t
            if not on[i]: continue
            k = ch[i]; stay = k == last; q = np.sort(Q)[::-1]
            if last >= 0 and np.isfinite(lt[i]): s = .5 if stay else -.5; X.append([S, s, S * s, np.log(run) * s, yl, float(yl < 0), yl * s, -(q[0] - q[1]), np.log(t + 1), np.log(i + 1)]); Y.append(lt[i]); I.append(i)
            if last >= 0: S += PACE * (stay - S)
            run = run + 1 if stay else 1; Q[k] += .4 * (y[i] - Q[k]); Q0 = .98 * Q0 + .02 * y[i]; last, yl = k, y[i]
    return np.array(X), np.array(Y), np.array(I)
def one(a):
    X, Y, I = design(*a)
    if len(Y) < 60: return None
    use = np.array([j for j in range(X.shape[1]) if X[:, j].std() > 1e-9]); Z = X[:, use] - X[:, use].mean(0); st = X[:, 1] > 0
    if 2 not in use or st.sum() < 10 or (~st).sum() < 10: return None
    A = np.c_[np.ones(len(Y)), Z]; b = np.linalg.lstsq(A, Y, rcond=None)[0]
    for r in range(3):
        e = Y - A[:, :len(use) + 1] @ b[:len(use) + 1]          # slow spells: what was left over at the choice before is held constant (not that time itself: it holds the effects of the earlier choice)
        if r == 1: A = np.c_[A, np.r_[0, np.where(np.diff(I) == 1, e[:-1], 0)]]; b = np.linalg.lstsq(A, Y, rcond=None)[0]
        e = Y - A @ b; ok = np.abs(e) < 3 * max(1.4826 * np.median(np.abs(e - np.median(e))), 1e-6); b = np.linalg.lstsq(A[ok], Y[ok], rcond=None)[0]          # odd times are judged by what the regression expects, not by their size: else slow early choices drop out, and that alone makes an effect
    out = np.full(X.shape[1], np.nan); out[use] = b[1:len(use) + 1]; hi = X[:, 0] > np.median(X[:, 0]); m = lambda w: np.nan if w.sum() < 5 else np.exp(Y[w].mean()); return out, [m(st & ~hi), m(st & hi), m(~st & ~hi), m(~st & hi)], len(Y)
def z_of(x): x = x[np.isfinite(x)]; return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
def study(name, sets, games, T, K, say):
    jobs = [(c[i], y[i], on[i], rt[i], games, T, K) for c, y, on, rt in sets for i in range(len(c))]
    with mp.get_context("spawn").Pool(int(os.environ.get("P4_CORES", max(2, (os.cpu_count() or 2) - 2)))) as P: R = [r for r in P.map(one, jobs, 8) if r]
    B = np.array([r[0] for r in R]); m = np.nanmedian(np.array([r[1] for r in R]), 0); z = z_of(B[:, 2]); say(f"\n{name}: {len(R)} of {len(jobs)} people, {sum(r[2] for r in R)} choices\n  Middle person's time (the file's units): staying {m[0]:.0f} when restless, {m[1]:.0f} when sticky; leaving {m[2]:.0f} when restless, {m[3]:.0f} when sticky   (S below or above the person's middle)")
    say(f"  {'effect on log time':34s}{'mean':>9s}{'z':>8s}{'share below 0':>15s}"); [say(f"  {n:34s}{np.nanmean(B[:, j]):+9.3f}{z_of(B[:, j]):8.1f}{np.nanmean(B[:, j] < 0):15.0%}") for j, n in enumerate(NAMES)]
    lo, hi = B[:, 0] + .5 * B[:, 2], B[:, 0] - .5 * B[:, 2]; say(f"  From S = 0 to S = 1: staying gets {100 * (np.exp(np.nanmean(lo)) - 1):+.0f}% slower or faster (z {z_of(lo):.1f}), leaving {100 * (np.exp(np.nanmean(hi)) - 1):+.0f}% (z {z_of(hi):.1f}). The prediction {'HOLDS' if z < -Z95 else 'does not hold'} (z {z:.1f})"); return z

def check(say):
    say("Check on made-up times (no person's data)"); ok = True
    for name, eff, want in (("choices with momentum, times without it", 0., False), ("choices and times with momentum", .3, True)):
        rng = np.random.default_rng([107, int(want)]); n, T = 150, 200; ch, y, rt = np.zeros((n, T), int), np.zeros((n, T)), np.zeros((n, T)); mu = rng.normal(0, 1, (n, 4)); Q = np.zeros((n, 4)); S = np.zeros(n); last = np.full(n, -1); r = np.arange(n); a = rng.normal(6.5, .4, n); e = np.zeros(n); run = np.zeros(n)
        for t in range(T): L = np.eye(4)[np.maximum(last, 0)] * (last >= 0)[:, None]; z = 2 * Q + 2.5 * S[:, None] * L; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); j = np.minimum((p.cumsum(1) > rng.random((n, 1))).argmax(1), 3); st = j == last; q = np.sort(Q, 1); e = .4 * e + .25 * rng.normal(size=n); rt[:, t] = np.exp(a - .1 * np.log(t + 1) - .1 * (q[:, 3] - q[:, 2]) + .15 * ~st - eff * (S - .4) * np.where(st, 1, -1) + e); o = mu[r, j] + .3 * rng.normal(size=n); S += PACE * (st - S) * (last >= 0); ch[:, t], y[:, t] = j, o; Q[r, j] += .4 * (o - Q[r, j]); last = j; mu = .98 * mu + .2 * rng.normal(size=mu.shape)
        z = study(name, [(ch, y, np.ones((n, T), bool), rt)], 1, T, 4, say); good = (z < -3) if want else abs(z) < 2.6; ok &= bool(good); say(f"  {'PASS' if good else 'FAIL'}")
    say("\n" + ("ALL CHECKS PASSED" if ok else "SOMETHING FAILED")); return ok
def main():
    os.makedirs(OUT, exist_ok=True); S = []; say = lambda s="": (S.append(s), print(s, flush=True)); say(f"Paper 4, exploration: do response times show momentum? {time.strftime('%Y-%m-%d %H:%M')}")
    if "check" in sys.argv: ok = check(say); open(os.path.join(OUT, "check.txt"), "w").write("\n".join(S) + "\n"); sys.exit(not ok)
    say(f"Training and validation people; test people were not read. S: the count of recent stays, speed {PACE} from the IGT; nothing is fitted here but the regressions."); z = {}
    for t, (g, T) in TASKS.items(): z[t] = study(t, [align(t, part) for part in ("train", "validation")], g, T, 2 if g > 1 else 4, say)
    say("\nIn one place, z of the prediction (it should be below -1.645 in every task): " + ", ".join(f"{k} {v:.1f}" for k, v in z.items())); open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(S) + "\n"); print("-> output/p4/times/summary.txt")
if __name__ == "__main__": main()
