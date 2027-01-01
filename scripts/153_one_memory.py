#!/usr/bin/env python3
"""Supernova, step 3: one memory in place of habit, route and two-step route. Alejandro's idea ("you just get what you get from the first one for free"). Written December 31, 2026, while script 152 was running: its first round was seen (the gears join), its result was not

THE IDEA. Habit, the route and the two-step route ask the same question with more and more of the past: what do I pick (0 decks back), what do I pick after this deck (1 back), what do I pick after these two (2 back)? A deeper table knows more, but it fills slowly.
So every depth starts from the shallower one and trusts itself more, the more often it was used:
    guess(depth) = (count x own table + k x guess(depth - 1)) / (count + k),   the shallowest one starts from equal chances
and the pull on a deck is b x the guess of the deepest one. Language models of the 1990s filled up their tables like this. b and k are a person's own numbers, k is the same at every depth
SIX VERSIONS
  what it counts      "all": every next pick, also staying on the deck. "moves": the game is read as a row of visits (A B B C = A, B, C); every depth counts where the person went next, the last deck gets no pull, and staying is left to momentum
  how it forgets      "never": plain counts, two numbers (b, k). "fades": at every use of a row the older uses count f times less, the same f at all depths, three numbers (b, k, f). "fades, not depth 0": the same, but the shallowest table does not fade, three numbers
Everything else stays as script 152 left it. Of habit, route and two-step route, those that are still in Supernova are taken out, and the memory comes in
RULES, set before the run (the same 400 open people, the same reader and scores as in script 152)
  1  A version MAY TAKE THE PLACE of the separate parts if it has fewer numbers for a person than they have, and everything that is lost by then, against the model where script 152's way UP ended, has an upper limit (one-sided 95%) below .001 per choice; or if it beats
     Supernova with z > 3 and by .001 or more
  2  Of the versions that may, the one with the fewest numbers is taken, and among these the one that predicts best. One with more numbers is taken in its place only if it beats it with z > 3 and by .001 or more. Then this is SUPERNOVA. If none may, the separate parts stay
  3  Described: what is lost without any memory; where the memory is better or worse; its numbers; the habit-only, one-back and two-back forms of the version that is taken (or predicts best): is every depth needed?
  4  THE LOCKED 200 are opened by this script (`open`), in place of script 152's own opening, once, after the frozen files are committed. Tests (a) and (b) of script 152 as they are written there. Then, only if a memory was taken: (c) if it has fewer numbers: IT IS NOT WORSE on
     the locked people if the upper limit (one-sided 95%) of its loss against the separate parts is below .001 per choice. If it has as many or more: IT IS BETTER if z > 1.645. With 200 people a miss can also mean that they are too few. All else is described
WHAT THE ONE MEMORY GIVES UP: habit, route and two-step route have three strengths of their own, also with different signs. Here one strength stands for all, and a deeper table takes the place of the shallower one and is not added to it. In the old two-step route "the last two" are the last two picks
Six versions are tried on people who were used for many models before; so the score of the chosen one is too good by a little.

  ~/.venvs/p4/bin/python scripts/153_one_memory.py check        # a minute or two
  ~/.venvs/p4/bin/python scripts/153_one_memory.py              # after script 152. If it stops, run it again: finished models are kept
  ~/.venvs/p4/bin/python scripts/153_one_memory.py open         # once: the locked people
Writes output/supernova/one_memory.txt, supernova_one.pkl and locked_result.txt. Needs scripts 149 to 152 and their work files (no file of data-raw). P4_CORES sets the cores; NOVA_TEST=folder: a small test on made-up people.
"""
import os, sys
import hashlib, importlib.util, multiprocessing as mp, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
s_ = importlib.util.spec_from_file_location("parts152", os.path.join(HERE, "152_supernova_parts.py")); P = importlib.util.module_from_spec(s_); sys.modules["parts152"] = P; s_.loader.exec_module(P)
S, np, jax, jnp, F32, TEST, OUT, get, save, gap, line = P.S, P.np, P.jax, P.jnp, P.F32, P.TEST, P.OUT, P.get, P.save, P.gap, P.line
WHAT, FORGET, DEPTHS = ("all", "moves"), ("never", "fades", "fades, not depth 0"), ("", ", 0 back only", ", up to 1 back"); LIM = .001
def label(what, forget, depth=""): return f"memory ({what}; {forget}{depth})"
SPEC = {label(w, f, d): (w, f, 2 - (d != "") - (d == DEPTHS[1])) for w in WHAT for f in FORGET for d in DEPTHS}          # name of the part: what it counts, how it forgets, the deepest depth
P.PARTS.update({n: dict(b_mem=(-10, 10, .3), log_k=(-3, 4, .1), **({} if f == "never" else dict(fade=(0, 1, 1.)))) for n, (w, f, _) in SPEC.items()}); P.LESS["route"] = dict(bT=0., tT=.3); OLD = ("habit", "route", "two-step route")
P.WORK = os.path.join(OUT, "memory_" + hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("149_nova_rematch.py", "151_supernova_reader.py", "152_supernova_parts.py", os.path.basename(__file__))) + repr((P.RENEW, P.DRAWS, P.WANDER)).encode()).hexdigest()[:10])

# ------------------------------------------------------------------ the memory
def uses(ch, what):
    """For every choice t and every depth: the picks that followed the earlier uses of the row that counts now, the latest first (choices x depths x uses x 4). A line of zeros = no such use, or (moves, depth 0) a visit to the deck where the person is now: it takes its turn in the
    fading but gives no pull. A draw's own fading can then be applied to all of them at once."""
    T = len(ch); U = np.zeros((T, 3, T - 1, 4), np.float32); one = np.eye(4, dtype=np.float32); rows, seen = {}, []          # seen: the picks (all) or the visits (moves) so far
    for t in range(T):
        for d in range(3):
            past = rows.get((d,) + tuple(seen[len(seen) - d:]), [])[::-1] if len(seen) >= d else []
            if past: U[t, d, :len(past)] = one[past]
            if what == "moves" and d == 0 and t: U[t, d, :, ch[t - 1]] = 0
        if what == "all" or t == 0 or ch[t] != ch[t - 1]:
            for d in range(3):
                if len(seen) >= d: rows.setdefault((d,) + tuple(seen[len(seen) - d:]), []).append(ch[t])
            seen.append(ch[t])
    return U
def guess(U, last, k, keep, what, deepest):
    """The guess of the deepest depth. U: depths x uses x 4; keep: for every depth, how much of its weight a use keeps when the row is used again."""
    even = jnp.full(4, .25, F32) if what == "all" else jnp.where(last.sum() > 0, (1 - last) / 3, .25); g = even; age = jnp.arange(U.shape[1], dtype=F32)
    for d in range(deepest + 1): n = (keep[d] ** age) @ U[d]; g = (n + k * g) / (n.sum() + k)
    return g
plain_fresh = P.fresh
def fresh(name):
    """Script 151 for script 152's reader, with the memory added to the pulls when the model has it."""
    m = plain_fresh(name); values, facts = m.values, m.facts; mine = lambda: next((SPEC[n] for n in SPEC if n == getattr(m, "memory", None)), None)
    def facts2(ch, net): q = mine(); return facts(ch, net) if q is None else {**facts(ch, net), "uses": uses(np.asarray(ch), q[0])}
    def values2(x, s, d):
        V = values(x, s, d); q = mine()
        if q is None: return V
        p = dict(zip(m.ORDER, m.natural(x))); keep = (1., 1., 1.) if q[1] == "never" else (1. if q[1] == FORGET[2] else p["fade"], p["fade"], p["fade"]); g = guess(d["uses"], d["last"], jnp.exp(p["log_k"]), keep, q[0], q[2]); return V + p["b_mem"] * (g if q[0] == "all" else g * (1 - d["last"]))
    m.facts, m.values = facts2, values2; return m
P.fresh = fresh; plain_reader = P.reader
def reader(model):
    m = plain_reader(model); m.memory = next((p for p in model[0] if p in SPEC), None); return m
P.reader = reader
def judge(a): return P.judge(a)
def locked_job(a): return P.locked_job(a)
def swap(now, part):
    """Supernova with this memory (or none) in place of what is left of habit and the routes."""
    gone = tuple(g for g in now[1] if g != "own speed of routes") + tuple(g for g in OLD if g not in now[1]); return (now[0] + ((part,) if part else ()), gone)
def size(model): return len(P.OLD_NUMBERS) - len({n for g in model[1] for n in P.LESS[g]}) + sum(len(P.PARTS[p]) for p in model[0])

def search(pool, say):
    t0 = time.time(); z = get(os.path.join(OUT, "supernova.pkl")); now, up_, group = z["model"], z["up"], z["groups"][z["model"]]
    def run(models):
        for i, (mo, t) in enumerate(pool.imap_unordered(judge, [(mo, group) for mo in models], 1), 1): print(f"  {P.name_of(mo)}: {t:.0f} minutes ({i}/{len(models)}); {(time.time() - t0) / 60:.0f} in all", flush=True) if t > .05 else None
    L = lambda mo: get(P.path(mo))["L"]; at = lambda mo: L(mo)[:, 1:].mean(); models = {label(w, f): swap(now, label(w, f)) for w in WHAT for f in FORGET}; none = swap(now, None); run([*dict.fromkeys((now, up_, none)), *models.values()]); ref, top = L(now), L(up_); left = [g for g in OLD if g not in now[1]]
    say(f"SUPERNOVA after step 2: {P.name_of(now)}; {size(now)} numbers for a person, {at(now):.4f} per choice (script 152 wrote {z['L'][:, 1:].mean():.4f})\nOf habit, route and two-step route it still has: {', '.join(left) or 'none of them'}\nWithout any of them: {at(none):.4f}; that loses {line(gap(ref, L(none)))}, {size(none)} numbers\n")
    say(f"{'ONE MEMORY IN THEIR PLACE':50s}{'numbers':>8s}{'per choice':>12s}   against Supernova: gain (z), better for; upper limit of all that is lost against {P.name_of(up_)}"); may = {}
    for n, mo in models.items():
        v, w = gap(L(mo), ref), gap(L(mo), top); up = -w[0] + 1.645 * w[1]; ok = (size(mo) < size(now) and up < LIM) or (v[2] > 3 and v[0] >= LIM); q = get(P.path(mo)); say(f"  {n:48s}{size(mo):>8d}{at(mo):>12.4f}   {line(v)}; {up:+.4f}   {'MAY TAKE THE PLACE' if ok else 'no'}{'  (few draws)' if q['left'][0] < 100 else ''}")
        if ok: may[n] = mo
    best = min(may, key=lambda n: (size(may[n]), -at(may[n]))) if may else None
    for n in sorted(may, key=lambda n: -at(may[n])):
        v = gap(L(may[n]), L(may[best]))
        if size(may[n]) > size(may[best]) and v[2] > 3 and v[0] >= LIM: say(f"  {n} has more numbers than {best}, but beats it: {line(v)}"); best = n; break
    show = best or max(models, key=lambda n: at(models[n])); taken = may[best] if best else now
    say("\n" + (f"TAKEN: {best}. SUPERNOVA is now {P.name_of(taken)}: {size(taken)} numbers for a person" if best else "NONE MAY: the separate parts stay")); w, f, _ = SPEC[show]; parts = {d: swap(now, label(w, f, d)) for d in DEPTHS[1:]}; run(list(parts.values())); full = L(models[show])
    say(f"\nIs every depth needed? What {show} loses when it is cut:"); [say(f"  {d.strip(', '):18s}{line(gap(full, L(mo)))}") for d, mo in parts.items()]
    d_, x = S.people(), full - ref; n, ch = len(d_["fold"]), d_["ch"]; T = np.broadcast_to(np.arange(1, 101), (n, 100)); moved = np.zeros((n, 100), bool); moved[:, 2:] = ch[:, 1:-1] != ch[:, :-2]; say(f"\nWhere is {show} better or worse than the separate parts?"); [say(f"  {k:46s}{x[m].mean():+.4f} per choice") for k, m in (("choices 2 to 10", (T > 1) & (T < 11)), ("choices 11 to 50", (T > 10) & (T < 51)), ("choices 51 to 100", T > 50), ("the choice before was a move to another deck", moved & (T > 2)), ("the choice before was a stay", ~moved & (T > 2)))]
    names, mu, C = get(P.path(models[show]))["last"]; m = P.reader(models[show]); nat = lambda s: np.asarray(m.natural(jnp.asarray(mu + s * np.sqrt(np.diag(C)), F32)))[:len(names)]; a, b, c = nat(0), nat(-1), nat(1); q = lambda n, v: (("k", np.exp(v)) if n == "log_k" else (n, v)); say("Its numbers, the middle person (and from 1 spread below to 1 above): " + "; ".join(f"{q(n, u)[0]} {q(n, u)[1]:.2f} ({q(n, v)[1]:.2f} to {q(n, w_)[1]:.2f})" for n, u, v, w_ in zip(names, a, b, c)))
    f = os.path.join(OUT, "supernova_one.pkl"); save(f, dict(z, model=taken, before=now, taken=best, groups={**z["groups"], **({taken: get(P.path(taken))["last"]} if best else {})}, L=L(taken) if best else z["L"], script=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest())); say(f"\nFrozen: output/supernova/supernova_one.pkl, SHA-256 {hashlib.sha256(open(f, 'rb').read()).hexdigest()}\n{(time.time() - t0) / 60:.0f} minutes.")
def open_them(pool, say):
    one = os.path.join(OUT, "supernova_one.pkl"); z = get(one); P.get = lambda f: z if os.path.basename(f) == "supernova.pkl" else get(f); P.open_them(pool, say); say()          # script 152's opening, with the frozen file of this script: the same tests, SUPERNOVA is the model that was taken here
    if not z["taken"]: say("(c) NO TEST: no memory took the place of the separate parts"); return
    n, two = 4 if TEST else 14, (z["model"], z["before"]); L = {mo: {} for mo in two}
    for mo, r in pool.imap(locked_job, [(mo, z["groups"][mo], c, n) for mo in two for c in range(n)], 1): L[mo].update(r)
    now, old = (np.array([L[mo][i] for i in range(len(L[mo]))]) for mo in two); v = gap(now, old); up = -v[0] + 1.645 * v[1]; fewer = size(z["model"]) < size(z["before"]); ok = up < LIM if fewer else v[2] > 1.645
    say(f"(c) {('THE ONE MEMORY IS NOT WORSE' if ok else 'NOT SHOWN that the one memory is as good') if fewer else ('THE ONE MEMORY IS BETTER' if ok else 'NOT SHOWN that the one memory is better')}: {z['taken']}, {size(z['model'])} numbers, {now[:, 1:].mean():.4f}; the separate parts, {size(z['before'])} numbers, {old[:, 1:].mean():.4f}; gain {line(v)}, upper limit of the loss {up:+.4f}")
def check():
    """The memory against a slow count by hand; and that nothing else has changed."""
    rng = np.random.default_rng(4); ok = True; ch = rng.integers(0, 4, 100); ch[1:] = np.where(rng.random(99) < .4, ch[:-1], ch[1:]); net = rng.choice([100., 50, -200, 0, 25], 100); x0 = np.array(rng.normal(0, .7, len(P.OLD_NUMBERS)), np.float32)
    def pulls(m, x):
        d = m.facts(ch, net); s = m.begin(jnp.asarray(x, F32)); out = []
        for t in range(100): now = {k: v[t] for k, v in d.items()}; out.append(np.asarray(m.values(jnp.asarray(x, F32), s[0], now))); V = out[-1]; s, l = m.step(jnp.asarray(x, F32), s, now); assert abs(float(l) - (V[ch[t]] - np.log(np.exp(V - V.max()).sum()) - V.max())) < 1e-4, "the chances do not follow the pulls"
        return np.array(out)
    def by_hand(what, forget, deepest, b, k, f):
        out = np.zeros((100, 4))
        for t in range(100):
            past = [int(c) for u, c in enumerate(ch[:t]) if what == "all" or u == 0 or c != ch[u - 1]]; last = ch[t - 1] if t else None; stay_out = what == "moves" and t > 0; g = np.where(np.arange(4) == last, 0, 1 / 3) if stay_out else np.full(4, .25)
            for d in range(deepest + 1):
                now = past[len(past) - d:] if len(past) >= d else None; follow = [past[u] for u in range(d, len(past)) if past[u - d:u] == now] if now is not None else []; keep = 1. if forget == "never" or (forget == FORGET[2] and d == 0) else f; n = np.zeros(4)
                for age, j in enumerate(follow[::-1]): n[j] += 0 if stay_out and j == last else keep ** age
                g = (n + k * g) / (n.sum() + k)
            out[t] = b * g * (np.arange(4) != last if stay_out else 1)
        return out
    base = pulls(P.reader(((), OLD)), x0[[P.OLD_NUMBERS.index(n) for n in P.reader(((), OLD)).free]]); un = lambda v, lo, hi: np.log((v - lo) / (hi - v))
    for n, (w, f, deep) in SPEC.items():
        m = P.reader(((n,), OLD)); num = [un(2.5, -10, 10), un(np.log(1.7), -3, 4)] + ([] if f == "never" else [un(.8, 0, 1)]); got = pulls(m, np.r_[x0[m.keep], num]) - base; e = np.abs(got - by_hand(w, f, deep, 2.5, 1.7, .8)).max(); good = e < 2e-4 and m.Q == size(((n,), OLD)); ok &= good; print(f"  {'PASS' if good else 'FAIL'}  {n}: {m.Q} numbers, against a count by hand: largest gap {e:.0e}")
    a = pulls(P.reader(((), ())), x0); b = [];  st = S.begin(jnp.asarray(x0, F32)); d = S.facts(ch, net)
    for t in range(100): now = {k: v[t] for k, v in d.items()}; b.append(np.asarray(S.values(jnp.asarray(x0, F32), st, now))); st, _ = S.step(jnp.asarray(x0, F32), st, now)
    good = np.abs(a - np.array(b)).max() < 1e-5; ok &= good; print(f"  {'PASS' if good else 'FAIL'}  NOVA without a memory is still script 151's NOVA")
    U = uses(np.array([0, 0, 1, 2, 0, 1, 0]), "all")[6]; g = np.asarray(guess(jnp.asarray(U), jnp.asarray(np.eye(4)[1], F32), 2., (1., 1., 1.), "all", 2)); good = 0 < g[2] < 1 and abs(g.sum() - 1) < 1e-5 and g.argmax() == 2; ok &= good; print(f"  {'PASS' if good else 'FAIL'}  after A A B C A B it expects C most: {np.round(g, 2)}"); print("CHECK PASSED" if ok else "CHECK FAILED"); return ok
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "search"
    if what == "check": sys.exit(0 if check() else 1)
    o = os.path.join(OUT, "locked_result.txt" if what == "open" else "one_memory.txt")
    if os.path.exists(o): sys.exit(f"{o} exists.")
    need = os.path.join(OUT, "supernova.pkl" if what != "open" else "supernova_one.pkl"); os.path.exists(need) or sys.exit(f"{need} is missing: " + ("script 152 has to finish first" if what != "open" else "run the search first")); os.makedirs(P.WORK, exist_ok=True); text = []; say = lambda x="": (text.append(x), print(x, flush=True))
    with mp.get_context("spawn").Pool(S.CORES) as pool:
        if what == "open": open_them(pool, say)
        else: say(f"Supernova, step 3: one memory in place of habit and the two routes? {time.strftime('%Y-%m-%d %H:%M')}. The rules are at the top of scripts/153_one_memory.py" + (". A TEST ON MADE-UP PEOPLE" if TEST else "") + f"\n{len(S.people()['fold'])} open people; the others stay locked\n"); search(pool, say)
    with open(o + ".part", "w") as h: h.write("\n".join(text) + "\n")
    os.replace(o + ".part", o); print("->", o)
if __name__ == "__main__": main()
