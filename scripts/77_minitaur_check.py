#!/usr/bin/env python3
"""Is Minitaur as good as Centaur on Iowa Gambling Task choices? (exploratory; for the paper 4 extension)

Written December 22, 2026, before Minitaur was run on these people. Centaur (Binz et al., 2025) has 70 billion parameters
and needs two rented GPUs. Minitaur is the same group's small version (8 billion, trained on Psych-101) and fits on this
Mac. If it predicts people nearly as well, it can be the teacher that a small, readable network copies.

People and transcripts: the 104 people Centaur was not trained on, with the transcripts that centaur/score_centaur.py gave
Centaur (its own functions, its order and its seed). Each choice is predicted from the trials before it. Trials 2 to 100
count, as in script 57b.
Compared, person by person: Minitaur, Centaur (centaur/centaur70b_scores.csv), NOVA + habit and NOVA (script 57b's saved
totals). Share of the gap = (Minitaur - NOVA + habit) / (Centaur - NOVA + habit), over all 104 people.

The rule, set before the run:
  share of the gap 80% or more   good enough: use Minitaur as the teacher
  50% to 80%                     in between: decide by where it falls short (staying after a loss matters most)
  below 50%                      not good enough: use Centaur

Checks: (1) one person is scored on the processor in 32-bit first, then on the Mac's GPU in 16-bit; the two must agree.
(2) Centaur's saved scores must give the totals that script 57b saved.
Unlike score_centaur.py, the last step (the scores of the letters) is computed in 32-bit, and the chance of all four decks
is saved, not only of the deck chosen.

Usage, from the project folder (it reads data-raw/, so Alejandro runs it):
  ~/.venvs/minitaur/bin/python scripts/77_minitaur_check.py --limit 3    # a test on three people, saved apart
  ~/.venvs/minitaur/bin/python scripts/77_minitaur_check.py              # all 104
Writes centaur/minitaur8b_scores.csv (one row per choice; never committed), and in output/centaur/: minitaur_check.txt
(totals and averages only) and minitaur8b_scores_notes.json (checks and versions).
"""
import argparse, csv, gc, json, math, os, platform, random, sys, time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path[:0] = [os.path.join(ROOT, "centaur"), os.path.join(ROOT, "rnn")]
import numpy as np

CENTAUR = "centaur/centaur70b_scores.csv"; MATCH = "centaur/psych101_igt_match.csv"
TABLES = {"horstmann": "output/forward/compare_horstmann_prior-replication438_habit_centaur.rds",
          "replication": "output/forward/compare_replication_habit_centaur.rds"}
NEEDED = ["data-raw/igt_trials.csv", "data-raw/psych101/test.jsonl", MATCH, CENTAUR, *TABLES.values()]
GOOD, SOME = 0.80, 0.50


def notes_file(out_csv): return "output/centaur/" + os.path.basename(out_csv)[:-4] + "_notes.json"      # checks and versions; no one's data


def transcripts(sc, limit):
    """The people, in score_centaur.py's order, with the transcripts it gave Centaur (same functions, same seed)."""
    match = list(csv.DictReader(open(MATCH))); test_rows, template = {}, None
    with open("data-raw/psych101/test.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if "steingroever" in str(row.get("experiment", "")).lower():
                test_rows[(row["experiment"], str(row["participant"]))] = row["text"]; template = template or row["text"]
    ours, rng = sc.load_ours(), random.Random(2026)
    todo = [m for m in match if m["split"] in ("test", "absent")]
    out = []
    for m in (todo[:limit] if limit else todo):
        key = (m["sample"], int(m["subj"]))
        if m["split"] == "test":
            text = test_rows[(m["experiment"], m["participant"])]; letters = list(sc.LABELS.search(text).groups())
        else: text, letters = sc.write_transcript(template, ours[key], rng)
        out.append((key, m["split"], text, letters, [c for c, _, _ in ours[key]]))
    return out, ours


def score(sc, torch, model, tok, text, letters, device):
    """For the first 100 choices: the letter chosen, its log-probability among all tokens, and among the four decks."""
    marks = list(sc.CHOICE.finditer(text))[:100]; text = text[:marks[-1].end()]
    enc = tok(text, return_offsets_mapping=True, return_tensors="pt"); ids = enc["input_ids"]
    starts = {s: i for i, (s, e) in enumerate(enc["offset_mapping"][0].tolist()) if e > s}
    lid = [tok.encode(L, add_special_tokens=False) for L in letters]
    assert all(len(x) == 1 for x in lid), "a deck letter is not a single token"
    lid = [x[0] for x in lid]; at = []
    for m in marks:
        t = starts.get(m.start(1))
        assert t is not None and tok.decode(ids[0, t]) == m.group(1), "the chosen letter is not its own token"
        at.append(t)
    with torch.no_grad():
        h = model.model(input_ids=ids.to(device)).last_hidden_state[0, torch.tensor(at, device=device) - 1].float()
        logits = (h @ model.lm_head.weight.float().T).cpu()
    assert bool(torch.isfinite(logits).all()), "the model gave numbers that are not finite"
    lp = torch.log_softmax(logits, -1); lp4 = torch.log_softmax(logits[:, lid], -1).double().numpy()
    return [(m.group(1), lp[i, ids[0, at[i]]].item(), lp4[i]) for i, m in enumerate(marks)]


def by_deck(letters, got, decks):
    """Which column of the four is which of our decks. In our own transcripts letters[0] is deck 1; in Psych-101's the order
    is checked against the choices, and a deck that cannot be told is left blank."""
    col = {}
    for (L, _, _), d in zip(got, decks):
        assert col.setdefault(d, letters.index(L)) == letters.index(L), "letters and decks do not match one to one"
    if all(c == d - 1 for d, c in col.items()): return {d: d - 1 for d in range(1, 5)}, True
    left_d, left_c = [d for d in range(1, 5) if d not in col], [c for c in range(4) if c not in col.values()]
    if len(left_d) == 1: col[left_d[0]] = left_c[0]
    return col, False


def run_model(a, out_csv):
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import score_centaur as sc
    people, _ = transcripts(sc, a.limit); print(f"{len(people)} people to score", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model); t0 = time.time(); note = []
    def lp_first(model, dev): _, _, text, letters, _ = people[0]; return np.array([g[2][letters.index(g[0])] for g in score(sc, torch, model, tok, text, letters, dev)])
    ref = None
    if not a.no_cpu and device != "cpu":
        print("check 1: one person on the processor, in 32-bit (a few minutes, about 32 GB of memory)", flush=True)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval(); ref = lp_first(model, "cpu"); del model; gc.collect()
        print(f"  done after {(time.time()-t0)/60:.1f} min", flush=True)
    for attn in ("sdpa", "eager"):
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=attn).to(device).eval()
        if ref is None: note.append("check 1 skipped"); break
        d = lp_first(model, device) - ref; ok = np.abs(d).mean() < 0.10 and abs(d.sum()) < 3
        note.append(f"check 1 ({device}, {attn}): mean difference per choice {np.abs(d).mean():.4f}, largest {np.abs(d).max():.4f}, "
                    f"over 100 choices {d.sum():+.3f}: {'agrees' if ok else 'DOES NOT AGREE'}"); print(note[-1], flush=True)
        if ok: break
        del model; gc.collect()
    else: sys.exit("The Mac's GPU and processor do not agree. Nothing was saved. Show Claude this log.")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True); part = out_csv + ".part"; same = tests = 0; t1 = time.time()
    with open(part, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["sample", "subj", "split", "trial", "deck", "lp_token", "lp_4", "p1", "p2", "p3", "p4"])
        for i, (key, split, text, letters, decks) in enumerate(people):
            got = score(sc, torch, model, tok, text, letters, device); assert len(got) == 100, "fewer than 100 choices"
            col, order = by_deck(letters, got, decks); tests += split == "test"; same += split == "test" and order
            for t, ((L, lpt, lp4), deck) in enumerate(zip(got, decks), 1):
                p = [f"{math.exp(lp4[col[d]]):.6f}" if d in col else "" for d in range(1, 5)]
                w.writerow([*key, split, t, deck, f"{lpt:.6f}", f"{lp4[letters.index(L)]:.6f}", *p])
            if (i + 1) % 10 == 0 or i + 1 == len(people) or a.limit: print(f"  {i+1}/{len(people)} people, {(time.time()-t1)/60:.1f} min", flush=True)
    os.replace(part, out_csv)
    note += [f"decks in Psych-101's transcripts are listed in our order for {same} of {tests} people",
             f"model {a.model}, version {getattr(model.config, '_commit_hash', None)}; {device}, bfloat16; torch {torch.__version__}, "
             f"transformers {transformers.__version__}, {platform.platform()}; scored in {(time.time()-t0)/60:.1f} min"]
    os.makedirs("output/centaur", exist_ok=True); json.dump(note, open(notes_file(out_csv), "w"))


def load_scores(path):
    out = defaultdict(dict)
    for r in csv.DictReader(open(path)): out[(r["sample"], int(r["subj"]), r["split"])][int(r["trial"])] = (int(r["deck"]), float(r["lp_4"]))
    return out


def compare(out_csv, limit):
    import rds
    M, C = load_scores(out_csv), load_scores(CENTAUR); S = []
    def say(s=""): S.append(s); print(s, flush=True)
    per = {}
    for smp, path in TABLES.items():
        p = rds.read(path)["per"]; rows, cols = p.attrs["dimnames"]
        for i, s in enumerate(rows): per[(smp, int(s))] = {c: float(p[i, j]) for j, c in enumerate(cols)}
    keys = sorted(M); assert limit or set(M) == set(C), "Minitaur and Centaur were not scored on the same people"
    T = {}
    for k in keys:
        assert all(M[k][t][0] == C[k][t][0] for t in range(1, 101)), "the choices differ"
        T[k] = dict(m=sum(M[k][t][1] for t in range(2, 101)), c=sum(C[k][t][1] for t in range(2, 101)), nh=per[k[:2]]["nova_habit"], n=per[k[:2]]["nova"])
    worst = max(abs(T[k]["c"] - per[k[:2]]["centaur"]) for k in keys)
    assert worst < 0.01, f"Centaur's totals differ from script 57b's ({worst:.3f})"
    say(f"Minitaur against Centaur on people neither was trained on; {time.strftime('%Y-%m-%d %H:%M')}" + (f"  TEST on {len(keys)} people" if limit else ""))
    for s in json.load(open(notes_file(out_csv))): say("  " + s)
    say(f"  check 2: Centaur's totals match script 57b's (largest difference {worst:.4f})")
    groups = [("Horstmann, held out", [k for k in keys if k[0] == "horstmann"]),
              ("Replication, held out", [k for k in keys if k[0] == "replication" and k[2] == "test"]),
              ("Maia & McClelland (not in Psych-101)", [k for k in keys if k[2] == "absent"]), ("Everyone", keys)]
    rng = np.random.default_rng(77); share = None
    say("\nLog-probability of the choices made, trials 2 to 100 (higher is better), and the average chance given to the deck chosen")
    for name, ks in groups:
        if not ks: continue
        v = {x: np.array([T[k][x] for k in ks]) for x in ("m", "c", "nh", "n")}; n = len(ks)
        say(f"  {name}: {n} people")
        for x, lab in (("c", "Centaur"), ("m", "Minitaur"), ("nh", "NOVA + habit"), ("n", "NOVA")):
            say(f"    {lab:13s} {v[x].sum():10.1f}   {math.exp(v[x].sum() / (99 * n)):.3f}")
        for x, lab in (("c", "Centaur"), ("nh", "NOVA + habit")):
            d = v["m"] - v[x]; se = d.std(ddof=1) * math.sqrt(n) if n > 1 else float("nan")
            say(f"    Minitaur - {lab:13s} {d.sum():+9.1f}  SE {se:6.1f}  z {d.sum()/se if se else float('nan'):6.2f}  better for {(d>0).sum()} of {n}")
        num, den = v["m"] - v["nh"], v["c"] - v["nh"]; b = rng.integers(0, n, (10000, n)); q = num[b].sum(1) / den[b].sum(1); sh = num.sum() / den.sum()
        say(f"    share of the gap from NOVA + habit to Centaur that Minitaur closes: {100*sh:.0f}% (95% interval {100*np.quantile(q,.025):.0f}% to {100*np.quantile(q,.975):.0f}%)")
        share = sh
    import score_centaur as sc
    ours = sc.load_ours(); cell = defaultdict(list)
    for k in keys:
        seq = ours[k[:2]]; here = defaultdict(list)
        for t in range(2, 101):
            d0, win, loss = seq[t - 2]; here[("loss" if win - loss < 0 else "gain", "stayed" if seq[t - 1][0] == d0 else "switched")].append(M[k][t][1] - C[k][t][1])
        for c, x in here.items(): cell[c].append(np.mean(x))
    say("\nMinitaur minus Centaur per choice, by the trial before (averaged over people; 95% interval). Centaur beat NOVA most after a loss, when people stayed.")
    for c in (("gain", "stayed"), ("gain", "switched"), ("loss", "stayed"), ("loss", "switched")):
        x = np.array(cell[c])
        if len(x) > 1: se = x.std(ddof=1) / math.sqrt(len(x)); say(f"  after a {c[0]}, {c[1]:9s} {x.mean():+.3f} ({x.mean()-1.96*se:+.3f} to {x.mean()+1.96*se:+.3f}), {len(x)} people")
    a, b = (np.array([X[k][t][1] for k in keys for t in range(2, 101)]) for X in (M, C))
    say(f"\nChoice by choice: r = {np.corrcoef(a, b)[0,1]:.3f} between the two log-probabilities; average difference in the chance given {np.abs(np.exp(a)-np.exp(b)).mean():.3f}")
    verdict = "good enough: use Minitaur as the teacher" if share >= GOOD else "in between: look at where it falls short" if share >= SOME else "not good enough: use Centaur"
    say(f"\nRule set before the run (80% or more: Minitaur; 50% to 80%: in between; below 50%: Centaur): {100*share:.0f}% -> {verdict}" if not limit
        else "\nThis was a test on a few people. Its numbers mean nothing; it shows that everything works.")
    if not limit:
        os.makedirs("output/centaur", exist_ok=True); open("output/centaur/minitaur_check.txt", "w").write("\n".join(S) + "\n"); print("-> output/centaur/minitaur_check.txt")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--model", default="marcelbinz/Llama-3.1-Minitaur-8B"); a = ap.parse_args()
    missing = [p for p in NEEDED if not os.path.exists(p)]
    if missing: sys.exit("Missing: " + ", ".join(missing))
    out_csv = "centaur/minitaur8b_test.csv" if a.limit else "centaur/minitaur8b_scores.csv"
    if a.limit or not os.path.exists(out_csv): run_model(a, out_csv)
    else: print(f"{out_csv} is there already; only the comparison is run again", flush=True)
    compare(out_csv, a.limit)


if __name__ == "__main__": main()
