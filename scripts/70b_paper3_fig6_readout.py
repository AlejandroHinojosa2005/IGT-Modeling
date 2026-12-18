"""Paper 3, data for Figure 6 (exploratory): the reading-the-networks caution.

The learning rate seen in the deck values, 1 - s (rnn/read_candidates.py, part 3), as experience with the chosen
deck grows, after a gain and after a loss. Read from the kept start of each network that rnn/read_networks.py
retrained (deckwise1, deckwise2, diagonal4), from NOVA with each person's own fit (fold 1, group prior), and from NOVA
with every person at the group means of that fit (fold 1's mu, mapped back to each parameter's limits as in script
54). The group-means version is the comparison that first made the fall look like a finding. 95% intervals: 500
bootstrap resamples of people (seed 6).

Usage (from the project folder):
  mkdir -p output/figures/paper3
  rnn/.venv/bin/python scripts/70b_paper3_fig6_readout.py > output/figures/paper3/fig6_readout.txt
"""
import sys

import numpy as np

sys.path.insert(0, "rnn")
import rds  # noqa: E402
import read_candidates as RC  # noqa: E402
import read_common as C  # noqa: E402

# NOVA's limits (scripts/27 and 54): Arew, Apun [.01, 1]; K' [0, 5]; betaF, betaP [-10, 10]; alpha [.01, 2];
# Q0 [-5, 5]; D [0, 1]
LIMITS = {"Arew": (0.01, 1), "Apun": (0.01, 1), "Kp": (0, 5), "bF": (-10, 10), "bP": (-10, 10),
          "alpha": (0.01, 2), "Q0": (-5, 5), "D": (0, 1)}
R_NAMES = {"Arew": "Arew", "Apun": "Apun", "Kp": "Kprime", "bF": "betaF", "bP": "betaP", "alpha": "alpha",
           "Q0": "Q0", "D": "D"}
BINS = [(0, 4), (5, 14), (15, 29), (30, 99)]


def nova_group_means(data):
    r = rds.read(f"output/pooled/cv/{data}/nova_fold01.rds")
    mu = np.asarray(r["mu"], float)
    names = list(r["mu"].attrs["names"])
    n = len(r["fit"]["subj"])
    p = {}
    for k, nm in R_NAMES.items():
        lo, hi = LIMITS[k]
        p[k] = np.full(n, lo + (hi - lo) / (1 + np.exp(-mu[names.index(nm)])))
    p["bH"] = np.zeros(n)
    return p


def rates(T, people):
    """1 - s in each cell (gain, then loss; four bins of earlier choices), on the rows of the people given."""
    out = []
    for g in (True, False):
        isg = np.char.endswith(T["kind"], "gain") == g
        for lo, hi in BINS:
            m = isg & (T["cnt"] >= lo) & (T["cnt"] <= hi) & people
            a, s = RC.fit(T["R"][m], T["R2"][m])
            out.append(1 - s)
    return np.array(out)


def main():
    S = C.samples()
    rng = np.random.default_rng(6)
    print("Paper 3, data for Figure 6 (scripts/70b_paper3_fig6_readout.py)")
    print("Learning rate 1 - s by earlier choices of the chosen deck (0-4, 5-14, 15-29, 30-99), after a gain | after a"
          " loss;\nestimate, then the 95% interval over 500 bootstrap resamples of people.")
    for data in C.DATA:
        c, w, l, _ = S[data]
        n = c.shape[0]
        g = nova_group_means(data)
        print(f"\n{data} ({n} people). NOVA group means (fold 1): " +
              ", ".join(f"{k} {v[0]:.3f}" for k, v in g.items() if k != "bH"))
        readers = []
        for name in C.NETS:
            P = C.net(data, name)                                   # the kept start
            readers.append((f"{name} (start {P['kept']})", RC.raw_logits(P, c, w, l)))
        readers.append(("NOVA, each person's fit", RC.nova_logits(RC.nova_params(data, "nova"), c, w, l)))
        readers.append(("NOVA, group means", RC.nova_logits(g, c, w, l)))
        draws = [rng.integers(0, n, n) for _ in range(500)]
        for lab, L in readers:
            T = RC.trial_table(L, c, w, l)
            est = rates(T, np.ones(n * 99, bool))
            boot = []
            for b in draws:
                # rows of the resampled people, with repeats (trial_table's rows run person by person, 99 each)
                idx = (b[:, None] * 99 + np.arange(99)).ravel()
                Tb = {k: v[idx] for k, v in T.items()}
                boot.append(rates(Tb, np.ones(len(idx), bool)))
            lo, hi = np.nanpercentile(np.array(boot), [2.5, 97.5], axis=0)
            print(f"  {lab}")
            print("    estimate " + " ".join(RC.fmt(v, 6) for v in est[:4]) + "  |" + " ".join(RC.fmt(v, 6) for v in est[4:]))
            print("    lower    " + " ".join(RC.fmt(v, 6) for v in lo[:4]) + "  |" + " ".join(RC.fmt(v, 6) for v in lo[4:]))
            print("    upper    " + " ".join(RC.fmt(v, 6) for v in hi[:4]) + "  |" + " ".join(RC.fmt(v, 6) for v in hi[4:]))


if __name__ == "__main__":
    main()
