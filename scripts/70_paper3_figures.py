"""Paper 3: the seven figures. Every number is read from a result file that another script wrote; nothing is typed here.
Purple (paper 3's colour) on white, dark text, so that every label and line can be read on screen and in print
(December 28, 2026: more contrast in all of them, above all in Figure 1).

  fig_networks.png     1  the kinds of network, the teacher and the students (a diagram)
  fig_registered.png   2  every registered test            output/rnn/real_results.txt, pooled/nova_variants_horstmann.txt,
                                                           pooled/habit_stack_horstmann.txt, outside/ahn2014_results.txt,
                                                           pooled/pingpong_replication438.txt
  fig_situations.png   3  who gains in which situation     output/pooled/paper3_defences.txt (script 114)
  fig_size.png         4  networks by size and shape       output/rnn/network_size.txt
  fig_grip.png         5  losses lose their grip           output/pooled/habit_vs_chaser_*.txt
  fig_misses.png       6  what NOVA + habit still misses   output/pooled/block_rates.txt, rnn/read/switch_targets.txt
  fig_readout.png      7  a readout next to the model      output/figures/paper3/fig6_readout.txt (script 70b)

Usage (from the project folder, with any Python that has numpy and matplotlib):
  python3 scripts/70_paper3_figures.py [out_dir]      (default: paper/figures/paper3)
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper/figures/paper3"
DEFENCES = os.environ.get("P3_DEFENCES", "output/pooled/paper3_defences.txt")
os.makedirs(OUT, exist_ok=True)
INK, SOFT, PURPLE, LIGHT, GREY, BAND = "#121016", "#2a2631", "#5B4B8A", "#c4bbe2", "#625d6b", "#ece8f4"
W = 6.5                                                    # inches: the width of the page's text
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8.8,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 8.8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "savefig.dpi": 400, "mathtext.fontset": "custom", "mathtext.it": "Liberation Sans:italic", "mathtext.rm": "Liberation Sans"})


def text_of(path):
    with open(path) as f:
        return f.read()


def num(v, d=1, plus=True):
    s = f"{abs(v):.{d}f}"
    if abs(v) >= 1000:
        s = f"{abs(v):,.{d}f}"
    return ("\u2212" if v < 0 else "+" if plus else "") + s


def short(v, _=None):                                      # .3, not 0.3; a true minus sign
    s = f"{abs(v):.3f}".rstrip("0").rstrip(".")
    s = s[1:] if s.startswith("0.") else s
    return ("\u2212" if v < 0 and s != "0" else "") + (s or "0")


def title(ax, letter, words, x=0.0, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, weight="bold", fontsize=9.5, va="bottom")
    ax.annotate(words, (x, y), xycoords="axes fraction", xytext=(12, 0), textcoords="offset points", fontsize=9, va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------ 1 the networks
def fig_networks():
    fig = plt.figure(figsize=(W, 4.05))
    top = [fig.add_axes([0.005 + 0.333 * k, 0.305, 0.325, 0.635]) for k in range(3)]
    y_in = [9.3 - 1.55 * i for i in range(6)]
    y_out = [8.6 - 2.1 * i for i in range(4)]
    wire, wire_w = "#7d7589", 0.75

    def loop(ax, x, y, r, s=0.62):                          # an arrow from a unit back to itself
        ax.add_patch(FancyArrowPatch((x - 0.62 * r, y + 0.8 * r), (x + 0.62 * r, y + 0.8 * r), connectionstyle=f"arc3,rad=-{1.5 * s / 0.62:.2f}",
                                     arrowstyle="-|>", mutation_scale=7, lw=1.1, color=INK, zorder=6))

    for ax, kind, letter, words in zip(top, ("plain", "diagonal", "deck"), "ABC", ("Plain", "One unit per deck", "Deck-wise")):
        ax.set(xlim=(0, 10), ylim=(-0.35, 11.83))
        ax.axis("off")
        title(ax, letter, words, x=0.02, y=1.0)
        xi, xh, xo = 1.75, 5.0, 8.35
        yu = [8.7 - 1.75 * i for i in range(5)] if kind == "plain" else y_out
        r = 0.5
        if kind != "deck":
            ax.add_patch(FancyBboxPatch((xh - 0.85, min(yu) - 0.85), 1.7, max(yu) - min(yu) + 1.7, boxstyle="round,pad=0,rounding_size=0.5",
                                        fc=BAND, ec=PURPLE, lw=0.9, zorder=1))
            ax.add_patch(FancyArrowPatch((xh - 0.55, max(yu) + 0.9), (xh + 0.55, max(yu) + 0.9), connectionstyle="arc3,rad=-1.5",
                                         arrowstyle="-|>", mutation_scale=9, lw=1.2, color=INK, zorder=6))
            for a in y_in:
                for b in yu:
                    ax.plot([xi, xh], [a, b], color=wire, lw=wire_w, zorder=2)
        if kind == "plain":
            for a in yu:
                for b in y_out:
                    ax.plot([xh, xo], [a, b], color=wire, lw=wire_w, zorder=2)
        elif kind == "diagonal":
            for a, b in zip(yu, y_out):
                ax.plot([xh, xo], [a, b], color=PURPLE, lw=2, zorder=3)
        else:
            for k, a in enumerate(yu):
                for q in (4, 5):
                    ax.plot([xi, xh], [y_in[q], a], color=wire, lw=wire_w, zorder=2)
                ax.plot([xi, xh], [y_in[k], a], color=PURPLE, lw=2, zorder=3)
                ax.plot([xh, xo], [a, y_out[k]], color=PURPLE, lw=2, zorder=3)
                loop(ax, xh, a, r)
        for a in yu:
            ax.add_patch(Circle((xh, a), r, fc=PURPLE if kind == "deck" else LIGHT, ec=INK, lw=1, zorder=5))
        for a, s in zip(y_in, ("A", "B", "C", "D", "win", "loss")):
            ax.add_patch(Circle((xi, a), 0.27, fc="white", ec=INK, lw=1.1, zorder=5))
            ax.text(xi - 0.5, a, s, ha="right", va="center", fontsize=8.6)
        for a, s in zip(y_out, "ABCD"):
            ax.add_patch(Circle((xo, a), 0.27, fc="white", ec=INK, lw=1.1, zorder=5))
            ax.text(xo + 0.5, a, s, ha="left", va="center", fontsize=8.6)
        ax.text(xi, 0.35, "last trial", ha="center", va="center", fontsize=8.4, color=SOFT)
        ax.text(xh, 0.35, "one rule" if kind == "deck" else "state", ha="center", va="center", fontsize=8.4, color=SOFT)
        ax.text(xo, 0.35, "scores", ha="center", va="center", fontsize=8.4, color=SOFT)
    ax = fig.add_axes([0.005, 0.0, 0.99, 0.265])
    ax.set(xlim=(0, 30), ylim=(0, 4.6))
    ax.axis("off")
    ax.text(0.2, 4.0, "D", weight="bold", fontsize=9.5, va="center")
    ax.text(0.95, 4.0, "Teacher and students", fontsize=9, va="center")
    boxes = [(0.3, "white", INK, "Training choices\nof all people"), (11.2, LIGHT, INK, "Teacher\nplain, 50 units"),
             (22.1, PURPLE, "white", "Student\none small network\nfor each person")]
    for x, fc, tc, s in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.3), 7.6, 2.8, boxstyle="round,pad=0,rounding_size=0.25", fc=fc, ec=INK, lw=1.1))
        ax.text(x + 3.8, 1.7, s, ha="center", va="center", color=tc, fontsize=8.5, linespacing=1.25)
    for x, words in ((8.05, "teach"), (18.95, "probabilities")):
        ax.add_patch(FancyArrowPatch((x, 1.6), (x + 3.0, 1.6), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=INK))
        ax.text(x + 1.45, 1.95, words, ha="center", va="bottom", fontsize=8.2, color=SOFT)
    save(fig, "fig_networks.png")


# ------------------------------------------------------------------------------------------------ 2 the registered tests
def result(path, label, nth=0):
    """The nth line of a result file that starts with this label: total, z, better, people."""
    hits = [x for x in text_of(path).split("\n") if re.sub(r"\s+", " ", x.strip()).startswith(label)]
    m = re.search(r"([+-]\d+\.\d)\s+SE\s+(\d+\.\d)\s+z\s+(-?\d+\.\d+)\s+better for\s+(\d+) of\s+(\d+)", hits[nth])
    return float(m[1]), float(m[3]), int(m[4]), int(m[5])


def fig_registered():
    real, hor = "output/rnn/real_results.txt", "output/pooled/nova_variants_horstmann.txt"
    stack, ahn, ping = "output/pooled/habit_stack_horstmann.txt", "output/outside/ahn2014_results.txt", "output/pooled/pingpong_replication438.txt"
    H, Rp, A = "Horstmann", "Replication", "Ahn et al."
    rows = [("Registration 1: the networks",),
            ("N1", "Students vs. NOVA", H, result(real, "N1 students - NOVA (group prior), horstmann")),
            ("", "", Rp, result(real, "N1 students - NOVA (group prior), replication438")),
            ("N2", "Students vs. mix of nine", H, result(real, "N2 students - mix of nine, horstmann")),
            ("", "", Rp, result(real, "N2 students - mix of nine, replication438")),
            ("N3", "Mix of ten vs. mix of nine", H, result(real, "N3 mix of ten - mix of nine, horstmann")),
            ("", "", Rp, result(real, "N3 mix of ten - mix of nine, replication438")),
            ("N4", "Loss-stay index", "Both, pooled", result(real, "N4 loss-stay index (students - NOVA, group prior)")),
            ("N5", "Forward network vs. NOVA", H, result(real, "N5 forward network - NOVA forward, horstmann")),
            ("", "", Rp, result(real, "N5 forward network - NOVA forward, replication438")),
            ("Registration 2: habit",),
            ("T1", "NOVA + habit vs. NOVA", H, result(hor, "nova_habit - nova ")),
            ("T1b", "Nine + habit vs. nine + NOVA", H, result(stack, "nine + habit - nine + NOVA ")),
            ("Registration 3: outside data",),
            ("T2", "NOVA + habit vs. NOVA", A, result(ahn, "T2 NOVA + habit - NOVA (group priors)")),
            ("S1", "Mix of ten vs. mix of nine", A, result(ahn, "S1 mix of ten - mix of nine")),
            ("S2", "NOVA + students vs. mix of nine", A, result(ahn, "S2 NOVA and the students - mix of nine")),
            ("Registration 4: Ping Pong",),
            ("", "Choice kernel vs. NOVA + habit", Rp, result(ping, "nova_kernel - nova_habit")),
            ("", "Ping Pong vs. NOVA + habit", Rp, result(ping, "nova_pingpong - nova_habit"))]
    fig = plt.figure(figsize=(W, 5.3))
    ax = fig.add_axes([0.455, 0.085, 0.335, 0.9])
    y, band = 0.0, True
    for r in rows:
        if len(r) == 1:
            y -= 1.25 if y else 0
            ax.text(-0.455 / 0.335, y, r[0], transform=ax.get_yaxis_transform(), weight="bold", color=PURPLE, fontsize=9.2, va="center")
            if y == 0:
                ax.text(1.27, y, "Gain", transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold")
                ax.text(0.21 / 0.335 + 0.985, y, "Better for", transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold")
            y -= 1.0
            continue
        code, words, sample, (total, z, better, n) = r
        if band:
            ax.axhspan(y - 0.5, y + 0.5, color=BAND, zorder=0, lw=0)
        band = not band
        met = z > 1.645
        col = PURPLE if met else SOFT
        ax.plot([z - 1.96, z + 1.96], [y, y], color=col, lw=2.2, zorder=3)
        ax.plot([z], [y], "o", ms=6.2, mfc=col if met else "white", mec=col, mew=1.7, zorder=4)
        t = ax.get_yaxis_transform()
        ax.text(-0.455 / 0.335, y, code, transform=t, weight="bold", va="center")
        ax.text(-0.405 / 0.335, y, words, transform=t, va="center")
        ax.text(-0.012 / 0.335, y, sample, transform=t, ha="right", va="center", color=SOFT)
        ax.text(1.27, y, num(total), transform=t, ha="right", va="center")
        ax.text(0.21 / 0.335 + 0.985, y, f"{better} of {n}", transform=t, ha="right", va="center")
        y -= 1.0
    ax.set(ylim=(y + 0.2, 0.7), xlim=(-11, 22), xticks=[-10, -5, 0, 5, 10, 15, 20])
    ax.set_xticklabels([short(v) for v in ax.get_xticks()])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=GREY, lw=0.9, zorder=1)
    ax.axvline(1.645, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel("$z$ and its 95% interval")
    save(fig, "fig_registered.png")


# ------------------------------------------------------------------------------------------ 3 who gains in which situation
def fig_situations():
    s = text_of(DEFENCES)
    s = s[s.index("\n5. Who predicts better"):s.index("\n6. The ten")]
    parts = {"H": s[s.index("\n Horstmann (162)"):s.index("\n replication (438)")], "R": s[s.index("\n replication (438)"):]}
    pairs = (("students - NOVA", "Students minus NOVA"), ("mix of ten - mix of nine", "Mix of ten minus nine"), ("NOVA + habit - NOVA", "NOVA + habit minus NOVA"))
    kinds = ("after a gain", "  stayed", "  switched", "after a loss", "  stayed", "  switched")
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.0), sharey=True)
    fig.subplots_adjust(left=0.148, right=0.99, top=0.895, bottom=0.255, wspace=0.09)
    ys = [0, -1, -2, -3.5, -4.5, -5.5]
    for ax, (key, words), letter in zip(axes, pairs, "ABC"):
        for y, k in zip(ys, kinds):
            if not k.startswith(" "):
                ax.axhspan(y - 0.5, y + 0.5, color=BAND, zorder=0, lw=0)
        ax.axvline(0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for smp, off, face in (("H", 0.19, "white"), ("R", -0.19, PURPLE)):
            block = parts[smp][parts[smp].index("\n  " + key + " (all"):].split("\n")[2:8]
            for y, k, row in zip(ys, kinds, block):
                assert row.strip().startswith(k.strip()), (k, row)
                m = re.search(r"per choice ([+-][\d.]+) \(([+-][\d.]+) to ([+-][\d.]+)\)", row)
                v, lo, hi = (float(m[i]) for i in (1, 2, 3))
                ax.plot([lo, hi], [y + off] * 2, color=PURPLE, lw=1.5, zorder=3)
                ax.plot([v], [y + off], "o", ms=5, mfc=face, mec=PURPLE, mew=1.3, zorder=4)
        title(ax, letter, words)
        ax.set_ylim(-6.1, 0.6)
        ax.set_yticks(ys)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    for y, k in zip(ys, ("After a gain", "stayed", "switched", "After a loss", "stayed", "switched")):
        main = k[0] == "A"
        axes[0].text(-0.03, y, k, transform=axes[0].get_yaxis_transform(), ha="right", va="center", weight="bold" if main else "normal")
    for ax, t in zip(axes, ((-0.1, -0.05, 0, 0.05, 0.1, 0.15), (0, 0.03, 0.06, 0.09, 0.12), (-0.03, -0.02, -0.01, 0, 0.01, 0.02))):
        ax.set_xticks(t)
        ax.set_xticklabels([short(v) for v in t])
    fig.text(0.57, 0.115, "Gain in log-probability per choice", ha="center", fontsize=8.5)
    for x, face, words in ((0.36, "white", "Horstmann (162)"), (0.60, PURPLE, "Replication (438)")):
        fig.add_artist(plt.Line2D([x], [0.04], marker="o", ms=5, mfc=face, mec=PURPLE, mew=1.3, ls="none"))
        fig.text(x + 0.013, 0.04, words, va="center")
    save(fig, "fig_situations.png")


# ------------------------------------------------------------------------------------------------- 4 networks by size
def fig_size():
    t = text_of("output/rnn/network_size.txt")
    p1, p2 = t[t.index("Part 1."):t.index("Part 2.")], t[t.index("Part 2."):t.index("Part 3.")]
    halves = []
    for p in (p1, p2):
        i, j = re.search(r"\nhorstmann \(162", p).start(), re.search(r"\nreplication438 \(438", p).start()
        halves += [(p[i:j], 162), (p[j:], 438)]
    pat = re.compile(r"\n  (\w+) \((\d+) variables\) - (?:NOVA \+ habit|forward nova_habit)\s+([+-][\d.]+)\s+SE\s+([\d.]+)")
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.5), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.955, top=0.94, bottom=0.10, wspace=0.17, hspace=0.27)
    names = ("Held out, Horstmann (162)", "Held out, replication (438)", "Forward, Horstmann (162)", "Forward, replication (438)")
    for ax, (part, n), words, letter in zip(axes.flat, halves, names, "ABCD"):
        pts = {m[1]: (int(m[2]), float(m[3]) / n, float(m[4]) / n) for m in pat.finditer(part)}
        ax.axhline(0, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for pre, col, mk, shift in (("plain", GREY, "o", 1.0), ("deckwise", PURPLE, "D", 1.06)):
            q = sorted(v for k, v in pts.items() if k.startswith(pre))
            x = [a[0] * shift for a in q]
            ax.plot(x, [a[1] for a in q], color=col, lw=1.6, zorder=3)
            ax.errorbar(x, [a[1] for a in q], [1.96 * a[2] for a in q], fmt=mk, ms=5 if mk == "o" else 4.6, color=col, elinewidth=1.3, zorder=4)
        if "teacher" in pts:
            v = pts["teacher"]
            ax.errorbar([v[0]], [v[1]], [1.96 * v[2]], fmt="s", ms=5.5, color=INK, elinewidth=1.3, zorder=4)
        title(ax, letter, words, y=1.02)
        ax.set_xscale("log")
        ax.set_xlim(0.85, 62)
        ax.set_xticks([1, 2, 4, 8, 12, 20, 50])
        ax.set_xticklabels(["1", "2", "4", "8", "12", "20", "50"])
        ax.minorticks_off()
        ax.tick_params(labelbottom=True)
        ys = [-10, -8, -6, -4, -2, 0, 2] if letter in "AB" else [-20, -16, -12, -8, -4, 0, 4]
        ax.set_ylim((-12.2, 3.6) if letter in "AB" else (-21.5, 5))
        ax.set_yticks(ys)
        ax.set_yticklabels([short(v) for v in ys])
    for row in (0, 1):
        axes[row, 0].set_ylabel("Gain over NOVA + habit, per person")
        axes[1, row].set_xlabel("Dynamical variables (numbers the network carries)")
    a = axes[0, 0]
    a.annotate("deck-wise", (12.7, -2.2), xytext=(6.2, 0.55), color=PURPLE, weight="bold", ha="center")
    a.text(5.6, -6.6, "plain", color=GREY, weight="bold")
    a.text(46, -3.5, "teacher", color=INK, weight="bold", ha="center", va="top")
    save(fig, "fig_size.png")


# ------------------------------------------------------------------------------------------- 5 losses lose their grip
def fig_grip():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.95), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.885, top=0.90, bottom=0.255, wspace=0.12)
    for ax, smp, words, letter in zip(axes, ("horstmann", "replication438"), ("Horstmann (162)", "Replication (438)"), "AB"):
        t = text_of(f"output/pooled/habit_vs_chaser_{smp}.txt")
        t = t[t.index("1c."):t.index("Part 2.")]
        cell = {}
        for m in re.finditer(r"\n(gain|small loss|large loss)\.(?:trials )?([\d-]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", t):
            cell.setdefault(("gain" if m[1] == "gain" else "loss", m[2]), []).append((int(m[3]), float(m[4]), float(m[5]), float(m[6])))
        thirds = ["2-34", "35-67", "68-100"]
        for kind in ("gain", "loss"):
            v = []
            for th in thirds:
                rows = cell[(kind, th)]
                n = sum(r[0] for r in rows)
                v.append([sum(r[0] * r[k] for r in rows) / n for k in (1, 2, 3)])
            x = [0, 1, 2]
            ax.plot(x, [q[1] for q in v], color=GREY, lw=1.7, ls=(0, (1.2, 1.2)), zorder=2)
            ax.plot(x, [q[2] for q in v], color=PURPLE, lw=1.7, ls=(0, (5, 2)), zorder=3)
            ax.plot(x, [q[0] for q in v], "o-", color=INK, lw=1.8, ms=5.5, zorder=4)
            if smp == "replication438":
                ax.text(2.13, v[2][0], f"after a {kind}", va="center")
        title(ax, letter, words)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["2\u201334", "35\u201367", "68\u2013100"])
        ax.set_xlabel("Trials")
        ax.set(xlim=(-0.2, 2.2), ylim=(0.15, 0.62), yticks=[0.2, 0.3, 0.4, 0.5, 0.6])
        ax.set_yticklabels([".2", ".3", ".4", ".5", ".6"])
    axes[0].set_ylabel("Share who stayed on the deck")
    for x, words, kw in ((0.20, "people", dict(color=INK, marker="o", ms=5.5, lw=1.8)), (0.40, "NOVA + habit", dict(color=PURPLE, lw=1.7, ls=(0, (5, 2)))),
                         (0.665, "NOVA", dict(color=GREY, lw=1.7, ls=(0, (1.2, 1.2))))):
        fig.add_artist(plt.Line2D([x, x + 0.045], [0.04, 0.04], **{**kw, "markevery": [0]}) if "marker" not in kw else
                       plt.Line2D([x, x + 0.0225, x + 0.045], [0.04] * 3, markevery=[1], **kw))
        fig.text(x + 0.055, 0.04, words, va="center")
    save(fig, "fig_grip.png")


# ------------------------------------------------------------------------------------- 6 what NOVA + habit still misses
def fig_misses():
    t = text_of("output/pooled/block_rates.txt")
    t = t[t.index("replication438: 438 people"):]
    t = t[t.index("\nall (438 people)"):t.index("\nscheme 1")]
    fig = plt.figure(figsize=(W, 3.0))
    axes = [fig.add_axes([0.075 + 0.1475 * k, 0.17, 0.128, 0.66]) for k in range(4)]
    for k, (ax, deck) in enumerate(zip(axes, "ABCD")):
        s = t[t.index(f"  deck {deck}"):]
        val = lambda name: [(float(m[0]), m[1] == "*") for m in re.findall(r"(\d\.\d{3})(\*?)", re.search(name + r"(.*)", s)[1])[:5]]
        seen, mod = val("observed"), val("nova_habit")
        x = [10, 30, 50, 70, 90]
        ax.plot(x, [v[0] for v in mod], color=PURPLE, lw=1.9, zorder=3)
        ax.plot(x, [v[0] for v in seen], color=INK, lw=1.7, zorder=4)
        for a, v, m in zip(x, seen, mod):
            ax.plot([a], [v[0]], "o", ms=5, mfc=INK if m[1] else "white", mec=INK, mew=1.2, zorder=5)
        ax.set(xlim=(0, 100), ylim=(0.095, 0.375), xticks=[10, 50, 90], yticks=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35])
        ax.set_yticklabels([".10", ".15", ".20", ".25", ".30", ".35"] if k == 0 else [])
        ax.text(0.5, 1.0, f"Deck {deck}", transform=ax.transAxes, ha="center", va="bottom")
        if k:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("Share of choices")
    fig.text(0.075 + 0.1475 * 2, 0.035, "Trial (middle of each block of 20)", ha="center", fontsize=8.5)
    title(axes[0], "A", "Deck choices over the session, replication (438)", y=1.13)
    axes[2].text(62, 0.30, "people", ha="right", weight="bold")
    axes[3].text(97, 0.349, "NOVA + habit", ha="right", color=PURPLE, weight="bold")
    ax = fig.add_axes([0.70, 0.17, 0.29, 0.66])
    sw = text_of("output/rnn/read/switch_targets.txt")
    cut = [m.start() for m in re.finditer(r"\n(?:horstmann|replication438)  \(check", sw)]
    for part, face, off in ((sw[cut[0]:cut[1]], "white", 0.13), (sw[cut[1]:], PURPLE, -0.13)):
        for y, kind in ((1, "gain"), (0, "loss")):
            q = re.findall(rf"X {kind}, Y (?:gain|loss): observed\s+(\d+), expected\s+([\d.]+)", part)[:2]
            v = sum(float(a) for a, _ in q) / sum(float(b) for _, b in q)
            ax.plot([v, 1], [y + off] * 2, color=PURPLE, lw=1.4, zorder=2)
            ax.plot([v], [y + off], "o", ms=6, mfc=face, mec=PURPLE, mew=1.4, zorder=3)
    ax.axvline(1, color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.set(xlim=(0.6, 1.05), ylim=(-0.75, 1.7), xticks=[0.6, 0.7, 0.8, 0.9, 1.0], yticks=[])
    ax.set_xticklabels([".6", ".7", ".8", ".9", "1"])
    ax.spines["left"].set_visible(False)
    ax.text(0.605, 1.38, "after a gain on the deck left")
    ax.text(0.605, 0.38, "after a loss on the deck left")
    for x, face, words in ((0.62, "white", "Horstmann"), (0.80, PURPLE, "Replication")):
        ax.plot([x], [-0.55], "o", ms=5, mfc=face, mec=PURPLE, mew=1.3)
        ax.text(x + 0.02, -0.55, words, va="center")
    ax.set_xlabel("Returns: observed / predicted", labelpad=5)
    title(ax, "B", "Back to the deck just left", y=1.13)
    save(fig, "fig_misses.png")


# ------------------------------------------------------------------------------------------ 7 a readout next to the model
def fig_readout():
    t = text_of("output/figures/paper3/fig6_readout.txt")
    cut = t.index("\nreplication438 (438")
    halves = (t[:cut], t[cut:])
    look = (("deckwise1", "Deck-wise, 1 unit", LIGHT, "o", "-", "#8d7fc0"), ("deckwise2", "Deck-wise, 2 units", PURPLE, "o", "-", PURPLE),
            ("diagonal4", "One unit per deck", "#8d7fc0", "^", "-", "#8d7fc0"), ("NOVA, group means", "NOVA, everyone at the group means", "white", "s", (0, (4, 2)), GREY),
            ("NOVA, each person's fit", "NOVA, each person's own fit", INK, "s", "-", INK))
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.098, right=0.99, top=0.94, bottom=0.19, wspace=0.08, hspace=0.26)
    for row, (side, when) in enumerate(((0, "after a gain"), (1, "after a loss"))):
        for col, (part, smp) in enumerate(zip(halves, ("Horstmann (162)", "Replication (438)"))):
            ax = axes[row, col]
            ax.axhline(0, color=GREY, lw=0.8)
            for k, (key, _, face, mk, ls, line) in enumerate(look):
                s = part[part.index("  " + key):].split("\n")[1:4]
                v = [[float(a) for a in re.findall(r"-?\d+\.\d+", q)] for q in s]
                est, lo, hi = (q[4 * side:4 * side + 4] for q in v)
                x = [a + 0.07 * (k - 2) for a in range(4)]
                ax.plot(x, est, color=line, lw=1.6, ls=ls, zorder=3 + (k == 4))
                for a, b, c in zip(x, lo, hi):
                    ax.plot([a, a], [b, c], color=line, lw=1.2, zorder=3)
                ax.plot(x, est, mk, ms=5, mfc=face, mec=line, mew=1.2, zorder=4 + (k == 4), ls="none")
            title(ax, "ABCD"[2 * row + col], f"{smp}, {when}", y=1.01)
            ax.set(xticks=range(4), ylim=(-0.2, 0.75), yticks=[-0.2, 0, 0.2, 0.4, 0.6])
            ax.set_xticklabels(["0\u20134", "5\u201314", "15\u201329", "30\u201399"])
            ax.set_yticklabels([short(v) for v in (-0.2, 0, 0.2, 0.4, 0.6)])
            ax.tick_params(labelbottom=True)
        axes[row, 0].set_ylabel("Learning rate seen\nin the deck values")
    for c in (0, 1):
        axes[1, c].set_xlabel("Earlier choices of the chosen deck")
    hs = [plt.Line2D([], [], color=line, marker=mk, ms=5, mfc=face, mec=line, mew=1.2, lw=1.6, ls=ls, label=words) for _, words, face, mk, ls, line in look]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=2.6, columnspacing=1.8, bbox_to_anchor=(0.53, -0.005))
    save(fig, "fig_readout.png")


for f in (fig_networks, fig_registered, fig_situations, fig_size, fig_grip, fig_misses, fig_readout):
    f()
    print("made", f.__name__)
