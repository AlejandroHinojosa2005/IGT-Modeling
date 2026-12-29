"""Paper 3, the shorter version (December 28, 2026): two new figures, in the style of script 70.

  fig_loop.png       the study as a loop (a diagram, no numbers)
  fig_guesses.png    the three ideas and what became of them: the mean gain per person, with 95% intervals
                     output/pooled/nova_variants_replication438.txt   loss chaser and habit against NOVA
                     output/pooled/paper3_defences.txt                habit in the three samples (section 1)
                     output/pooled/pingpong_replication438.txt        the choice kernel and Ping Pong against NOVA + habit

Every number is read from a result file; nothing is typed here.
Usage (from the project folder, with any Python that has numpy and matplotlib):
  python3 scripts/119_paper3_story_figures.py [out_dir]      (default: paper/figures/paper3)
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper/figures/paper3"
# the colours, sizes and fonts of script 70
INK, PURPLE, GREY, BAND = "#121016", "#5B4B8A", "#625d6b", "#ece8f4"
W = 6.5                                                    # inches: the width of the page's text
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8.8,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "xtick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 8.8, "xtick.labelsize": 8.5, "savefig.dpi": 400})


def text_of(path):
    with open(path) as f:
        return f.read()


def num(v, d=2, plus=True):                                # a true minus sign
    return ("\u2212" if v < 0 else "+" if plus else "") + f"{abs(v):.{d}f}"


def short(v, _=None):                                      # .5, not 0.5
    s = f"{abs(v):.3f}".rstrip("0").rstrip(".")
    s = s[1:] if s.startswith("0.") else s
    return ("\u2212" if v < 0 and s != "0" else "") + (s or "0")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------ the loop
def fig_loop():
    H = 3.52
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 100 * H / W))
    ax.axis("off")

    def box(x, y, w, h, head, lines, fc="white", ec=INK, lw=1.0, hc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw, zorder=2))
        n = len(lines)
        top = y + h / 2 + (n * 2.35) / 2
        ax.text(x + w / 2, top, head, ha="center", va="center", fontsize=9.6, weight="bold", color=hc, zorder=3)
        for i, s in enumerate(lines):
            ax.text(x + w / 2, top - 3.0 - 2.55 * i, s, ha="center", va="center", fontsize=8.1, color=INK, zorder=3)

    def arrow(a, b, style="arc3,rad=0", color=INK, lw=1.3):
        ax.add_patch(FancyArrowPatch(a, b, connectionstyle=style, arrowstyle="-|>", mutation_scale=11, lw=lw, color=color,
                                     shrinkA=0, shrinkB=0, zorder=4))

    # one round
    y, h = 38.5, 13.0
    box(1.0, y, 14.5, h, "NOVA", ["a model that", "can be read"], fc=BAND, ec=PURPLE, hc=PURPLE)
    box(20.0, y, 18.6, h, "Look", ["Where can a network", "predict what the", "model cannot?"])
    box(43.1, y, 14.5, h, "Guess", ["Write one term", "that would", "repair it."])
    box(62.1, y, 17.2, h, "Test", ["Does it predict", "choices it was", "not fit to?"])
    box(84.4, y, 14.6, h, "NOVA", ["with the term,", "or without it"], fc=BAND, ec=PURPLE, hc=PURPLE)
    for a, b in ((15.5, 20.0), (38.6, 43.1), (57.6, 62.1), (79.3, 84.4)):
        arrow((a + 0.4, y + h / 2), (b - 0.3, y + h / 2))
    yb = y - 4.2                                             # the way back
    ax.plot([91.7, 91.7, 29.3], [y - 0.3, yb, yb], color=INK, lw=1.3, zorder=1, solid_joinstyle="round")
    arrow((29.3, yb), (29.3, y - 0.4))
    ax.text(60.5, yb - 0.2, "and look again", ha="center", va="center", fontsize=8.4, style="italic", color=INK,
            bbox=dict(fc="white", ec="none", pad=2.2), zorder=5)

    # what went around
    cols = (1.0, 22.0, 55.0, 84.4)
    ax.text(cols[1], 28.2, "What it says", fontsize=8.3, color=GREY, va="center")
    ax.text(cols[2], 28.2, "What happened", fontsize=8.3, color=GREY, va="center")
    rows = (("Loss chaser", ["A deck that has just cost you", "pulls you back."], ["It repaired the error it was built for", "and made others."], "Dropped"),
            ("Habit", ["The more often you have chosen a", "deck, the more it pulls you."], ["It helped, and helped again", "in two new samples."], "Kept"),
            ("Ping Pong", ["A pull builds up while you stay,", "and turns when you leave."], ["The model predicted worse."], "Dropped"))
    for i, (name, says, happened, fate) in enumerate(rows):
        yc = 22.2 - 8.1 * i
        kept = fate == "Kept"
        if kept:
            ax.add_patch(FancyBboxPatch((0.2, yc - 3.7), 98.8, 7.4, boxstyle="round,pad=0,rounding_size=1.0", fc=BAND, ec="none", zorder=0))
        ax.text(cols[0], yc, name, fontsize=9.4, weight="bold", va="center", color=PURPLE if kept else INK)
        for c, lines in ((cols[1], says), (cols[2], happened)):
            for k, s in enumerate(lines):
                ax.text(c, yc + (len(lines) - 1) * 1.3 - 2.6 * k, s, fontsize=8.3, va="center", color=INK)
        ax.text(cols[3] + 7.3, yc, fate, fontsize=9.2, weight="bold" if kept else "normal", ha="center", va="center",
                color=PURPLE if kept else INK)
        if i:
            ax.plot([0.2, 99], [yc + 4.05] * 2, color="#cfc9da", lw=0.6, zorder=0)
    save(fig, "fig_loop.png")


# ------------------------------------------------------------------------------------------------------ the three ideas
def line(path, name):
    m = re.search(rf"^\s*{name}\s+([+-][\d.]+)\s+SE\s+([\d.]+)\s+z\s+(-?[\d.]+)\s+better for\s+(\d+) of\s+(\d+)", text_of(path), re.M)
    total, se, z, _, n = map(float, m.groups())
    return total / n, se / n, z, int(n)


def fig_guesses():
    variants, defences, pong = (f"output/pooled/{f}.txt" for f in
                                ("nova_variants_replication438", "paper3_defences", "pingpong_replication438"))
    rows = [("Loss chaser", "Replication", line(variants, r"nova_chase\s+- nova"), False),
            ("Habit", "Replication", line(variants, r"nova_habit\s+- nova"), False),
            ("", "Horstmann", line(defences, r"T1, Horstmann \(162\)"), True),
            ("", "Ahn et al.", line(defences, r"T2, Ahn et al\. \(125\)"), True),
            ("Ping Pong", "Replication", line(pong, r"nova_pingpong - nova_habit"), False),
            ("Choice kernel", "Replication", line(pong, r"nova_kernel\s+- nova_habit"), False)]
    ys = [7.6, 6.1, 5.2, 4.3, 2.6, 1.4]
    fig = plt.figure(figsize=(W, 2.75))
    ax = fig.add_axes([0.335, 0.175, 0.475, 0.79])
    ax.axvline(0, color=INK, lw=0.9, zorder=1)
    ax.axhspan(3.75, 6.65, xmin=-0.75, xmax=1.42, color=BAND, clip_on=False, zorder=0, lw=0)
    for (name, sample, (mean, se, z, n), new), y in zip(rows, ys):
        ax.plot([mean - 1.96 * se, mean + 1.96 * se], [y, y], color=PURPLE, lw=2.0, zorder=2, solid_capstyle="round")
        ax.plot([mean], [y], "o", ms=7, mfc=PURPLE if new else "white", mec=PURPLE, mew=1.7, zorder=3)
        t = ax.get_yaxis_transform()
        ax.text(-0.69, y, name, transform=t, weight="bold", fontsize=9.2, va="center", color=PURPLE if name == "Habit" else INK)
        ax.text(-0.31, y, sample, transform=t, fontsize=8.6, va="center")
        ax.text(1.17, y, num(mean), transform=t, fontsize=8.6, va="center", ha="right")
        ax.text(1.37, y, num(z, plus=False), transform=t, fontsize=8.6, va="center", ha="right")
        print(f"  {name or 'Habit':14s} {sample:12s} n {n:4d}  mean {mean:+.3f} ({mean - 1.96 * se:+.3f} to {mean + 1.96 * se:+.3f})  z {z:.2f}")
    t = ax.get_yaxis_transform()
    for x, s, ha in ((1.17, "Mean", "right"), (1.37, "z", "right")):
        ax.text(x, 8.75, s, transform=t, fontsize=8.6, ha=ha, va="center", style="italic" if s == "z" else "normal")
    ax.set(ylim=(0.7, 9.1), xlim=(-1.95, 0.85), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(short)
    ax.set_xticks([-1.5, -1, -0.5, 0, 0.5])
    ax.set_xlabel("Mean gain per person, in log-probability")
    save(fig, "fig_guesses.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_loop()
    print("The three ideas (mean gain per person, 95% interval):")
    fig_guesses()
