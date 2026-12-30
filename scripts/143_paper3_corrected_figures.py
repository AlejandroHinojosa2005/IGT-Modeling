"""Paper 3 with settled fits: the figures that change, and the few numbers of the text that stand in no other result file. Written December 30, 2026.

The settled fits (script 136) gave two answers for most comparisons, one from each start. By the rule at the top of script 136, the paper gives both and leads with the one that is worse for habit.
  fig_guesses.png      the three ideas: the leading start as a dot with its 95% interval, the other start as a small tick        output/paper3_corrected/settled.txt
  fig_situations.png, fig_size.png, fig_grip.png, fig_misses.png      scripts 70's own functions, on the results from the whole start (output/paper3_corrected)
  numbers.txt          the gain per person, one effect in the three samples or not, both new samples together, for both starts; the share of the gap to Centaur that habit closed
  fig_loop.png         one line of its table said that habit helped in two new samples; it now says what the settled fits say (found by an outside audit)
fig_networks, fig_registered (the tests as registered) and fig_readout do not change. Every number is read from a result file; nothing is typed here

  python3 scripts/143_paper3_corrected_figures.py [out_dir]      # from the project folder, with any Python that has numpy and matplotlib. Default: paper/figures/paper3
"""
import math
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = "output/paper3_corrected"
OUT = sys.argv[1] if len(sys.argv) > 1 else "paper/figures/paper3"


def functions(file, until, old="", new=""):
    """The functions of an older script, without its last part, which draws everything at once. old, new: words of a figure that the settled fits have made wrong."""
    with open(os.path.join(HERE, file), encoding="utf-8") as f:
        source = f.read()
    assert source.count(until) == 1, file + " has changed"
    if old:
        assert source.count(old) == 1, file + " has changed"
        source = source.replace(old, new)
    m = types.ModuleType(file)
    m.__file__ = os.path.join(HERE, file)
    exec(compile(source[:source.index(until)], file, "exec"), m.__dict__)
    return m


sys.argv = [sys.argv[0], OUT]
F, S = functions("70_paper3_figures.py", "\nfor f in (fig_networks"), functions("119_paper3_story_figures.py", "\nif __name__ ==",
                                                                                                   '"It helped, and helped again", "in two new samples."', '"It helped, held in one new sample,", "and was uncertain in the other."')
plt = F.plt


def text_of(path):                                         # the settled result of the same name; never the registered one
    with open(os.path.join(NEW, os.path.basename(path)), encoding="utf-8") as f:
        return f.read()


F.text_of = S.text_of = text_of
TITLES = {"habit, replication438": "habit - NOVA, replication438", "habit, horstmann": "habit - NOVA, horstmann", "habit, ahn2014": "habit - NOVA, ahn2014",
          "chaser": "loss chaser - NOVA", "kernel": "choice kernel - habit", "pingpong": "Ping Pong - habit"}


def both(what):
    """{start: (total, SE, z, better, people)} of one comparison in settled.txt."""
    t = text_of("settled.txt")
    body = t[t.index("\n " + TITLES[what]):].split("\n")[2:6]
    out = {}
    for l in body:
        name = "whole" if l.strip().startswith("SETTLED") else "narrow" if "narrow start" in l else "registered" if l.strip().startswith("registered") else None
        if name:
            m = re.search(r"([+-][\d.]+)\s+SE\s+([\d.]+)\s+z\s+(-?[\d.]+).*better for\s+(\d+) of (\d+)", l)
            out[name] = tuple(float(x) for x in m.groups())
    assert set(out) == {"whole", "narrow", "registered"}, what
    return out


def lead(what):
    """The start that is worse for habit. In the rows of the chaser habit is no part, so the start that is better for the chaser leads: the harder one for the choice of habit."""
    r = both(what)
    worse = min if what.startswith("habit") else max
    k = worse(("whole", "narrow"), key=lambda s: r[s][2])
    return r[k], r["narrow" if k == "whole" else "whole"], k


def fig_guesses():
    rows = [("Loss chaser", "Replication", "chaser", False), ("Habit", "Replication", "habit, replication438", False), ("", "Horstmann", "habit, horstmann", True),
            ("", "Ahn et al.", "habit, ahn2014", True), ("Ping Pong", "Replication", "pingpong", False), ("Choice kernel", "Replication", "kernel", False)]
    ys = [7.6, 6.1, 5.2, 4.3, 2.6, 1.4]
    fig = plt.figure(figsize=(S.W, 2.75))
    ax = fig.add_axes([0.335, 0.175, 0.475, 0.79])
    ax.axvline(0, color=S.INK, lw=0.9, zorder=1)
    ax.axhspan(3.75, 6.65, xmin=-0.75, xmax=1.42, color=S.BAND, clip_on=False, zorder=0, lw=0)
    for (name, sample, what, new), y in zip(rows, ys):
        (total, se, z, _, n), other, k = lead(what)
        mean, se = total / n, se / n
        ax.plot([mean - 1.96 * se, mean + 1.96 * se], [y, y], color=S.PURPLE, lw=2.0, zorder=2, solid_capstyle="round")
        ax.plot([mean], [y], "o", ms=7, mfc=S.PURPLE if new else "white", mec=S.PURPLE, mew=1.7, zorder=3)
        ax.plot([other[0] / n] * 2, [y - 0.36, y + 0.36], color=S.INK, lw=1.6, zorder=4)
        t = ax.get_yaxis_transform()
        ax.text(-0.69, y, name, transform=t, weight="bold", fontsize=9.2, va="center", color=S.PURPLE if name == "Habit" else S.INK)
        ax.text(-0.31, y, sample, transform=t, fontsize=8.6, va="center")
        ax.text(1.17, y, S.num(mean), transform=t, fontsize=8.6, va="center", ha="right")
        ax.text(1.37, y, S.num(z, plus=False), transform=t, fontsize=8.6, va="center", ha="right")
        print(f"  {name or 'Habit':14s} {sample:12s} leads: {k:6s} mean {mean:+.3f} ({mean - 1.96 * se:+.3f} to {mean + 1.96 * se:+.3f})  z {z:.2f}; the other start {other[0] / n:+.3f}, z {other[2]:.2f}")
    t = ax.get_yaxis_transform()
    for x, s, ha in ((1.17, "Mean", "right"), (1.37, "z", "right")):
        ax.text(x, 8.75, s, transform=t, fontsize=8.6, ha=ha, va="center", style="italic" if s == "z" else "normal")
    ax.set(ylim=(0.7, 9.1), xlim=(-1.95, 0.95), yticks=[])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(S.short)
    ax.set_xticks([-1.5, -1, -0.5, 0, 0.5])
    ax.set_xlabel("Mean gain per person, in log-probability")
    S.save(fig, "fig_guesses.png")


def numbers():
    out = ["Paper 3, numbers of the text that stand in no other file (scripts/143_paper3_corrected_figures.py)", ""]
    one = lambda z: 0.5 * math.erfc(z / math.sqrt(2))
    for k in ("registered", "whole", "narrow"):
        R = [both("habit, " + s)[k] for s in ("replication438", "horstmann", "ahn2014")]
        m, se = [r[0] / r[4] for r in R], [r[1] / r[4] for r in R]
        w = [1 / s ** 2 for s in se]
        mean = sum(a * b for a, b in zip(w, m)) / sum(w)
        q = sum(a * (b - mean) ** 2 for a, b in zip(w, m))
        total, e = R[1][0] + R[2][0], math.hypot(R[1][1], R[2][1])
        out += [f"{ {'registered': 'as registered', 'whole': 'settled, whole start', 'narrow': 'settled, narrow start'}[k]}",
                "  gain per person (SE): " + ", ".join(f"{s} {a:.2f} ({b:.2f})" for s, a, b in zip(("replication", "Horstmann", "Ahn et al."), m, se)),
                f"  one effect in the three samples? weighted mean {mean:.2f} (SE {sum(w) ** -0.5:.2f}); Q {q:.2f} on 2 df, p {math.exp(-q / 2):.2f}",
                f"  Horstmann and Ahn et al. together: {total:+.1f}, SE {e:.1f}, z {total / e:.2f}, one-sided p {one(total / e):.5f}; better for {R[1][3] + R[2][3]:.0f} of {R[1][4] + R[2][4]:.0f}; mean per person {total / (R[1][4] + R[2][4]):.2f}"]
    t = text_of("network_size.txt")
    for who, a, b in (("the 17 from the Horstmann sample", "horstmann: 17 people", "replication438: 87"), ("the 87 from the replication sample", "replication438: 87 people", None)):
        p = t[t.index(a):t.index(b) if b else None]
        gap = -float(re.search(r"forward nova - Centaur\s+([+-][\d.]+)", p).group(1))
        gain = float(re.search(r"forward NOVA \+ habit - forward NOVA\s+([+-][\d.]+)", p).group(1))
        out.append(f"{who}: NOVA's gap to Centaur {gap:.1f}; habit closed {gain:.1f} of it, {gain / gap:.0%}")
    with open(os.path.join(NEW, "numbers.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    numbers()
    S.fig_loop()
    fig_guesses()
    for f in (F.fig_situations, F.fig_size, F.fig_grip, F.fig_misses):
        f()
    print("->", OUT)
