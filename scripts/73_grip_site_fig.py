"""The research site's figure "Losses lose their grip" (paper 3, Figure 7, after a loss only). Descriptive.

Written December 21, 2026. Reads two committed result files (part 1c of the habit_vs_chaser files), pools small and
large losses by their number of choices, and writes the figure's HTML. Standard library only. From the project folder:
    python3 scripts/73_grip_site_fig.py OUT.qmd
"""
import re, sys

FILES = [("438 people", "output/pooled/habit_vs_chaser_replication438.txt"),
         ("162 people", "output/pooled/habit_vs_chaser_horstmann.txt")]
THIRDS = [("trials 2-34", "early"), ("35-67", "middle"), ("68-100", "late")]
SERIES = [("stayed", "people"), ("habit", "NOVA + habit"), ("NOVA", "NOVA")]
SRC = "https://github.com/AlejandroHinojosa2005/IGT-Modeling/blob/cedbf2555569376d13100feda7dc08abf12c353f/"


def read(path):
    """Share stayed and predicted after any net loss, by third: the mean of small and large loss, weighted by n."""
    lines = open(path).read().split("1c. ", 1)[1].splitlines()[1:]
    head = lines[0].split()
    rows = {}
    for ln in lines[1:]:
        m = re.match(r"((?:small|large) loss)\.(trials 2-34|35-67|68-100)\s+(.*)", ln)
        if m and (m[1], m[2]) not in rows:
            rows[m[1], m[2]] = dict(zip(head, map(float, m[3].split())))
    assert len(rows) == 6, path
    out = {}
    for key, _ in SERIES:
        out[key] = []
        for t, _ in THIRDS:
            a, b = rows["small loss", t], rows["large loss", t]
            out[key].append((a[key] * a["n"] + b[key] * b["n"]) / (a["n"] + b["n"]))
    out["n"] = [int(rows["small loss", t]["n"] + rows["large loss", t]["n"]) for t, _ in THIRDS]
    return out


def panel(name, d):
    W, H, L, R, T, B = 300, 220, 38, 10, 14, 30
    lo, hi = .15, .35
    x = lambda i: L + 24 + i * (W - L - R - 48) / 2
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{name}: share who stayed with a deck after a loss. '
         + "; ".join(f"{lab} {', '.join(f'{100 * v:.1f}%' for v in d[k])}" for k, lab in SERIES) + ' (early, middle, late).">']
    for v in (.15, .20, .25, .30, .35):
        s.append(f'<line class="g" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                 f'<text x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{100 * v:.0f}%</text>')
    for i, (_, lab) in enumerate(THIRDS):
        s.append(f'<text x="{x(i):.1f}" y="{H - 8}" text-anchor="middle">{lab}</text>')
    for key, cls in (("NOVA", "nova"), ("habit", "habit"), ("stayed", "people")):
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(d[key]))
        s.append(f'<polyline class="{cls}" points="{pts}"/>')
        lab = dict(SERIES)[key]
        for i, v in enumerate(d[key]):
            s.append(f'<g class="pt {cls}"><title>{lab}, {THIRDS[i][1]}: {100 * v:.1f}%</title>'
                     f'<circle class="hit" cx="{x(i):.1f}" cy="{y(v):.1f}" r="11"/><circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4"/></g>')
    for i in (0, 2):
        up = d["stayed"][i] > d["NOVA"][i]
        s.append(f'<text class="v" x="{x(i):.1f}" y="{y(d["stayed"][i]) + (-11 if up else 19):.1f}" text-anchor="middle">{100 * d["stayed"][i]:.1f}%</text>')
    return f'<div><div class="gr-name">{name}</div>' + "".join(s) + "</svg></div>"


D = [(name, read(p)) for name, p in FILES]
fig = ['```{=html}', '<figure class="grip" aria-label="Share of choices on which people stayed with a deck after a loss, by third of the session, against two models.">',
       '<div class="igt-head">Losses lose their <span class="m">grip</span></div>',
       '<div class="wp-key"><span><i class="k-line"></i>people</span><span><i class="k-hab"></i>NOVA + habit</span><span><i class="k-ghost"></i>NOVA</span></div>',
       '<div class="gr-row">' + "".join(panel(n, d) for n, d in D) + "</div>",
       '<figcaption class="fig-note">How often people stayed with a deck right after losing on it, early (trials 2 to 34), middle (35 to 67) and late (68 to 100) in the session, and how often each model expected it. Both models were scored on choices they were not fit to. This was found by looking at the data, so it describes and does not test. Sources: '
       + " · ".join(f'<a href="{SRC}{p}">{n}</a>' for n, p in FILES) + '.</figcaption>', '</figure>', '```', '']
open(sys.argv[1], "w").write("\n".join(fig))
for n, d in D:
    print(n, "choices after a loss:", d["n"])
    for k, lab in SERIES:
        print(f"  {lab:13s}", " ".join(f"{100 * v:.1f}" for v in d[k]))
