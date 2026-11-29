#!/usr/bin/env python
"""Generate the README result figures as dependency-free SVGs.

All values live in the DATA section below. Each value carries a *status*:

  published    -> solid blue      (numbers reported in prior work)
  preliminary  -> solid orange    (rough estimates from our early runs)
  projected    -> hatched aqua    (planning targets, NOT measurements)

When real measurements come in, edit the value, set its status to "measured",
and re-run:   python docs/figures/make_figures.py
"""
from __future__ import annotations

import os
from html import escape

OUT = os.path.dirname(os.path.abspath(__file__))

# ============================================================================ DATA
PUSHT_SUCCESS = [  # (method, success %, status)
    ("DINO-WM, offline expert data", 90, "published"),
    ("DINO-WM, offline random data", 35, "projected"),
    ("Method 1: greedy action scorer", 15, "preliminary"),
    ("Method 1 + tree search + collision reward", 55, "projected"),
    ("Method 2: iterative training + planning", 68, "projected"),
    ("Method 2 + neural action scorer", 78, "projected"),
]
PUSHT_RANGE = {"Method 2 + neural action scorer": (73, 83)}  # projected sensitivity range

INTRINSIC = [  # (reward, success %, contact coverage %) - all projected, Method 2
    ("No intrinsic reward", 40, 8),
    ("Whole-frame pixel change", 52, 15),
    ("Random Network Distillation", 58, 19),
    ("Pusher–T collision reward", 68, 34),
]

BREAKOUT = [  # (method, episode return, status)
    ("Random policy", 1.7, "published"),
    ("DINO-WM Method 1", 4, "preliminary"),
    ("Vanilla DreamerV3 (our reproduction)", 22, "projected"),
    ("DreamerV3 + mixed exploration", 30, "projected"),
    ("Human reference (Atari 100k)", 30.5, "published"),
    ("DreamerV3, published (Atari 100k)", 31.1, "published"),
    ("DreamerV3 + mixed expl. + imagination masking", 36, "projected"),
]

EXPLORATION_FRACTION = {  # fraction % -> return (all projected)
    "x": [0, 25, 50, 75],
    "Without masking": [22, 28, 30, 19],
    "With masking": [22, 31, 36, 29],
}

# ============================================================================ STYLE
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
CSS = f"""
  svg {{ font-family: {FONT}; }}
  .surface {{ fill: #ffffff; }}
  .t1 {{ fill: #191919; }}
  .t2 {{ fill: #666666; }}
  .grid {{ stroke: #e6e6e6; stroke-width: 1; }}
  .axis {{ stroke: #bdbdbd; stroke-width: 1; }}
  .published {{ fill: #257de0; }}
  .preliminary {{ fill: #f47230; }}
  .measured {{ fill: #6a4ce2; }}
  .projected {{ fill: url(#hatch); }}
  .hatch-bg {{ fill: #00b894; }}
  .hatch-ln {{ stroke: #00805f; stroke-width: 2.2; }}
  .range {{ stroke: #191919; stroke-width: 1.5; }}
  .s1 {{ stroke: #257de0; fill: #257de0; }}
  .s2 {{ stroke: #f47230; fill: #f47230; }}
  .ring {{ stroke: #ffffff; stroke-width: 2; }}
  @media (prefers-color-scheme: dark) {{
    .surface {{ fill: #191919; }}
    .t1 {{ fill: #efefef; }}
    .t2 {{ fill: #9c9c9c; }}
    .grid {{ stroke: #2e2e2e; }}
    .axis {{ stroke: #4a4a4a; }}
    .published {{ fill: #338ced; }}
    .preliminary {{ fill: #e76624; }}
    .measured {{ fill: #9887ef; }}
    .hatch-bg {{ fill: #00a888; }}
    .hatch-ln {{ stroke: #00d3aa; }}
    .range {{ stroke: #efefef; }}
    .s1 {{ stroke: #338ced; fill: #338ced; }}
    .s2 {{ stroke: #e76624; fill: #e76624; }}
    .ring {{ stroke: #191919; }}
  }}
"""
DEFS = """
  <pattern id="hatch" patternUnits="userSpaceOnUse" width="7" height="7" patternTransform="rotate(45)">
    <rect class="hatch-bg" width="7" height="7"/>
    <line class="hatch-ln" x1="0" y1="0" x2="0" y2="7"/>
  </pattern>
"""
LABELS = {"published": "Published", "preliminary": "Preliminary estimate",
          "projected": "Projected target (not measured)", "measured": "Measured"}


def svg_doc(w: int, h: int, body: str, title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-label="{escape(title)}">\n<title>{escape(title)}</title>\n'
            f'<style>{CSS}</style>\n<defs>{DEFS}</defs>\n'
            f'<rect class="surface" width="{w}" height="{h}" rx="10"/>\n{body}</svg>\n')


def text(x, y, s, cls="t1", size=13, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>\n')


def bar_path(x0, y, length, h, r=4):
    """Bar anchored at x0 with a rounded data-end on the right only."""
    r = min(r, length / 2, h / 2)
    x1 = x0 + length
    return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")


def legend(x, y, statuses):
    out, cx = "", x
    for s in statuses:
        out += f'<rect class="{s}" x="{cx}" y="{y - 10}" width="14" height="14" rx="3"/>\n'
        out += text(cx + 20, y + 1, LABELS[s], "t2", 12)
        cx += 20 + 7.0 * len(LABELS[s]) + 22
    return out


def fmt(v, status):
    s = f"{v:g}"
    return f"~{s}" if status == "preliminary" else s


def hbar_chart(rows, path, title, subtitle, unit, vmax, ticks, ranges=None, label_w=330, w=860):
    ranges = ranges or {}
    top, row_h, bar_h = 96, 38, 20
    plot_x, plot_w = label_w + 24, w - label_w - 24 - 70
    h = top + row_h * len(rows) + 46
    sx = lambda v: plot_x + plot_w * v / vmax
    body = text(24, 34, title, "t1", 17, weight=600) + text(24, 56, subtitle, "t2", 12.5)
    body += legend(24, 80, [s for s in ("published", "preliminary", "projected", "measured")
                            if any(r[2] == s for r in rows)])
    y_end = top + row_h * len(rows)
    for t in ticks:
        body += f'<line class="grid" x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{y_end}"/>\n'
        body += text(sx(t), y_end + 18, f"{t:g}{unit}", "t2", 11.5, "middle")
    body += f'<line class="axis" x1="{plot_x}" y1="{top - 6}" x2="{plot_x}" y2="{y_end}"/>\n'
    for i, (name, v, status) in enumerate(rows):
        y = top + i * row_h + (row_h - bar_h) / 2
        body += text(label_w + 12, y + bar_h / 2 + 4.5, name, "t1", 13, "end")
        body += f'<path class="{status}" d="{bar_path(plot_x, y, max(sx(v) - plot_x, 2), bar_h)}"/>\n'
        vx = sx(v) + 8
        if name in ranges:
            lo, hi = ranges[name]
            cy = y + bar_h / 2
            body += (f'<line class="range" x1="{sx(lo):.1f}" y1="{cy}" x2="{sx(hi):.1f}" y2="{cy}"/>'
                     f'<line class="range" x1="{sx(lo):.1f}" y1="{cy - 6}" x2="{sx(lo):.1f}" y2="{cy + 6}"/>'
                     f'<line class="range" x1="{sx(hi):.1f}" y1="{cy - 6}" x2="{sx(hi):.1f}" y2="{cy + 6}"/>\n')
            vx = sx(hi) + 8
            body += text(vx, y + bar_h / 2 + 4.5, f"{fmt(v, status)}{unit}  (range {lo}–{hi})", "t1", 12.5, weight=600)
        else:
            body += text(vx, y + bar_h / 2 + 4.5, f"{fmt(v, status)}{unit}", "t1", 12.5, weight=600)
    with open(path, "w") as f:
        f.write(svg_doc(w, h, body, title))


def intrinsic_chart(path):
    title = "Intrinsic reward comparison (Method 2, PushT)"
    w, label_w, top, row_h, bar_h = 860, 210, 96, 38, 20
    panel_w = (w - label_w - 24 - 3 * 30) / 2
    h = top + row_h * len(INTRINSIC) + 46
    body = text(24, 34, title, "t1", 17, weight=600)
    body += text(24, 56, "All values are projected targets. Task-relevant curiosity vs generic novelty.", "t2", 12.5)
    body += legend(24, 80, ["projected"])
    y_end = top + row_h * len(INTRINSIC)
    for i, (name, *_ ) in enumerate(INTRINSIC):
        y = top + i * row_h + (row_h - bar_h) / 2
        body += text(label_w + 12, y + bar_h / 2 + 4.5, name, "t1", 13, "end")
    for p, (ptitle, idx, vmax, ticks) in enumerate([("Planning success", 1, 100, (0, 25, 50, 75, 100)),
                                                    ("Contact coverage", 2, 50, (0, 25, 50))]):
        px = label_w + 24 + p * (panel_w + 40)
        pw = panel_w - 40
        sx = lambda v: px + pw * v / vmax
        body += text(px, top - 14, ptitle, "t2", 12, weight=600)
        for t in ticks:
            body += f'<line class="grid" x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{y_end}"/>\n'
            body += text(sx(t), y_end + 18, f"{t}%", "t2", 11.5, "middle")
        body += f'<line class="axis" x1="{px}" y1="{top - 6}" x2="{px}" y2="{y_end}"/>\n'
        for i, row in enumerate(INTRINSIC):
            v = row[idx]
            y = top + i * row_h + (row_h - bar_h) / 2
            body += f'<path class="projected" d="{bar_path(px, y, sx(v) - px, bar_h)}"/>\n'
            body += text(sx(v) + 7, y + bar_h / 2 + 4.5, f"{v}%", "t1", 12.5, weight=600)
    with open(path, "w") as f:
        f.write(svg_doc(w, h, body, title))


def fraction_chart(path):
    title = "Exploration fraction vs Breakout return (DreamerV3)"
    w, h = 860, 400
    px, py, pw, ph = 80, 100, 600, 240
    xs, vmax = EXPLORATION_FRACTION["x"], 40
    sx = lambda i: px + pw * i / (len(xs) - 1)
    sy = lambda v: py + ph - ph * v / vmax
    body = text(24, 34, title, "t1", 17, weight=600)
    body += text(24, 56, "All values are projected targets (dashed). Hypothesis: an inverted-U, peaking near 50% exploration.", "t2", 12.5)
    series = [("Without masking", "s1"), ("With masking", "s2")]
    lx = 24
    for name, cls in series:
        body += f'<line class="{cls}" x1="{lx}" y1="76" x2="{lx + 22}" y2="76" style="fill:none" stroke-width="2" stroke-dasharray="6 4"/>'
        body += f'<circle class="{cls}" cx="{lx + 11}" cy="76" r="4"/>\n'
        body += text(lx + 30, 80, name, "t2", 12)
        lx += 30 + 7.2 * len(name) + 26
    for t in range(0, vmax + 1, 10):
        body += f'<line class="grid" x1="{px}" y1="{sy(t):.1f}" x2="{px + pw}" y2="{sy(t):.1f}"/>\n'
        body += text(px - 10, sy(t) + 4, t, "t2", 11.5, "end")
    body += f'<line class="axis" x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}"/>\n'
    for i, x in enumerate(xs):
        body += text(sx(i), py + ph + 20, f"{x}%", "t2", 11.5, "middle")
    body += text(px + pw / 2, py + ph + 44, "Fraction of the 32 environments that explore", "t2", 12, "middle")
    body += (f'<text x="22" y="{py + ph / 2:.0f}" class="t2" font-size="12" text-anchor="middle" '
             f'transform="rotate(-90 22 {py + ph / 2:.0f})">Episode return</text>\n')
    for name, cls in series:
        ys = EXPLORATION_FRACTION[name]
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ys))
        body += f'<polyline class="{cls}" points="{pts}" style="fill:none" stroke-width="2" stroke-dasharray="6 4"/>\n'
        for i, v in enumerate(ys):
            body += f'<circle class="{cls} ring" cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="5" style="stroke-width:2"/>\n'
        body += text(sx(len(xs) - 1) + 12, sy(ys[-1]) + 4, f"{name}: {ys[-1]}", "t1", 12.5, weight=600)
    # selective labels: the peak of each series
    for j, (name, cls) in enumerate(series):
        ys = EXPLORATION_FRACTION[name]
        k = max(range(len(ys)), key=ys.__getitem__)
        dy = -12 if j == len(series) - 1 else 22   # lower series: label below its point
        body += text(sx(k), sy(ys[k]) + dy, ys[k], "t1", 12.5, "middle", 600)
    with open(path, "w") as f:
        f.write(svg_doc(w, h, body, title))


def main():
    hbar_chart(PUSHT_SUCCESS, os.path.join(OUT, "pusht_success.svg"),
               "PushT planning success rate",
               "Same DINOv2 encoder and CEM-MPC planner. Hatched bars are projected targets, not measurements.",
               "%", 100, (0, 25, 50, 75, 100), PUSHT_RANGE, label_w=300)
    hbar_chart(BREAKOUT, os.path.join(OUT, "breakout_return.svg"),
               "Atari Breakout episode return (100k agent-step budget)",
               "Published references for context; our DreamerV3 numbers are projected targets, not measurements.",
               "", 40, (0, 10, 20, 30, 40), label_w=330)
    intrinsic_chart(os.path.join(OUT, "intrinsic_rewards.svg"))
    fraction_chart(os.path.join(OUT, "exploration_fraction.svg"))
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
