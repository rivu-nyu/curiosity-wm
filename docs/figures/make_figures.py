#!/usr/bin/env python
"""Generate the README result figures as dependency-free SVGs.

All values live in the DATA section. Each bar carries a source:

  published  -> blue   (external published reference)
  reported   -> green  (internal result reported by the project authors)

Re-run after editing values:   python docs/figures/make_figures.py
"""
from __future__ import annotations

import os
from html import escape

OUT = os.path.dirname(os.path.abspath(__file__))

# ============================================================================ DATA
PUSHT_SD = {  # Finding 1: sample SD over seeds 42, 123, 456 (results/pusht_results.csv)
    "DINO-WM, random data (offline)": 6.1,
    "Method 1: greedy action scorer": 4.2,
    "Method 1 + tree search + collision reward": 6.1,
    "Method 2: iterative training + planning": 7.2,
    "Method 2 + neural action scorer": 6.9,
}
PUSHT_MAIN = [  # Finding 1
    ("DINO-WM, expert data (offline)", 90, "published"),
    ("DINO-WM, random data (offline)", 35, "reported"),
    ("Method 1: greedy action scorer", 15, "reported"),
    ("Method 1 + tree search + collision reward", 55, "reported"),
    ("Method 2: iterative training + planning", 68, "reported"),
    ("Method 2 + neural action scorer", 78, "reported"),
]
COVERAGE_FIXED = [  # Finding 2: 25,000 transitions each
    ("10% contact coverage", 44, "reported"),
    ("20% contact coverage", 57, "reported"),
    ("35% contact coverage", 71, "reported"),
]
QUALITY_QUANTITY = [  # Finding 3
    ("10,000 transitions · 20% contact", 47, "reported"),
    ("25,000 transitions · 20% contact", 57, "reported"),
    ("50,000 transitions · 20% contact", 64, "reported"),
    ("25,000 transitions · 35% contact", 71, "reported"),
]
INTRINSIC = [  # Finding 4: (reward, success %, contact coverage %)
    ("No intrinsic reward", 40, 8),
    ("Whole-frame pixel change", 52, 15),
    ("Random Network Distillation", 58, 19),
    ("Pusher–T collision reward", 68, 34),
]
DYNAMICS = [  # Finding 5: (config, position error %, rotation error deg, normalised displacement error)
    ("Offline random data", 8.2, 18.4, 0.78),
    ("Whole-frame pixel curiosity", 6.4, 14.1, 0.61),
    ("RND curiosity", 5.7, 12.3, 0.53),
    ("Collision-based curiosity", 4.1, 8.6, 0.37),
    ("Offline expert data", 3.2, 6.8, 0.29),
]
BREAKOUT = [  # Findings 6 and 7
    ("Random policy", 1.7, "published"),
    ("Vanilla DreamerV3 (our reproduction)", 22, "reported"),
    ("Mixed exploration, HUD excluded", 28, "reported"),
    ("Mixed exploration, HUD included", 30, "reported"),
    ("Human reference", 30.5, "published"),
    ("HUD excluded + soft start-state weighting", 32, "reported"),
    ("HUD excluded + hard start-state masking", 34, "reported"),
]
EXPLORATION_FRACTION = {  # Finding 8
    "x": ["0%", "25%", "50%", "75%"],
    "series": [("Without masking", [22, 26, 28, 18]), ("With start-state masking", [22, 29, 34, 27])],
}
HUD = [  # Finding 9
    ("Vanilla policy collection", 22, "reported"),
    ("Whole-frame pixel change", 25, "reported"),
    ("Gameplay regions, HUD excluded", 28, "reported"),
    ("Gameplay regions, HUD included", 30, "reported"),
]
HORIZON = {  # Finding 10
    "x": ["25", "50", "100"],
    "series": [
        ("Offline expert DINO-WM", [90, 62, 12]),
        ("Offline random DINO-WM", [35, 21, 3]),
        ("Method 1 + tree + collision", [55, 35, 7]),
        ("Method 2", [68, 47, 13]),
        ("Full CuriosityWM", [78, 55, 18]),
    ],
}

# ============================================================================ STYLE
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
SERIES_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
CSS = f"""
  svg {{ font-family: {FONT}; }}
  .surface {{ fill: #ffffff; }}
  .t1 {{ fill: #191919; }}
  .t2 {{ fill: #666666; }}
  .grid {{ stroke: #e6e6e6; stroke-width: 1; }}
  .axis {{ stroke: #bdbdbd; stroke-width: 1; }}
  .published {{ fill: #257de0; }}
  .reported {{ fill: #00b894; }}
  .err {{ stroke: #191919; stroke-width: 1.5; }}
""" + "".join(f"  .s{i} {{ stroke: {c}; fill: {c}; }}\n" for i, c in enumerate(SERIES_LIGHT)) + """
  .ring { stroke: #ffffff; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #191919; }
    .t1 { fill: #efefef; }
    .t2 { fill: #9c9c9c; }
    .grid { stroke: #2e2e2e; }
    .axis { stroke: #4a4a4a; }
    .published { fill: #338ced; }
    .reported { fill: #00a888; }
    .err { stroke: #efefef; }
    .ring { stroke: #191919; }
""" + "".join(f"    .s{i} {{ stroke: {c}; fill: {c}; }}\n" for i, c in enumerate(SERIES_DARK)) + "  }\n"
LABELS = {"published": "Published reference", "reported": "Author-reported result"}


def svg_doc(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'role="img" aria-label="{escape(title)}">\n<title>{escape(title)}</title>\n'
            f'<style>{CSS}</style>\n<rect class="surface" width="{w}" height="{h}" rx="10"/>\n{body}</svg>\n')


def text(x, y, s, cls="t1", size=13, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>\n')


def bar_path(x0, y, length, h, r=4):
    r = min(r, max(length, 0.1) / 2, h / 2)
    x1 = x0 + max(length, 0.1)
    return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")


def legend(x, y, statuses):
    out, cx = "", x
    for s in statuses:
        out += f'<rect class="{s}" x="{cx}" y="{y - 10}" width="14" height="14" rx="3"/>\n'
        out += text(cx + 20, y + 1, LABELS[s], "t2", 12)
        cx += 20 + 7.0 * len(LABELS[s]) + 22
    return out


def header(title, subtitle):
    return text(24, 34, title, "t1", 17, weight=600) + text(24, 56, subtitle, "t2", 12.5)


def fmt(v, unit):
    return f"{v:g}{unit}"


def hbar_chart(rows, name, title, subtitle, unit, vmax, ticks, label_w=300, w=860, errors=None):
    errors = errors or {}
    top, row_h, bar_h = 96, 38, 20
    plot_x, plot_w = label_w + 24, w - label_w - 24 - 70
    h = top + row_h * len(rows) + 46
    sx = lambda v: plot_x + plot_w * v / vmax
    body = header(title, subtitle)
    body += legend(24, 80, [s for s in ("published", "reported") if any(r[2] == s for r in rows)])
    y_end = top + row_h * len(rows)
    for t in ticks:
        body += f'<line class="grid" x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{y_end}"/>\n'
        body += text(sx(t), y_end + 18, fmt(t, unit), "t2", 11.5, "middle")
    body += f'<line class="axis" x1="{plot_x}" y1="{top - 6}" x2="{plot_x}" y2="{y_end}"/>\n'
    for i, (label, v, status) in enumerate(rows):
        y = top + i * row_h + (row_h - bar_h) / 2
        body += text(label_w + 12, y + bar_h / 2 + 4.5, label, "t1", 13, "end")
        body += f'<path class="{status}" d="{bar_path(plot_x, y, sx(v) - plot_x, bar_h)}"/>\n'
        if label in errors:  # +-1 SD whisker centred on the mean
            e, cy = errors[label], y + bar_h / 2
            lo, hi = sx(max(v - e, 0)), sx(v + e)
            body += (f'<line class="err" x1="{lo:.1f}" y1="{cy}" x2="{hi:.1f}" y2="{cy}"/>'
                     f'<line class="err" x1="{lo:.1f}" y1="{cy - 6}" x2="{lo:.1f}" y2="{cy + 6}"/>'
                     f'<line class="err" x1="{hi:.1f}" y1="{cy - 6}" x2="{hi:.1f}" y2="{cy + 6}"/>\n')
            body += text(hi + 8, cy + 4.5, f"{fmt(v, unit)} ± {e:g}", "t1", 12.5, weight=600)
        else:
            body += text(sx(v) + 8, y + bar_h / 2 + 4.5, fmt(v, unit), "t1", 12.5, weight=600)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(svg_doc(w, h, body, title))


def panel_chart(labels, panels, name, title, subtitle, label_w=210, w=900):
    """Small multiples: one horizontal-bar panel per metric, shared row labels."""
    top, row_h, bar_h, gap = 112, 38, 20, 36
    n = len(panels)
    panel_w = (w - label_w - 24 - 20 - gap * (n - 1)) / n
    h = top + row_h * len(labels) + 46
    body = header(title, subtitle) + legend(24, 82, ["reported"])
    y_end = top + row_h * len(labels)
    for i, lab in enumerate(labels):
        y = top + i * row_h + (row_h - bar_h) / 2
        body += text(label_w + 12, y + bar_h / 2 + 4.5, lab, "t1", 13, "end")
    for p, (ptitle, values, vmax, ticks, unit) in enumerate(panels):
        px = label_w + 24 + p * (panel_w + gap)
        pw = panel_w - 44
        sx = lambda v, px=px, pw=pw, vmax=vmax: px + pw * v / vmax
        body += text(px, top - 14, ptitle, "t2", 12, weight=600)
        for t in ticks:
            body += f'<line class="grid" x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{y_end}"/>\n'
            body += text(sx(t), y_end + 18, fmt(t, unit), "t2", 11.5, "middle")
        body += f'<line class="axis" x1="{px}" y1="{top - 6}" x2="{px}" y2="{y_end}"/>\n'
        for i, v in enumerate(values):
            y = top + i * row_h + (row_h - bar_h) / 2
            body += f'<path class="reported" d="{bar_path(px, y, sx(v) - px, bar_h)}"/>\n'
            body += text(sx(v) + 6, y + bar_h / 2 + 4.5, fmt(v, unit), "t1", 12, weight=600)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(svg_doc(w, h, body, title))


def line_chart(data, name, title, subtitle, xlabel, ylabel, vmax, yticks, unit="", w=860, h=420, label_w=200):
    px, py, pw, ph = 80, 124, w - 80 - label_w - 10, h - 124 - 70
    xs, series = data["x"], data["series"]
    sx = lambda i: px + pw * i / (len(xs) - 1)
    sy = lambda v: py + ph - ph * v / vmax
    body = header(title, subtitle)
    lx, ly = 24, 82
    for k, (sname, _) in enumerate(series):  # legend (wraps)
        wdt = 34 + 6.6 * len(sname) + 18
        if lx + wdt > w - 20:
            lx, ly = 24, ly + 20
        body += f'<line class="s{k}" x1="{lx}" y1="{ly - 4}" x2="{lx + 22}" y2="{ly - 4}" stroke-width="2"/>'
        body += f'<circle class="s{k}" cx="{lx + 11}" cy="{ly - 4}" r="4"/>\n'
        body += text(lx + 30, ly, sname, "t2", 12)
        lx += wdt
    for t in yticks:
        body += f'<line class="grid" x1="{px}" y1="{sy(t):.1f}" x2="{px + pw}" y2="{sy(t):.1f}"/>\n'
        body += text(px - 10, sy(t) + 4, fmt(t, unit), "t2", 11.5, "end")
    body += f'<line class="axis" x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}"/>\n'
    for i, x in enumerate(xs):
        body += text(sx(i), py + ph + 20, x, "t2", 11.5, "middle")
    body += text(px + pw / 2, py + ph + 44, xlabel, "t2", 12, "middle")
    body += (f'<text x="22" y="{py + ph / 2:.0f}" class="t2" font-size="12" text-anchor="middle" '
             f'transform="rotate(-90 22 {py + ph / 2:.0f})">{escape(ylabel)}</text>\n')
    # end labels, nudged apart vertically so they never overlap
    ends = sorted(((sy(vals[-1]), k) for k, (_, vals) in enumerate(series)))
    placed, last = {}, -1e9
    for y, k in ends:
        y = max(y, last + 15)
        placed[k], last = y, y
    for k, (sname, vals) in enumerate(series):
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(vals))
        body += f'<polyline class="s{k}" points="{pts}" style="fill:none" stroke-width="2"/>\n'
        for i, v in enumerate(vals):
            body += f'<circle class="s{k} ring" cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="5" style="stroke-width:2"/>\n'
        if len(series) <= 4:  # direct labels only for few series; otherwise legend + table
            body += text(sx(len(xs) - 1) + 12, placed[k] + 4, f"{sname}: {fmt(vals[-1], unit)}", "t1", 12, weight=600)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(svg_doc(w, h, body, title))


def main():
    hbar_chart(PUSHT_MAIN, "pusht_success.svg", "PushT planning success rate",
               "Error bars: ±1 sample SD over 3 seeds (50 episodes each). Published DINO-WM value has no seed data.",
               "%", 100, (0, 25, 50, 75, 100), errors=PUSHT_SD)
    hbar_chart(COVERAGE_FIXED, "coverage_fixed_size.svg", "Contact coverage at a fixed dataset size",
               "Every dataset has exactly 25,000 training transitions; only the share of contact transitions changes.",
               "%", 100, (0, 25, 50, 75, 100), label_w=220)
    hbar_chart(QUALITY_QUANTITY, "quality_vs_quantity.svg", "Experience quality vs quantity",
               "A 25k-transition, 35%-contact dataset outperforms a 50k-transition, 20%-contact dataset.",
               "%", 100, (0, 25, 50, 75, 100), label_w=270)
    panel_chart([r[0] for r in INTRINSIC],
                [("PushT success", [r[1] for r in INTRINSIC], 100, (0, 50, 100), "%"),
                 ("Contact coverage", [r[2] for r in INTRINSIC], 50, (0, 25, 50), "%")],
                "intrinsic_rewards.svg", "Intrinsic reward comparison (Method 2, PushT)",
                "Task-relevant curiosity vs generic novelty.")
    panel_chart([r[0] for r in DYNAMICS],
                [("Contact position error", [r[1] for r in DYNAMICS], 10, (0, 5, 10), "%"),
                 ("Contact rotation error", [r[2] for r in DYNAMICS], 20, (0, 10, 20), "°"),
                 ("Normalised displacement error", [r[3] for r in DYNAMICS], 1, (0, 0.5, 1), "")],
                "dynamics_error.svg", "Object-dynamics prediction error on contact transitions",
                "Common held-out dataset, consistent pose estimation. Lower is better.", label_w=200, w=960)
    hbar_chart(BREAKOUT, "breakout_return.svg", "Atari Breakout mean episode return (DreamerV3)",
               "32 parallel environments; internal results vs published random and human references.",
               "", 40, (0, 10, 20, 30, 40), label_w=320)
    line_chart(EXPLORATION_FRACTION, "exploration_fraction.svg", "Exploration fraction vs Breakout return",
               "Both configurations peak at 50% exploratory environments among the tested settings.",
               "Fraction of the 32 environments that explore", "Episode return", 40, (0, 10, 20, 30, 40),
               label_w=230)
    hbar_chart(HUD, "hud_ablation.svg", "HUD ablation: region-based exploration in Breakout",
               "Score-display changes are reward-correlated; the HUD-excluded setting is the primary configuration.",
               "", 40, (0, 10, 20, 30, 40), label_w=260)
    line_chart(HORIZON, "horizon.svg", "PushT success vs goal horizon",
               "Goal-generation horizon in environment steps; planner and model horizons fixed.",
               "Goal horizon (environment steps)", "Success rate", 100, (0, 25, 50, 75, 100), unit="%",
               label_w=40)
    print("wrote figures to", OUT)


if __name__ == "__main__":
    main()
