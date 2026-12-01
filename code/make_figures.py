"""Every figure in the paper, from the outputs in out/.

  python3 code/make_figures.py                 # all figures
  python3 code/make_figures.py existence       # one figure
Output: paper/figures/*.pdf

fig_tradeoff (sparsity against the number of realistic-placement fields a design seats) is no longer included in the
paper (cut with the realistic set); it is kept, cheap and still reproducible, but not drawn by default:
  python3 code/make_figures.py tradeoff

fig_exposure (exposure by association size) is no longer included in the paper (cut in iter8; Sec. 3.2 keeps one
sentence); it is still drawn from out/analysis/exposure_summary.json so that the analysis stays reproducible.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from core import clusters, fields  # noqa: E402

OUT = ROOT / "out"
FIG = ROOT / "paper" / "figures"

# reference palette, light mode (categorical slots 1-3, validated as a set, all pairs)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#b5b3ad", "#e4e3df"
EDGE = "#c3c2b7"          # background matches in the rings: one step darker than the grid, lighter than the dots
BAND = "#f0efec"          # neutral wash for a shaded range
GREY_ALPHA = 0.55         # unnamed designs in the trade-off figure: faded behind the named ones (at 0.35 the grey
                          # would be as light as the gridlines)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "font.family": "sans-serif",
})


def circulant(gens, n=36):
    return sorted({(min(i, (i + s) % n), max(i, (i + s) % n)) for i in range(n) for s in gens})


def _ring(ax, n, edges, order, hl, labels=None, title="", missing=False):
    """Teams on a circle (in `order`), all matches light, the highlighted set's matches bold. With `missing`, the
    pairs of the highlighted set that do not meet are drawn as thin dashed lines (the one pairing a nine-match
    group lacks)."""
    ang = {v: np.pi / 2 - 2 * np.pi * i / n for i, v in enumerate(order)}
    xy = {v: (np.cos(a), np.sin(a)) for v, a in ang.items()}
    hl = set(hl)
    for u, v in edges:
        if u in hl and v in hl:
            continue
        ax.plot(*zip(xy[u], xy[v]), color=EDGE, lw=0.5, zorder=1, solid_capstyle="round")
    for u, v in edges:
        if u in hl and v in hl:
            ax.plot(*zip(xy[u], xy[v]), color=ORANGE, lw=2, zorder=2, solid_capstyle="round")
    if missing:
        met = {frozenset(e) for e in edges}
        for u in sorted(hl):
            for v in sorted(hl):
                if u < v and frozenset((u, v)) not in met:
                    ax.plot(*zip(xy[u], xy[v]), color=ORANGE, lw=1.3, ls=(0, (2, 1.6)), zorder=2)
    for v in order:
        on = v in hl
        ax.scatter(*xy[v], s=34 if on else 14, color=ORANGE if on else MUTED, zorder=3,
                   edgecolors="white", linewidths=1.2)
    if labels:
        for v in hl:
            x, y = xy[v]
            ax.text(1.1 * x, 1.1 * y, labels[v], ha="left" if x > 0.05 else "right" if x < -0.05 else "center",
                    va="bottom" if y > 0 else "top", fontsize=7, color=INK)
    for p in range(4):                                     # pot arcs outside the ring
        a = np.pi / 2 - 2 * np.pi * np.linspace(9 * p - 0.3, 9 * p + 8.3, 40) / n
        ax.plot(1.32 * np.cos(a), 1.32 * np.sin(a), color=MUTED, lw=1.2, solid_capstyle="round")
        am = np.pi / 2 - 2 * np.pi * (9 * p + 4) / n
        ax.text(1.5 * np.cos(am), 1.5 * np.sin(am), f"Pot {p + 1}", ha="center", va="center",
                fontsize=7, color=INK2)
    ax.set_title(title, color=INK, fontsize=8)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")

POTC = ["#2a78d6", "#1baf7a", "#eb6834", "#b8337a"]      # pot colours, as in the design figure (fig_designs.py)


def _ring2(ax, n, edges, order, pot, groups, labels=None, title="", missing=None):
    """Styled ring: nodes coloured by pot, every match light grey, each highlighted group (set, colour) in bold with
    dark-outlined nodes. `missing` is a group whose non-meeting pairs are drawn dashed."""
    ang = {v: np.pi / 2 - 2 * np.pi * i / n for i, v in enumerate(order)}
    xy = {v: (np.cos(a), np.sin(a)) for v, a in ang.items()}
    inside = {}
    for g, col in groups:
        for v in g:
            inside[v] = col
    for u, v in edges:
        if not any(u in g and v in g for g, _ in groups):
            ax.plot(*zip(xy[u], xy[v]), color=EDGE, lw=0.55, zorder=1, solid_capstyle="round")
    for g, col in groups:
        for u, v in edges:
            if u in g and v in g:
                ax.plot(*zip(xy[u], xy[v]), color=col, lw=2.2, zorder=2, solid_capstyle="round")
    if missing is not None:
        met = {frozenset(e) for e in edges}
        for u in sorted(missing):
            for v in sorted(missing):
                if u < v and frozenset((u, v)) not in met:
                    ax.plot(*zip(xy[u], xy[v]), color=INK, lw=1.3, ls=(0, (2, 1.6)), zorder=2)
    for v in order:
        on = v in inside
        ax.scatter(*xy[v], s=62 if on else 30, color=POTC[pot[v]], zorder=3,
                   edgecolors=INK if on else "none", linewidths=1.4 if on else 0)
    if labels:
        for v in inside:
            x, y = xy[v]
            ax.text(1.12 * x, 1.12 * y, labels[v], ha="left" if x > 0.05 else "right" if x < -0.05 else "center",
                    va="bottom" if y > 0 else "top", fontsize=7, color=INK)
    ax.set_title(title, color=INK, fontsize=8)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def spread_group(e5, S, n=36):
    """Among the five-team groups at the maximum, the one whose positions are spread most evenly around the circle
    (largest smallest circular gap, then largest second-smallest gap, then first in order)."""
    best, key = None, None
    for i in np.nonzero(e5 == e5.max())[0]:
        g = sorted(int(v) for v in S[i])
        gaps = sorted((g[(k + 1) % 5] - g[k]) % n for k in range(5))
        if key is None or gaps > key:
            best, key = g, gaps
    return best


def fig_rings():
    """Figure 1 as two panel files (titles are LaTeX subcaptions) and a shared legend strip."""
    f, edges = fields.load_real("ucl-25-26")
    adj = clusters.adjacency(f.n, edges)
    e5 = clusters.internal_edges(adj, 5)
    S = clusters._subsets(f.n, 5)
    real = S[int(np.argmax(e5))].tolist()
    order = sorted(range(f.n), key=lambda v: (f.pot[v], v))
    labels = {v: f.names[v] for v in range(f.n)}
    ce = circulant((1, 8, 10, 17))
    cadj = clusters.adjacency(36, ce)
    ce5 = clusters.internal_edges(cadj, 5)
    cap = spread_group(ce5, S)
    corder = list(range(36))                                 # circulant layout: position i at angle 2*pi*i/36
    clabels = {v: f"{v}" for v in range(36)}
    cpot = [v % 4 for v in range(36)]
    figs = []
    for name, args in (("a", (f.n, edges, order, list(f.pot), [(set(real), INK)], labels, "", set(real))),
                       ("b", (36, ce, corder, cpot, [(set(cap), INK)], None, "", None))):
        fig = plt.figure(figsize=(4.2, 3.6))
        ax = fig.add_axes((0.17, 0.08, 0.66, 0.84))          # margins hold the club labels
        n, ed, od, pt, gr, lb, ti, ms = args
        _ring2(ax, n, ed, od, pt, gr, lb, ti, missing=ms)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        figs.append((name, fig))
    from matplotlib.transforms import Bbox
    import io
    DPI = 300
    boxes = []
    for _, fg in figs:                                       # ink bounding box of each panel, measured on a raster
        buf = io.BytesIO()
        fg.savefig(buf, format="rgba", dpi=DPI)
        W, H = (int(round(x * DPI)) for x in fg.get_size_inches())
        im = np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(H, W, 4)
        ink = np.nonzero((im[:, :, :3] < 250).any(axis=2))
        boxes.append((ink[1].min() / DPI, (H - ink[0].max()) / DPI, ink[1].max() / DPI, (H - ink[0].min()) / DPI))
    pad = 0.03
    union = Bbox([[min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad],
                  [max(b[2] for b in boxes) + pad, max(b[3] for b in boxes) + pad]])
    for name, fg in figs:                                    # one crop for both: same size, circles aligned
        fg.savefig(FIG / f"fig_rings_{name}.pdf", bbox_inches=union, pad_inches=0.0)
        plt.close(fg)
    fig = plt.figure(figsize=(3.0, 0.2))
    fig.legend([plt.Line2D([], [], marker="o", ls="", color=POTC[q], ms=5) for q in range(4)],
               [f"Pot {q + 1}" for q in range(4)], loc="center", ncol=4, frameon=False, fontsize=7,
               handletextpad=0.2, columnspacing=1.4)
    fig.savefig(FIG / "fig_rings_leg.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_rings_B():
    """Variant: the abstract's panel (a) (UCL 2026/27, the two densest disjoint six-team groups) beside the template."""
    f, edges = fields.load_real("ucl-26-27")
    adj = clusters.adjacency(f.n, edges)
    S6 = clusters._subsets(f.n, 6)
    e6 = clusters.internal_edges(adj, 6)
    i1 = int(np.argmax(e6))
    g1 = set(S6[i1].tolist())
    ok = np.array([not (set(s.tolist()) & g1) for s in S6])
    i2 = int(np.argmax(np.where(ok, e6, -1)))
    g2 = set(S6[i2].tolist())
    order = sorted(range(f.n), key=lambda v: (f.pot[v], v))
    labels = {v: f.names[v] for v in range(f.n)}
    ce = circulant((1, 4, 6, 17))
    cadj = clusters.adjacency(36, ce)
    S5 = clusters._subsets(36, 5)
    ce5 = clusters.internal_edges(cadj, 5)
    cap = S5[int(np.argmax(ce5))].tolist()
    corder = sorted(range(36), key=lambda v: (v % 4, v))
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.45))
    _ring2(axs[0], f.n, edges, order, list(f.pot), [(g1, "#b8337a"), (g2, "#2a78d6")], labels,
           f"UCL 2026/27 draw\ntwo six-team groups with {int(e6[i1])} and {int(e6[i2])} of 15 matches")
    _ring2(axs[1], 36, ce, corder, [v % 4 for v in range(36)], [(set(cap), INK)], {v: f"{v}" for v in range(36)},
           f"$C_{{36}}(1,4,6,17)$, residue pots\nevery five-team group: at most {int(ce5.max())} of 10 matches")
    fig.legend([plt.Line2D([], [], marker="o", ls="", color=POTC[q], ms=5) for q in range(4)],
               [f"Pot {q + 1}" for q in range(4)], loc="lower center", ncol=4, frameon=False, fontsize=7,
               handletextpad=0.2, columnspacing=1.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=0.1, rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig_rings_B.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)



def _existence_grid():
    """Spread, sorted and random placements (out/grid/existence.json): [no valid, forced, triangle-free] by a_max."""
    ex = json.loads((OUT / "grid" / "existence.json").read_text())
    by = defaultdict(dict)
    for r in ex:
        by[(tuple(map(tuple, r["profile"])), r["placement"], r["pseed"])][r["question"]] = r["status"]
    cnt = defaultdict(lambda: [0, 0, 0])
    for key, q in by.items():
        a = max(x for x, _ in key[0])
        cnt[a][0 if q["valid"] == "INFEASIBLE" else 1 if q["trifree"] == "INFEASIBLE" else 2] += 1
    return cnt


def fig_existence():
    """The existence set only (a grid of synthetic fields); the realistic set was dropped from the paper."""
    cnt = _existence_grid()
    cols = [MUTED, ORANGE, BLUE]
    names = ["no valid draw", "valid draw, none triangle-free", "triangle-free draw exists"]
    fig, ax = plt.subplots(figsize=(4.2, 2.05))
    A = sorted(cnt)
    data = np.array([cnt[a] for a in A], dtype=float)
    share = data / data.sum(1, keepdims=True)
    left = np.zeros(len(A))
    for c in (2, 1, 0):
        ax.barh(range(len(A)), share[:, c], left=left, color=cols[c], height=0.62,
                edgecolor="white", linewidth=1.0, label=names[c])
        left += share[:, c]
    for i, a in enumerate(A):
        ax.text(1.02, i, f"{int(data[i].sum())}", va="center", fontsize=7, color=INK2)
    ax.set_title(f"spread, sorted and random placements ({int(data.sum()):,} fields)", color=INK)
    ax.set_yticks(range(len(A)), [f"{a} clubs" for a in A])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_ylabel("largest association")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, handlelength=1, columnspacing=1.0,
               fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "fig_existence.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_exposure():
    """Exposure by association size: expected (5,7)-clusters containing a team, minus its pot mean (not in the paper
    since iter8; see the module docstring)."""
    s = json.loads((OUT / "analysis" / "exposure_summary.json").read_text())
    pooled = s["profiles_pooled_within_pot"]
    u = s["real"]["ucl-25-26"]["uefa"]
    real, rse = u["by_size_within_pot"], u["by_size_within_pot_se"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    xs = sorted(int(k) for k in pooled)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.errorbar([x - 0.08 for x in xs], [pooled[str(x)]["mean_resid"] for x in xs],
                yerr=[1.96 * pooled[str(x)]["se"] for x in xs], fmt="o-", color=BLUE, ms=4, lw=1.5, capsize=0,
                label="synthetic fields, pooled", markeredgecolor="white", markeredgewidth=1)
    rx = sorted(int(k) for k in real)
    ax.errorbar([x + 0.08 for x in rx], [real[str(x)] for x in rx], yerr=[1.96 * rse[str(x)] for x in rx],
                fmt="s-", color=ORANGE, ms=4, lw=1.5, capsize=0, label="UCL 2025/26 field",
                markeredgecolor="white", markeredgewidth=1)
    ax.set_xticks(xs)
    ax.set_xlabel("clubs from the team's association")
    ax.set_title("dense five-team groups containing the team", color=INK, fontsize=8)
    ax.set_ylabel("difference from pot average")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_exposure.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_penalty():
    """Joint-advancement penalty relative to no internal matches, with the range UEFA's draws produce
    (densest group of the six real UCL/UEL draws) and the most the template or the baseline allows.
    Two panel files of identical size (k = 5 and k = 6); the LaTeX figure gives each its own short caption."""
    m = json.loads((OUT / "implications" / "mechanism.json").read_text())
    rd = [r for r in json.loads((OUT / "analysis" / "real_draws.json").read_text()) if not r["draw"].startswith("uecl")]
    band = {"5": (min(r["max5"] for r in rd), max(r["max5"] for r in rd)),
            "6": (min(r["max6"] for r in rd), max(r["max6"] for r in rd))}
    fixes = {"5": 6, "6": 9}                                   # floor; Turan value t_6 (Prop. 2)
    for k in ("5", "6"):
        fig, ax = plt.subplots(figsize=(3.3, 2.35))
        rows = np.array(m["curves"][k])
        lo, hi = band[k]
        ax.axvspan(lo - 0.4, hi + 0.4, color=BAND, zorder=0, lw=0)
        ax.text((lo + hi) / 2, 1.075, "UEFA's\ndraws", ha="center", va="top", fontsize=6.5, color=INK2)
        ax.axvline(fixes[k], color=INK2, lw=0.8, zorder=1)
        ax.text(fixes[k] - 0.25, 1.075, "template,\nbaseline", ha="right", va="top", fontsize=6.5, color=INK2)
        for col, c in ((1, BLUE), (2, ORANGE)):
            ax.plot(rows[:, 0], rows[:, col] / rows[0, col], "o-", color=c, ms=3.5, lw=1.5,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        x_end = rows[-1, 0]
        ax.text(0.03, 0.04, f"100% = {100 * rows[0, 1]:.1f}%: P(all {k}) at $m=0$", ha="left", va="bottom",
                fontsize=6.5, color=INK2, transform=ax.transAxes)  # the blue curve's base, P(all k) at m = 0
        ax.text(x_end + 0.4, rows[-1, 1] / rows[0, 1], f"all {k}", color=INK, va="center", fontsize=7)
        ax.text(x_end + 0.4, rows[-1, 2] / rows[0, 2], f"$\\geq${int(k) - 1} of {k}", color=INK, va="center",
                fontsize=7)
        ax.set_xlim(-0.5, x_end + 3.4)
        ax.set_xticks(range(0, int(x_end) + 1, 2 if x_end <= 10 else 3))
        ax.set_ylim(0.38, 1.08)
        ax.set_xlabel("internal matches $m$")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_ylabel("P(reach the top 24),\nrelative to $m=0$")
        fig.subplots_adjust(left=0.25, right=0.98, bottom=0.2, top=0.97)
        fig.savefig(FIG / f"fig_penalty_{k}.pdf", pad_inches=0.0)
        plt.close(fig)


def tradeoff_data():
    """(Not in the paper.) For each of the 33 triangle-free candidates: five-sets at the floor and the number of realistic-placement
    fields it seats under the strict rules (out/census/design_select.json, profile fields)."""
    met = json.loads((OUT / "census" / "design_metrics.json").read_text())
    sel = json.loads((OUT / "census" / "design_select.json").read_text())
    seats = defaultdict(int)
    for r in sel:
        if r["field"][0] == "profile" and r["status"] == "FEASIBLE":
            seats[r["id"]] += 1
    return [{"id": d["id"], "circulant": d.get("circulant"), "at_cap5": d["at_cap5"], "seats": seats[d["id"]]}
            for d in met]


def fig_tradeoff():
    rows = tradeoff_data()
    sel = json.loads((OUT / "census" / "design_select.json").read_text())
    nfields = len({json.dumps(r["field"]) for r in sel if r["field"][0] == "profile"})
    ring = {r["id"] for r in sel if r["field"] == ["real", "ucl-25-26"] and r["status"] == "FEASIBLE"}
    nval = sum(r["valid"] == "INFEASIBLE" for r in json.loads((OUT / "checks" / "unseatable.json").read_text())["rows"])
    drawable = nfields - nval                                    # realistic fields with a valid draw
    named = {925: "$C_{36}(1,4,10,17)$", 977: "$H_{977}$", 663: "$C_{36}(1,4,6,17)$", 658: "$C_{36}(1,8,10,17)$"}
    offs = {925: (-6, 8, "right"), 977: (-6, -9, "right"), 663: (6, -9, "left"), 658: (-8, -2, "right")}
    fig, ax = plt.subplots(figsize=(3.4, 2.45))
    front, best = [], -1                                         # sparsest design seating at least x fields
    for r in sorted(rows, key=lambda r: (r["at_cap5"], -r["seats"])):
        if r["seats"] > best:
            front.append((r["seats"], r["at_cap5"]))
            best = r["seats"]
    fx, fy = zip(*([(0, front[0][1])] + front))
    ax.step(fx, fy, where="pre", color=MUTED, lw=1.0, zorder=1)
    for circ, mk, lab in ((True, "o", "circulant"), (False, "s", "non-circulant")):
        pts = [r for r in rows if bool(r["circulant"]) == circ]
        ax.scatter([r["seats"] for r in pts], [r["at_cap5"] for r in pts], marker=mk, s=22,
                   color=[BLUE if r["id"] in named else matplotlib.colors.to_rgba(MUTED, GREY_ALPHA) for r in pts],
                   edgecolors="white", linewidths=0.8, zorder=3, label=lab)
    rr = [r for r in rows if r["id"] in ring]                    # designs that seat the 2025/26 UCL field
    ax.scatter([r["seats"] for r in rr], [r["at_cap5"] for r in rr], marker="o", s=95, facecolors="none",
               edgecolors=INK, linewidths=0.9, zorder=4)
    for r in rows:
        if r["id"] in named:
            dx, dy, ha = offs[r["id"]]
            ax.annotate(named[r["id"]], (r["seats"], r["at_cap5"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=8, color=INK)
    ax.axvline(drawable, color=INK2, lw=0.8, zorder=1)
    ax.text(drawable - 6, 5600, f"all {drawable}", ha="right", va="top", fontsize=6.5, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(120, 6000)
    ax.set_yticks([200, 500, 1000, 2000, 5000], ["200", "500", "1,000", "2,000", "5,000"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(0, drawable + 25)
    ax.set_xlabel("drawable realistic fields it seats (strict rules)")
    ax.set_ylabel("five-team groups with\nsix matches (lower is sparser)")
    leg = ax.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.3)
    for h in leg.legend_handles:                                 # the same faded grey and white ring as the points
        h.set_facecolor(matplotlib.colors.to_rgba(MUTED, GREY_ALPHA))
        h.set_edgecolor("white")
        h.set_linewidth(0.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_tradeoff.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_whopays():
    """Cluster role adds nothing beyond schedule strength (Section whopays): for the teams of pots 3-4, a team's
    top-24 probability follows its own schedule (binned means over 4,000 heuristic draws,
    out/implications/team_curves.json from team_effects.py --curves).
    Orange: the draws in which the team is most often one of the two weakest members of (5,7)-clusters; blue:
    least often. Both lie on the schedule curve; the bottom panel shows where on it each group's draws fall."""
    d = json.loads((OUT / "implications" / "team_curves.json").read_text())
    bins = d["measures"][d["plotted"]]["bins"]
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(3.4, 2.75), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.1})
    ax.axhline(0, color=MUTED, lw=0.8)
    # marker shape as well as colour (circles blue, squares orange, as in fig_exposure), so the two series stay apart
    # in greyscale print
    groups = (("bottom", BLUE, "o-", "least often among two weakest"),
              ("top", ORANGE, "s-", "most often among two weakest"))       # the caption's wording
    for z, (key, col, fmt, lab) in enumerate(groups):            # orange (the role) drawn on top
        ax.plot([b[key]["x"] for b in bins], [100 * b[key]["y"] for b in bins], fmt, color=col, ms=4, lw=1.5,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3 + z, label=lab)
        n = np.array([b[key]["n"] for b in bins], dtype=float)
        axd.plot([b["all"]["x"] for b in bins], n / n.sum(), fmt, color=col, ms=3.2, lw=1.2,
                 markeredgecolor="white", markeredgewidth=0.6, zorder=3 + z)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="upper right", handlelength=1.6, borderaxespad=0.2)
    ax.set_ylim(-20, 22)
    ax.set_yticks([-15, -10, -5, 0, 5, 10, 15], ["$-15$ pp", "", "", "0", "", "", "+15 pp"])
    ax.set_ylabel("top-24 probability,\nvs team mean")
    axd.set_ylim(0, 0.18)
    axd.set_yticks([0, 0.15])
    axd.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axd.set_ylabel("share of\ndraws")
    axd.set_xlabel("schedule difficulty (expected points\nbelow the team's average)")
    fig.align_ylabels([ax, axd])
    fig.savefig(FIG / "fig_whopays.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_cap3():
    """What a country cap of three costs in the fixed design (Section deploy): for each Champions League field, the
    number of teams that face three clubs of one association in each ceremony draw on C36(1,4,10,17)
    (out/deploy/ceremony.json, deploy.py ceremony; 1,000 draws per field), against the fewest possible for that
    field (out/checks/cap3min.json, CP-SAT, proven optimal). One series per panel, so no legend; the reference line
    and the numbers are labelled directly in ink."""
    cer = json.loads((OUT / "deploy" / "ceremony.json").read_text())
    c3m = json.loads((OUT / "checks" / "cap3min.json").read_text())
    ucl = sorted(f for f, r in cer["fields"].items() if r["cap"] == 3)
    fig, axs = plt.subplots(len(ucl), 1, figsize=(3.4, 2.45), sharex=True, sharey=True,
                            gridspec_kw={"hspace": 0.18})
    for i, (ax, f) in enumerate(zip(axs, ucl)):
        d = cer["fields"][f]["teams_facing_three"]
        xs = np.array(sorted(int(k) for k in d["hist"]))
        ys = np.array([d["hist"][str(x)] for x in xs]) / d["n"]
        assert ys.max() < 0.25                                      # the labels sit above the tallest bar
        ax.bar(xs, ys, width=0.78, color=BLUE, linewidth=0, zorder=2)
        lo = c3m[f"C36(1,4,10,17)|{f}"]["teams"]
        assert c3m[f"C36(1,4,10,17)|{f}"]["status"] == "OPTIMAL" and lo <= xs.min()
        ax.plot([lo, lo], [0, 0.31], color=INK2, lw=0.9, zorder=3, solid_capstyle="butt")
        lab = "fewest possible: " if i == 0 else ""
        ax.text(lo + 0.35, 0.275, f"{lab}{lo}", ha="left", va="center", fontsize=6.5, color=INK2)
        _, y1, y2 = f.split("-")
        ax.text(21.3, 0.275, f"20{y1}/{y2}, mean {d['mean']:.1f}", ha="right", va="center", fontsize=7, color=INK)
        ax.grid(axis="x", visible=False)
        ax.set_yticks([0, 0.1, 0.2])
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylim(0, 0.31)
    axs[0].set_xlim(-0.5, 21.5)
    axs[-1].set_xticks([0, 5, 10, 15, 20])
    axs[-1].set_xlabel("teams facing three clubs of one association")
    axs[len(ucl) // 2].set_ylabel("share of draws")
    fig.savefig(FIG / "fig_cap3.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


REGIMES = (("uefa", "UEFA's procedure", ORANGE), ("capped", "capped draw", BLUE), ("design", "fixed design", AQUA))


def tail_data():
    """The three profiles of Figure tail (Section compare), for the 2025/26 Champions League field: for each regime the
    number of draws, the histogram of the densest five-team group over the draws, the mean number of five-team groups
    with m = 0..10 internal matches per draw, and the range over draws of a five-team group's mean internal matches.
      uefa    UEFA's procedure, 20,000 draws, and
      capped  the capped draw (UEFA's procedure with the triangle ban), 5,000 draws: out/analysis/tail.json, which
              analyze_exposure.py --tail writes from the per-draw hist5 arrays of out/exposure (the Monte Carlo
              archive is not needed here);
      design  the symmetric template C36(1,8,10,17), the design that seats all three Champions League fields under
              today's country cap: every seating has the same profile, computed here from the design."""
    t = json.loads((OUT / "analysis" / "tail.json").read_text())
    out = {k: {"draws": v["draws"], "D5_hist": {int(m): c for m, c in v["D5_hist"].items()},
               "profile": np.array(v["mean_groups_by_m"], dtype=float), "mean_internal": v["mean_internal_range"]}
           for k, v in t.items()}
    hd = np.bincount(clusters.internal_edges(clusters.adjacency(36, circulant((1, 8, 10, 17))), 5), minlength=11)
    d5 = int(np.nonzero(hd)[0].max())
    mi = float((hd * np.arange(len(hd))).sum() / hd.sum())
    out["design"] = {"draws": 1, "D5_hist": {d5: 1}, "profile": hd.astype(float),
                     "mean_internal": [mi, mi]}
    return out


def fig_tail():
    """The fixes cut the tail, not the average (Section compare). Left: the densest five-team group of each draw
    (share of draws). Right: the mean number of five-team groups with m internal matches per draw (log scale): the
    three profiles agree in the bulk and differ above the floor, where the fixes have no group at all."""
    data = tail_data()
    real = next(r["max5"] for r in json.loads((OUT / "analysis" / "real_draws.json").read_text())
                if r["draw"] == "ucl-25-26")                    # the real 2025/26 UCL draw
    n = {k: v["draws"] for k, v in data.items()}
    lab = {"uefa": f"UEFA's procedure ({n['uefa']:,} draws)", "capped": f"capped draw ({n['capped']:,} draws)",
           "design": "symmetric template (any seating)"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.45), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.4})
    # left: share of draws by the densest five-team group; the fixes side by side at the floor, UEFA's bars centred
    for a in (ax, bx):
        a.axvspan(6.5, 11, color=BAND, lw=0, zorder=0)
    xs = np.arange(6, 11)
    off = {"uefa": 0.0, "capped": -0.19, "design": 0.19}
    for key, _, col in REGIMES:
        sh = np.array([data[key]["D5_hist"].get(int(x), 0) / n[key] for x in xs])
        keep = sh > 0
        ax.bar(xs[keep] + off[key], sh[keep], width=0.36 if key != "uefa" else 0.62, color=col, linewidth=0,
               zorder=2, label=lab[key])
        for x, s in zip(xs[keep], sh[keep]):
            if s > 0.3 and key != "design":                     # label the large bars only; one label for the
                ax.text(x if key == "capped" else x + off[key], s + 0.025, f"{100 * s:.0f}%", ha="center",
                        va="bottom", fontsize=6.5, color=INK2)  # two fixes, both at 100%
    sreal = data["uefa"]["D5_hist"][real] / n["uefa"]
    ax.annotate("real 2025/26\ndraw", (real + 0.08, sreal + 0.1), xytext=(real + 0.95, 0.83), ha="center",
                va="center",
                fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=0, shrinkB=1))
    ax.text(6.62, 1.105, "dense: 7 or more", ha="left", va="top", fontsize=6.5, color=INK2)
    ax.set_xlim(5.45, 10.55)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(xs)
    ax.set_yticks([0, 0.5, 1])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("internal matches of the densest five-team group")
    ax.set_ylabel("share of draws")
    ax.set_title("The densest group in each draw", color=INK)
    # right: the whole profile, mean per draw, log scale; zeros (the fixes above six) are not drawn
    m = np.arange(11)
    for key, _, col in REGIMES:
        mean = data[key]["profile"]
        keep = mean > 0
        bx.plot(m[keep], mean[keep], "o-", color=col, ms=3.4, lw=1.5, markeredgecolor="white",
                markeredgewidth=0.7, zorder=3 if key == "uefa" else 4)
    mu = [x for v in data.values() for x in v["mean_internal"]]   # range over the draws of each regime
    assert max(mu) - min(mu) < 1e-9                              # the same mean in every draw (Section penalty)
    bx.text(0.3, 0.035, f"average group: {mu[0]:.2f} matches\nin every draw of all three",
            ha="left", va="bottom", fontsize=6.5, color=INK2)
    bx.text(6.62, 1.6e5, "dense", ha="left", va="top", fontsize=6.5, color=INK2)
    bx.set_yscale("log")
    bx.set_ylim(0.01, 3e5)
    bx.set_yticks([0.01, 1, 100, 1e4], ["0.01", "1", "100", "10,000"])
    bx.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    bx.set_xlim(-0.4, 10.4)
    bx.set_xticks(range(0, 11, 2))
    bx.set_xlabel("internal matches $m$")
    bx.set_ylabel("five-team groups\nper draw")
    bx.set_title("All 376,992 five-team groups, by density", color=INK)
    h, lb = ax.get_legend_handles_labels()
    fig.legend(h, lb, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, handlelength=1, columnspacing=1.4)
    fig.subplots_adjust(bottom=0.3)
    fig.savefig(FIG / "fig_tail.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_group():
    """The densest real group against groups of the same strength (Section realgroups): the chance that all five
    reach the top 24 (model (b), out/implications/g2.json) for the nine-match group of 2025/26, the 200 groups closest
    to it member by member with five or six internal matches (the most either fix allows) and the 200 closest with at
    most two; the group's bar carries its 95% Monte Carlo interval, and the brackets give its shortfall against each
    control set with the 95% bootstrap interval (out/implications/g2_boot.json, resampling seasons and controls)."""
    g = json.loads((OUT / "implications" / "g2.json").read_text())
    G = g["clusters"]["G2"]
    bt = json.loads((OUT / "implications" / "g2_boot.json").read_text())
    assert bt["group"] == G["teams"] and G["internal"] == 9
    lab = {x["id"]: x["label"] for x in json.loads((ROOT / "data" / "draws" / "ucl-25-26.json").read_text())["nodes"]}
    p = G["joint_top24"]
    se = np.sqrt(p * (1 - p) / g["sims"])
    rows = [(f"{G['matched_internal'][0]}\N{EN DASH}{G['matched_internal'][1]}", "same strength,", G["matched_mean"],
             BLUE),
            (f"{G['matched56_internal'][0]}\N{EN DASH}{G['matched56_internal'][1]}", "same strength,",
             G["matched56_mean"], BLUE),
            (f"{G['internal']}", "these five,", p, ORANGE)]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for i, (_, _, v, col) in enumerate(rows):
        ax.bar(i, 100 * v, width=0.5, color=col, linewidth=0, zorder=2)
        top = 100 * v + (196 * se if i == 2 else 0)                 # the label clears the interval
        ax.text(i, top + 0.07, f"{100 * v:.2f}%", ha="center", va="bottom", fontsize=7, color=INK)
    ax.errorbar(2, 100 * p, yerr=196 * se, color=INK, lw=0.9, capsize=0, zorder=3)
    for i, key, y in ((0, "sparse", 3.3), (1, "c56", 2.5)):        # the group's shortfall against each set
        r = bt[key]
        ax.plot([i, i, 2, 2], [y - 0.08, y, y, y - 0.08], color=INK2, lw=0.7, zorder=1)
        ax.text((i + 2) / 2, y + 0.04, f"$-${100 * r['reduction']:.0f}% ({100 * r['lo']:.0f}\N{EN DASH}"
                f"{100 * r['hi']:.0f}%)", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(range(3), [f"{who}\n{m} matches" for m, who, _, _ in rows])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 3.8)
    ax.set_yticks([0, 1, 2, 3], ["0", "1%", "2%", "3%"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("chance that all five\nreach the top 24")
    ax.set_title(", ".join(lab[t] for t in G["teams"][:-1]) + f" and {lab[G['teams'][-1]]}", color=INK, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_group.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["rings", "existence", "exposure", "penalty", "whopays", "tail", "group"]
    for w in which:
        globals()[f"fig_{w}"]()
        print("wrote", FIG / f"fig_{w}.pdf")
