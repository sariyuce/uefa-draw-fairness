"""Figure: the two designs that between them seat almost every maximal table, nodes coloured by pot.
(a) C36(1,2,3,4) on a ring grouped by pot arcs, as in fig_rings; (b) census graph 6586 as three rings of 12
(rotation by 30 degrees is an automorphism); pots of 6586 = position in its ring mod 4, so a 120-degree turn keeps
every pot and a 90-degree turn cycles the pots. Matches in light grey, no highlighted groups.
  python3 code/fig_designs.py      ->  paper/figures/fig_designs.pdf  (+ out/seat_all/fig_designs.png)
Pot split of each design: every team meets exactly two teams of each pot (C36(1,2,3,4): residues mod 4;
census 6586: position in the ring mod 4)."""
import json, sys, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from ortools.sat.python import cp_model
import make_figures as mf
from core import clusters
from census_screen import graph6_edges

POT = ["#2a78d6", "#1baf7a", "#eb6834", "#b8337a"]      # validated set (dataviz validator: all checks pass; aqua has low contrast on white, so pots are also labelled)
screen = {r["id"]: r for r in json.load(open(mf.OUT / "census/screen.json"))}


def pot_split(n, edges):
    nb = [[] for _ in range(n)]
    for u, v in edges: nb[u].append(v); nb[v].append(u)
    m = cp_model.CpModel()
    x = [[m.NewBoolVar("") for _ in range(4)] for _ in range(n)]
    for v in range(n):
        m.AddExactlyOne(x[v])
        for q in range(4): m.Add(sum(x[u][q] for u in nb[v]) == 2)
    for q in range(4): m.Add(sum(x[v][q] for v in range(n)) == 9)
    m.Add(x[0][0] == 1)
    s = cp_model.CpSolver(); s.parameters.num_search_workers = 8; s.parameters.random_seed = 0
    assert s.Solve(m) in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    return [next(q for q in range(4) if s.Value(x[v][q])) for v in range(n)]


def densest(n, edges):
    adj = clusters.adjacency(n, edges)
    e5 = clusters.internal_edges(adj, 5)
    S = clusters._subsets(n, 5)
    return S[int(np.argmax(e5))].tolist(), int(e5.max())


def draw(ax, xy, edges, pot, hl, title, label_hl=True, ms=34, pot_arcs=False, lab_scale=1.12):
    groups = [set(g) for g in hl] if hl and isinstance(hl[0], (list, tuple, set)) else [set(hl)]
    hl = set().union(*groups)
    inside = lambda u, v: any(u in g and v in g for g in groups)
    for u, v in edges:
        if not inside(u, v):                      # each match: the half next to a team takes the OTHER team's pot colour
            (x1, y1), (x2, y2) = xy[u], xy[v]; mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.plot([x1, mx], [y1, my], color=POT[pot[v]], lw=1.1, alpha=0.7, zorder=1, solid_capstyle="butt")
            ax.plot([mx, x2], [my, y2], color=POT[pot[u]], lw=1.1, alpha=0.7, zorder=1, solid_capstyle="butt")
    for u, v in edges:
        if inside(u, v):
            ax.plot(*zip(xy[u], xy[v]), color=mf.ORANGE, lw=2, zorder=2, solid_capstyle="round")
    for v in xy:
        on = v in hl
        ax.scatter(*xy[v], s=ms if on else ms, color=POT[pot[v]], zorder=3,
                   edgecolors=mf.ORANGE if on else "none", linewidths=1.6 if on else 0)
    if label_hl:
        for v in hl:
            x, y = xy[v]; r = math.hypot(x, y) or 1
            ax.text(x + 0.12 * x / r, y + 0.12 * y / r, str(v), ha="left" if x > 0.05 else "right" if x < -0.05 else "center",
                    va="bottom" if y > 0 else "top", fontsize=6.5, color=mf.INK)
    if pot_arcs:
        for p in range(4):
            a = np.pi / 2 - 2 * np.pi * np.linspace(9 * p - 0.3, 9 * p + 8.3, 40) / 36
            ax.plot(1.32 * np.cos(a), 1.32 * np.sin(a), color=POT[p], lw=1.6, solid_capstyle="round")
            am = np.pi / 2 - 2 * np.pi * (9 * p + 4) / 36
            ax.text(1.52 * np.cos(am), 1.52 * np.sin(am), f"Pot {p + 1}", ha="center", va="center", fontsize=7, color=mf.INK2)
    ax.set_title(title, color=mf.INK, fontsize=7.5)
    ax.set_aspect("equal"); ax.axis("off")


def ring_by_pot(order):
    return {v: (math.cos(a), math.sin(a)) for v, a in ((v, np.pi / 2 - 2 * np.pi * i / 36) for i, v in enumerate(order))}


RAD = [0.25, 0.75, 1.25]          # equally spaced rings: the middle ring exactly halfway


def three_rings(G):
    def cycles(p):
        seen, cs = set(), []
        for v in range(36):
            if v in seen: continue
            c = [v]; seen.add(v); w = p[v]
            while w != v: c.append(w); seen.add(w); w = p[w]
            cs.append(c)
        return cs
    rot = next(p for p in (tuple(m[v] for v in range(36)) for m in GraphMatcher(G, G).isomorphisms_iter())
               if sorted(len(c) for c in cycles(p)) == [12, 12, 12])
    rings = cycles(rot)
    ring_of = {v: r for r, c in enumerate(rings) for v in c}; idx = {v: j for c in rings for j, v in enumerate(c)}
    best = None
    for o1 in range(24):                                       # offsets of rings 2 and 3 (units of 15 degrees)
        for o2 in range(24):
            off = [0, o1 * math.pi / 12, o2 * math.pi / 12]; L = 0
            for u, v in G.edges():
                a = 2 * math.pi * idx[u] / 12 + off[ring_of[u]]; b = 2 * math.pi * idx[v] / 12 + off[ring_of[v]]
                ru, rv = RAD[ring_of[u]], RAD[ring_of[v]]
                L += math.hypot(ru * math.cos(a) - rv * math.cos(b), ru * math.sin(a) - rv * math.sin(b))
            if best is None or L < best[0]: best = (L, off)
    off = [0.0, 0.0, 0.0]; R = RAD       # no ring offsets: the same position (hence the same pot) lies on one line to the centre
    pos = {v: (R[ring_of[v]] * math.cos(2 * math.pi * idx[v] / 12 + off[ring_of[v]] + math.pi / 2),
               R[ring_of[v]] * math.sin(2 * math.pi * idx[v] / 12 + off[ring_of[v]] + math.pi / 2)) for v in range(36)}
    return pos, rot, rings


def main():
    ce = mf.circulant((1, 2, 3, 4)); pot_c = [v % 4 for v in range(36)]
    n, e6 = graph6_edges(screen[6586]["g6"]); e6 = [(min(u, v), max(u, v)) for u, v in e6]
    G6 = nx.Graph(e6)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.6))
    # team v = 3j + r sits on ring r (radius RAD[r]) at position p = j - r (30 degrees each): shifting every team by 3
    # is a 30-degree rotation, and pot = v mod 4 = -p mod 4 is the same on all three rings at one angle
    pos_c = {v: (RAD[v % 3] * math.cos(np.pi / 2 - 2 * np.pi * (v // 3 - v % 3) / 12), RAD[v % 3] * math.sin(np.pi / 2 - 2 * np.pi * (v // 3 - v % 3) / 12)) for v in range(36)}
    draw(axs[0], pos_c, ce, pot_c, [], "(a) $C_{36}(1,2,3,4)$: team $v$ plays\n$v\\pm1,\\dots,v\\pm4$; pot = $v$ mod 4", label_hl=False, pot_arcs=False, ms=62)
    axs[0].set_xlim(-1.4, 1.4); axs[0].set_ylim(-1.4, 1.4)
    pos6, rot, rings = three_rings(G6)
    idx = {v: j for c in rings for j, v in enumerate(c)}
    pot_6 = [idx[v] % 4 for v in range(36)]      # symmetric split: pot = position in the ring mod 4 (valid, see check below)
    assert all(sorted(pot_6[u] for u in G6[v]).count(q) == 2 for v in range(36) for q in range(4))
    draw(axs[1], pos6, e6, pot_6, [], "(b) census graph 6586:\nthree rings of 12, 12-fold rotation", label_hl=False, ms=62)
    axs[1].set_xlim(-1.4, 1.4); axs[1].set_ylim(-1.4, 1.4)
    for q in range(4): axs[1].scatter([], [], s=30, color=POT[q], label=f"Pot {q + 1}")
    fig.tight_layout(w_pad=0.5, rect=(0, 0.07, 1, 1))
    fig.legend(*axs[1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7.5, handletextpad=0.2, columnspacing=1.2)
    out = mf.FIG / "fig_designs.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(mf.OUT / "seat_all/fig_designs.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    main()
