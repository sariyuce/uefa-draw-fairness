"""Figure for Section 5.2: four Cayley designs side by side, nodes coloured by pot, matches in light grey.
(a) C36(1,4,10,17): a circulant without triangles; (b) C36(1,2,3,4): a circulant with triangles;
(c) H977: not a circulant, no triangles; (d) H6586: not a circulant, with triangles.
Circulants: positions 0..35 on a circle, pots = position mod 4. H977: the ring layout of the design finder
(web/data/designs-ucl-all.json), pot split from CP-SAT. H6586: three rings of 12 (fig_designs.py), pot = place in ring mod 4.
  python3 code/fig_designs4.py   ->  paper/figures/fig_designs4.pdf"""
import json, sys, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import make_figures as mf
import fig_designs as fd
from census_screen import graph6_edges

POT = fd.POT


def draw(ax, xy, edges, pot, title):
    for u, v in edges:
        ax.plot(*zip(xy[u], xy[v]), color=mf.EDGE, lw=0.45, zorder=1, solid_capstyle="round")
    for v in xy:
        ax.scatter(*xy[v], s=26, color=POT[pot[v]], zorder=3, edgecolors="none")
    ax.set_title(title, color=mf.INK, fontsize=7.5)
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.axis("off")


def ring(n=36):
    return {v: (math.cos(np.pi / 2 - 2 * np.pi * v / n), math.sin(np.pi / 2 - 2 * np.pi * v / n)) for v in range(n)}


def main():
    designs = {x["id"]: x for x in json.load(open(mf.ROOT / "web/data/designs-ucl-all.json"))}
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.0))
    pot_res = [v % 4 for v in range(36)]
    draw(axs[0], ring(), mf.circulant((1, 4, 10, 17)), pot_res, "$C_{36}(1,4,10,17)$\ncirculant, no triangles")
    draw(axs[1], ring(), mf.circulant((1, 2, 3, 4)), pot_res, "$C_{36}(1,2,3,4)$\ncirculant, with triangles")
    d977 = designs["census-977"]; e = d977["edges"]; e977 = list(zip(e[0::2], e[1::2]))
    pos977 = {v: tuple(d977["pos"][v]) for v in range(36)}
    s = max(math.hypot(*p) for p in pos977.values()); pos977 = {v: (p[0] / s, p[1] / s) for v, p in pos977.items()}
    draw(axs[2], pos977, e977, fd.pot_split(36, e977), "$H_{977}$\nnot a circulant, no triangles")
    n, e6 = graph6_edges(fd.screen[6586]["g6"]); e6 = [(min(u, v), max(u, v)) for u, v in e6]
    G6 = nx.Graph(e6); pos6, rot, rings = fd.three_rings(G6)
    idx = {v: j for c in rings for j, v in enumerate(c)}
    s = max(math.hypot(*p) for p in pos6.values()); pos6 = {v: (p[0] / s, p[1] / s) for v, p in pos6.items()}
    draw(axs[3], pos6, e6, [idx[v] % 4 for v in range(36)], "$H_{6586}$\nnot a circulant, with triangles")
    for q in range(4): axs[3].scatter([], [], s=24, color=POT[q], label=f"Pot {q + 1}")
    fig.tight_layout(w_pad=0.2, rect=(0, 0.07, 1, 1))
    fig.legend(*axs[3].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.2)
    fig.savefig(mf.FIG / "fig_designs4.pdf", bbox_inches="tight", pad_inches=0.02)
    print("wrote", mf.FIG / "fig_designs4.pdf")


if __name__ == "__main__":
    main()
