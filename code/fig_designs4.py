"""Figure for Section 5.2: four Cayley designs side by side, nodes coloured by pot, matches in light grey.
(a) C36(1,4,6,17): a circulant without triangles, on a clock; (b) C36(1,2,3,4): a circulant with triangles, in three rings of 12;
(c) H977: not a circulant, no triangles; (d) H6586: not a circulant, with triangles.
Each panel is its own file of identical size (the LaTeX figure gives each a subcaption), plus a legend strip.
(a) positions 0..35 on a circle, pots = position mod 4. (b) team v on ring v mod 3, a turn by 30 degrees shifts every team by
three; pots = v mod 4. (c) the ring layout of the design finder (web/data/designs-ucl-all.json), pot split from CP-SAT.
(d) three rings of 12 (fig_designs.py), pot = place in ring mod 4.
  python3 code/fig_designs4.py   ->  paper/figures/fig_designs4_{a,b,c,d,leg}.pdf"""
import json, sys, math, io
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.transforms import Bbox
import make_figures as mf
import fig_designs as fd
from census_screen import graph6_edges

POT = fd.POT


def panel(edges, xy, pot):
    fig = plt.figure(figsize=(1.9, 1.9))
    ax = fig.add_axes((0, 0, 1, 1))
    for u, v in edges:
        ax.plot(*zip(xy[u], xy[v]), color=mf.EDGE, lw=0.45, zorder=1, solid_capstyle="round")
    for v in xy:
        ax.scatter(*xy[v], s=22, color=POT[pot[v]], zorder=3, edgecolors="none")
    ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12); ax.set_aspect("equal"); ax.axis("off")
    return fig


def ring(n=36):
    return {v: (math.cos(np.pi / 2 - 2 * np.pi * v / n), math.sin(np.pi / 2 - 2 * np.pi * v / n)) for v in range(n)}


def normalise(pos):
    s = max(math.hypot(*p) for p in pos.values()); return {v: (p[0] / s, p[1] / s) for v, p in pos.items()}


def main():
    designs = {x["id"]: x for x in json.load(open(mf.ROOT / "web/data/designs-ucl-all.json"))}
    pot_res = [v % 4 for v in range(36)]
    figs = []
    figs.append(("a", panel(mf.circulant((1, 4, 6, 17)), ring(), pot_res)))
    RAD = fd.RAD
    pos_b = normalise({v: (RAD[v % 3] * math.cos(np.pi / 2 - 2 * np.pi * (v // 3 - v % 3) / 12),
                           RAD[v % 3] * math.sin(np.pi / 2 - 2 * np.pi * (v // 3 - v % 3) / 12)) for v in range(36)})
    figs.append(("b", panel(mf.circulant((1, 2, 3, 4)), pos_b, pot_res)))
    d977 = designs["census-977"]; e = d977["edges"]; e977 = list(zip(e[0::2], e[1::2]))
    pos977 = normalise({v: tuple(d977["pos"][v]) for v in range(36)})
    figs.append(("c", panel(e977, pos977, fd.pot_split(36, e977))))
    n, e6 = graph6_edges(fd.screen[6586]["g6"]); e6 = [(min(u, v), max(u, v)) for u, v in e6]
    G6 = nx.Graph(e6); pos6, rot, rings = fd.three_rings(G6)
    idx = {v: j for c in rings for j, v in enumerate(c)}
    figs.append(("d", panel(e6, normalise(pos6), [idx[v] % 4 for v in range(36)])))
    DPI = 300; boxes = []
    for _, fg in figs:                                       # ink box of every panel, one union crop for all four
        buf = io.BytesIO(); fg.savefig(buf, format="rgba", dpi=DPI)
        W, H = (int(round(x * DPI)) for x in fg.get_size_inches())
        im = np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(H, W, 4)
        ink = np.nonzero((im[:, :, :3] < 250).any(axis=2))
        boxes.append((ink[1].min() / DPI, (H - ink[0].max()) / DPI, ink[1].max() / DPI, (H - ink[0].min()) / DPI))
    pad = 0.02
    union = Bbox([[min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad], [max(b[2] for b in boxes) + pad, max(b[3] for b in boxes) + pad]])
    for name, fg in figs:
        fg.savefig(mf.FIG / f"fig_designs4_{name}.pdf", bbox_inches=union, pad_inches=0.0); plt.close(fg)
    fig = plt.figure(figsize=(3.0, 0.2))
    fig.legend([plt.Line2D([], [], marker="o", ls="", color=POT[q], ms=5) for q in range(4)], [f"Pot {q + 1}" for q in range(4)],
               loc="center", ncol=4, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.4)
    fig.savefig(mf.FIG / "fig_designs4_leg.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
    print("wrote", mf.FIG / "fig_designs4_[a-d,leg].pdf")


if __name__ == "__main__":
    main()
