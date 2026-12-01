"""Ring layouts for the symmetric designs of the design finder: 3 rings of 12 positions when the design has an automorphism
with three cycles of length 12 (rotating a ring by one step is then a symmetry of the picture), otherwise the best equal-cycle
alternative (2 rings of 18, 4 of 9, 6 of 6, 9 of 4); None if the search finds no automorphism with equal cycles.

  python3 code/design_rings.py --procs 88   ->  out/census/design_rings.json
For each of the 443 pot-legal census designs (web/data/designs-ucl-all.json): the rings (cycles of the automorphism), the angular
offsets of the rings (chosen to minimise the total edge length) and the layout coordinates (equally spaced radii).
The automorphisms come from networkx's VF2, capped at --steps per design; a design whose search stops at the cap without
the preferred structure keeps the best structure found."""
import argparse, itertools, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import networkx as nx
import numpy as np
from networkx.algorithms.isomorphism import GraphMatcher

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREFER = [3, 2, 4, 6, 9]                      # number of rings, most preferred first


def cycles(p):
    seen, cs = set(), []
    for v in range(36):
        if v in seen:
            continue
        c = [v]; seen.add(v); w = p[v]
        while w != v:
            c.append(w); seen.add(w); w = p[w]
        cs.append(c)
    return cs


def positions(edges, rings, L):
    """Offsets by coordinate descent (ring 0 fixed), then coordinates on equally spaced radii."""
    k = len(rings)
    idx = {v: j for c in rings for j, v in enumerate(c)}
    ring_of = {v: r for r, c in enumerate(rings) for v in c}
    rad = [1.0] if k == 1 else [0.32 + 0.68 * r / (k - 1) for r in range(k)]
    E = np.array(edges)
    ang0 = np.array([2 * math.pi * idx[v] / L for v in range(36)])
    rr = np.array([rad[ring_of[v]] for v in range(36)])
    rof = np.array([ring_of[v] for v in range(36)])

    def cost(off):
        a = ang0 + np.array(off)[rof]
        x, y = rr * np.cos(a), rr * np.sin(a)
        return float(np.hypot(x[E[:, 0]] - x[E[:, 1]], y[E[:, 0]] - y[E[:, 1]]).sum())
    off = [0.0] * k
    for _ in range(3):
        for r in range(1, k):
            best = min(range(2 * L), key=lambda s: cost(off[:r] + [s * math.pi / L] + off[r + 1:]))
            off[r] = best * math.pi / L
    a = ang0 + np.array(off)[rof] + math.pi / 2
    return off, np.round(np.c_[rr * np.cos(a), -rr * np.sin(a)], 3).tolist()


def job(args):
    d, steps = args
    e = d["edges"]
    edges = list(zip(e[0::2], e[1::2]))
    G = nx.Graph(edges)
    found = {}
    n = 0
    for m in itertools.islice(GraphMatcher(G, G).isomorphisms_iter(), steps):
        n += 1
        cs = cycles([m[v] for v in range(36)])
        L = len(cs[0])
        if all(len(c) == L for c in cs) and 1 < L < 36 and len(cs) in PREFER and len(cs) not in found:
            found[len(cs)] = cs
            if len(cs) == PREFER[0]:
                break
    for k in PREFER:
        if k in found:
            rings = found[k]; L = 36 // k
            off, pos = positions(edges, rings, L)
            return d["id"], {"k": k, "L": L, "rings": rings, "off": off, "pos": pos, "steps": n}
    return d["id"], {"k": None, "steps": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    des = json.loads((ROOT / "web/data/designs-ucl-all.json").read_text())
    if a.limit:
        des = des[:a.limit]
    t0 = time.time()
    with Pool(a.procs) as P:
        res = dict(P.imap_unordered(job, [(d, a.steps) for d in des], chunksize=1))
    (ROOT / "out/census").mkdir(parents=True, exist_ok=True)
    (ROOT / "out/census/design_rings.json").write_text(json.dumps(res))
    from collections import Counter
    print(len(res), "designs in", round(time.time() - t0), "s; ring structures:", dict(Counter(r["k"] for r in res.values())), flush=True)


if __name__ == "__main__":
    main()
