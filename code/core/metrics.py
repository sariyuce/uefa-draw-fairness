"""Local-sparsity metrics for a vertex-transitive match graph (the four lenses of the
earlier draft, recomputed from scratch).

  at_cap5      5-sets with exactly 6 internal matches (the floor)
  cycles       induced k-cycles through one vertex, k = 4..10
  cyc_uniform  sum of cycles[k], k = 4..10
  cyc_weighted sum with weights 7, 6, ..., 1 for k = 4, ..., 10
  mutual_sd    st. dev. of |N(u) & N(v)| over non-adjacent pairs; mutual_max its maximum
  bicliques    number of complete bipartite K_{a,b}, 2 <= a <= b, by (a, b), and their total
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np

from . import clusters


def induced_cycles_through(nb, v0: int, kmax: int = 10) -> dict:
    """Induced cycles of each length 4..kmax through v0 (graph given as neighbour sets)."""
    counts = {k: 0 for k in range(4, kmax + 1)}
    path = [v0]
    banned = {}                       # vertex -> number of interior path vertices adjacent to it

    def extend(u, length):
        for w in nb[u]:
            if w == v0 or w in onpath or banned.get(w, 0):
                continue
            # w is adjacent to u only among path[1:]; is it adjacent to v0?
            if length >= 2 and w in nb[v0]:      # path is v0 + `length` vertices; w closes it
                counts[length + 2] += 1
                continue                         # cannot be extended further and stay induced
            if length + 2 >= kmax:
                continue
            onpath.add(w)
            for z in nb[u]:
                banned[z] = banned.get(z, 0) + 1
            extend(w, length + 1)
            for z in nb[u]:
                banned[z] -= 1
            onpath.discard(w)

    onpath = {v0}
    for u in nb[v0]:
        onpath.add(u)
        extend(u, 1)
        onpath.discard(u)
    return {k: c // 2 for k, c in counts.items()}      # each cycle found in both directions


def bicliques(nb, n: int) -> dict:
    """Count K_{a,b} subgraphs, 2 <= a <= b (sides need not be independent)."""
    seen = set()
    out = {}
    for w in range(n):
        ns = sorted(nb[w])
        for a in range(2, len(ns) + 1):
            for A in combinations(ns, a):
                if A in seen:
                    continue
                seen.add(A)
                common = set.intersection(*(nb[x] for x in A)) - set(A)
                c = len(common)
                for b in range(a, c + 1):
                    k = comb(c, b)
                    out[(a, b)] = out.get((a, b), 0) + (k if a != b else k)
    for (a, b) in list(out):
        if a == b:
            out[(a, b)] //= 2                   # each K_{a,a} counted from both sides
    return out


def all_metrics(n: int, edges) -> dict:
    adj = clusters.adjacency(n, edges)
    nb = [set(np.nonzero(adj[v])[0].tolist()) for v in range(n)]
    h5 = clusters.histogram(adj, 5)
    h6 = clusters.histogram(adj, 6)
    cyc = induced_cycles_through(nb, 0)
    mutual = [len(nb[u] & nb[v]) for u, v in combinations(range(n), 2) if v not in nb[u]]
    bc = bicliques(nb, n)
    return {
        "triangles": clusters.triangles(adj),
        "max5": int(np.nonzero(h5)[0].max()), "max6": int(np.nonzero(h6)[0].max()),
        "at_cap5": int(h5[6]), "hist5": h5.tolist(), "hist6": h6.tolist(),
        "cycles": cyc,
        "cyc_uniform": sum(cyc[k] for k in range(4, 11)),
        "cyc_weighted": sum((11 - k) * cyc[k] for k in range(4, 11)),
        "mutual_sd": float(np.std(mutual)), "mutual_max": max(mutual),
        "mutual_hist": np.bincount(mutual).tolist(),
        "bicliques": {f"{a},{b}": c for (a, b), c in sorted(bc.items())},
        "biclique_total": sum(bc.values()),
        "biclique_max": max(a + b for a, b in bc),
    }
