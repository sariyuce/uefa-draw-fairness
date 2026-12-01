"""Match types (edge orbits) and pot labellings of the candidate designs.

1. Exact edge orbits of each triangle-free candidate. In a vertex-transitive graph every
   edge orbit has a representative at vertex 0, so it is enough to test, for the 8 edges
   at vertex 0, whether an automorphism maps one onto another (isomorphism of the graph
   with the two endpoints marked).
2. All pot partitions (4 classes of 9, two neighbours per class) of a given graph.
3. Pot composition of the 5-sets at the cap of 6.

  python3 code/edge_types.py
Output: out/census/edge_types.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from networkx.algorithms.isomorphism import GraphMatcher  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402

from census_screen import graph6_edges  # noqa: E402
from core import clusters  # noqa: E402

OUT = HERE.parent / "out" / "census"


def edge_orbits_at_0(n, edges):
    """Partition the neighbours of vertex 0 by the orbit of the edge {0, u}."""
    G = nx.Graph(edges)

    def marked(u):
        H = G.copy()
        nx.set_node_attributes(H, {v: int(v in (0, u)) for v in H}, "c")
        return H

    classes = []
    for u in sorted(G[0]):
        Hu = marked(u)
        for cl in classes:
            gm = GraphMatcher(marked(cl[0]), Hu, node_match=lambda a, b: a["c"] == b["c"])
            if gm.is_isomorphic():
                cl.append(u)
                break
        else:
            classes.append([u])
    return classes


class _Collect(cp_model.CpSolverSolutionCallback):
    def __init__(self, y, n, pots):
        super().__init__()
        self.y, self.n, self.pots, self.found = y, n, pots, set()

    def on_solution_callback(self):
        cls = [next(p for p in range(self.pots) if self.Value(self.y[v][p])) for v in range(self.n)]
        relabel = {}
        for c in cls:                                   # canonical: classes numbered by first vertex
            relabel.setdefault(c, len(relabel))
        self.found.add(tuple(relabel[c] for c in cls))


def pot_partitions(n, edges, pots=4, r=2):
    """All unordered partitions into pot classes."""
    m = cp_model.CpModel()
    y = [[m.NewBoolVar(f"y{v}_{p}") for p in range(pots)] for v in range(n)]
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    for v in range(n):
        m.AddExactlyOne(y[v])
        for p in range(pots):
            m.Add(sum(y[u][p] for u in nb[v]) == r)
    for p in range(pots):
        m.Add(sum(y[v][p] for v in range(n)) == n // pots)
    m.Add(y[0][0] == 1)
    s = cp_model.CpSolver()
    s.parameters.enumerate_all_solutions = True
    s.parameters.num_search_workers = 1
    cb = _Collect(y, n, pots)
    s.Solve(m, cb)
    return sorted(cb.found)


def circulant(gens):
    return sorted({(min(i, (i + s) % 36), max(i, (i + s) % 36)) for i in range(36) for s in gens})


def describe(n, edges, part):
    """Match types by pot pair, and pot make-up of the 5-sets at the cap, for one pot partition."""
    adj = clusters.adjacency(n, edges)
    nbs = [set(np.nonzero(adj[v])[0].tolist()) for v in range(n)]
    e5 = clusters.internal_edges(adj, 5)
    S = clusters._subsets(n, 5)[e5 == 6]
    in_cap = Counter()
    for s in S:
        for a, b in combinations(s.tolist(), 2):
            if adj[a, b]:
                in_cap[(a, b)] += 1
    by_pair = {}
    for u, v in edges:
        c4 = sum(len((nbs[x] & nbs[v]) - {u}) for x in nbs[u] - {v})
        key = "-".join(str(p + 1) for p in sorted((part[u], part[v])))
        by_pair.setdefault(key, Counter())[(c4, in_cap[(min(u, v), max(u, v))])] += 1
    comp = Counter(tuple(sorted(Counter(part[v] for v in s.tolist()).values(), reverse=True)) for s in S)
    same_pot_pairs = Counter(sum(c * (c - 1) // 2 for c in Counter(part[v] for v in s.tolist()).values())
                             for s in S)
    return {"match_types_by_pot_pair": {k: {f"{a}|{b}": c for (a, b), c in sorted(v.items())}
                                        for k, v in sorted(by_pair.items())},
            "cap5_pot_pattern": {str(k): v for k, v in sorted(comp.items())},
            "cap5_same_pot_pairs": dict(sorted(same_pot_pairs.items()))}


if __name__ == "__main__":
    metrics = json.loads((OUT / "design_metrics.json").read_text())
    g6 = {r["id"]: r["g6"] for r in json.loads((OUT / "screen.json").read_text())}
    res = {"orbits": {}, "designs": {}}
    print("edge orbits (sizes of the classes among the 8 matches of one team):")
    for m in metrics:
        n, edges = graph6_edges(g6[m["id"]])
        cl = edge_orbits_at_0(n, edges)
        res["orbits"][m["id"]] = sorted(len(c) for c in cl)
        print(f"  {m['id']:>4} {str(m.get('circulant', '-')):<16} at_cap5={m['at_cap5']:<5} "
              f"orbits={sorted(len(c) for c in cl)}", flush=True)
    for gens in ((1, 4, 10, 17), (1, 8, 10, 17)):
        e = circulant(gens)
        parts = pot_partitions(36, e)
        print(f"\nC(36;{gens}): {len(parts)} pot partitions")
        seen = {}
        for part in parts:
            d = describe(36, e, part)
            seen.setdefault(json.dumps(d, sort_keys=True), []).append(part)
        res["designs"][str(gens)] = [{"count": len(v), "example": v[0], **json.loads(k)}
                                     for k, v in seen.items()]
        for k, v in seen.items():
            d = json.loads(k)
            print(f"  {len(v)} partitions of this kind; example classes: {v[0]}")
            print("    match types by pot pair (4-cycles | at-cap 5-sets : matches):",
                  d["match_types_by_pot_pair"])
            print("    at-cap 5-sets by pot pattern:", d["cap5_pot_pattern"],
                  " by number of same-pot pairs:", d["cap5_same_pot_pairs"])
    (OUT / "edge_types.json").write_text(json.dumps(res))
