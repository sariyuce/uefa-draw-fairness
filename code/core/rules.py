"""UEFA league-phase rules on an undirected match graph.

R1  every team has exactly r opponents in every pot (its own included)
R2  no opponent from the team's own association
R3  at most `cap` opponents from any one other association

Home/away (one home, one away per pot) is not checked here: for r = 2 every
pot-pair subgraph is a disjoint union of cycles, which can always be oriented
cyclically, so the undirected graph decides validity.
"""
from __future__ import annotations

from collections import Counter


def violations(field, edges, r: int = 2, cap: int = 2) -> list:
    n = field.n
    nb = [[] for _ in range(n)]
    seen = set()
    out = []
    for u, v in edges:
        key = (min(u, v), max(u, v))
        if u == v or key in seen:
            out.append(f"bad or repeated pair {key}")
        seen.add(key)
        nb[u].append(v)
        nb[v].append(u)
    for v in range(n):
        pots = Counter(field.pot[u] for u in nb[v])
        for p in range(field.n_pots):
            if pots[p] != r:
                out.append(f"{field.names[v]}: {pots[p]} opponents in pot {p + 1}")
        for a, c in Counter(field.assoc[u] for u in nb[v]).items():
            if a == field.assoc[v]:
                out.append(f"{field.names[v]}: plays own association")
            elif c > cap:
                out.append(f"{field.names[v]}: {c} opponents from {field.assoc_names[a]}")
    return out
