"""Random valid draws (undirected).

heuristic_draw: the block-by-block random-greedy generator of
vis/scripts/draw_generator.py, re-implemented on integer indices with the
association cap and an optional triangle ban as parameters. It is NOT uniform
and NOT UEFA's procedure; it is the fast null model.
"""
from __future__ import annotations

import random


def _block(left, right, same, field, nb, cnt, cap, rng, no_triangle, tries):
    """2-regular graph inside one pot (same=True) or 2-2 bipartite graph between two pots."""
    assoc = field.assoc
    for _ in range(tries):
        deg = {t: 0 for t in left}
        if not same:
            deg.update({t: 0 for t in right})
        added = []
        order = list(left)
        rng.shuffle(order)
        ok = True
        for t in order:
            while deg[t] < 2:
                cands = [
                    u for u in right
                    if u != t and deg[u] < 2 and assoc[u] != assoc[t] and u not in nb[t]
                    and cnt[t].get(assoc[u], 0) < cap and cnt[u].get(assoc[t], 0) < cap
                    and not (no_triangle and nb[t] & nb[u])
                ]
                if not cands:
                    ok = False
                    break
                u = rng.choice(cands)
                added.append((t, u))
                deg[t] += 1
                deg[u] += 1
                nb[t].add(u)
                nb[u].add(t)
                cnt[t][assoc[u]] = cnt[t].get(assoc[u], 0) + 1
                cnt[u][assoc[t]] = cnt[u].get(assoc[t], 0) + 1
            if not ok:
                break
        if ok:
            return added
        for t, u in added:          # undo and retry this block
            nb[t].discard(u)
            nb[u].discard(t)
            cnt[t][assoc[u]] -= 1
            cnt[u][assoc[t]] -= 1
    return None


def heuristic_draw(field, rng: random.Random, cap: int = 2, no_triangle: bool = False,
                   max_restarts: int = 200, block_tries: int = 200):
    """Return a list of undirected edges, or None if every restart failed."""
    P = field.n_pots
    pots = [[v for v in range(field.n) if field.pot[v] == p] for p in range(P)]
    blocks = [(p, p) for p in range(P)] + [(p, q) for p in range(P) for q in range(p + 1, P)]
    for _ in range(max_restarts):
        nb = [set() for _ in range(field.n)]
        cnt = [dict() for _ in range(field.n)]
        edges = []
        for p, q in blocks:
            e = _block(pots[p], pots[q], p == q, field, nb, cnt, cap, rng, no_triangle, block_tries)
            if e is None:
                edges = None
                break
            edges += e
        if edges is not None:
            return edges
    return None
