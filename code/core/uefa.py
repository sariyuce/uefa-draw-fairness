"""Sequential draw in the style of UEFA's procedure (Guyon et al. 2025, Algorithm 1).

Pots are emptied in order; within a pot teams come out in random order. For the
drawn team and each opponent pot Q >= its own pot, in order, the missing
opponents in Q are chosen uniformly at random among the candidate sets for which
the whole draw can still be completed (rejection method + CP-SAT lookahead).

Simplifications against the real procedure: home/away and the 8-match-day
schedule are not modelled (the undirected graph is what cluster analysis needs).

`no_triangle=True` gives the capped draw: the same procedure with triangles banned.

`stats` (optional dict) receives the number of solver calls and rejections and, as a timing
hook, the wall-clock seconds of the slowest single completion check (`max_check_s`). Timing
does not touch the random stream, so draws are the same with or without it.
"""
from __future__ import annotations

import random
import time
from itertools import combinations

from ortools.sat.python import cp_model

from . import model


def uefa_draw(field, rng: random.Random, cap: int = 2, no_triangle: bool = False,
              stats: dict | None = None, r: int = 2):
    """Return the undirected edge list, or None on a deadlock (no candidate set completes)."""
    n, P = field.n, field.n_pots
    m, x = model.build(field, r=r, cap=cap, no_triangle=no_triangle)
    nb = [set() for _ in range(n)]
    last = None                       # last full solution found by the lookahead
    calls = rejects = 0
    slowest = 0.0                     # timing hook: longest single completion check (seconds)

    def completes(pairs):
        nonlocal last, calls, slowest
        if last is not None and all(p in last for p in pairs):
            return True
        calls += 1
        t0 = time.perf_counter()
        trial = m.Clone()
        for p in pairs:
            trial.Add(x[p] == 1)
        s = cp_model.CpSolver()
        s.parameters.num_search_workers = 1
        s.parameters.random_seed = rng.randrange(1 << 30)
        status = s.Solve(trial)
        slowest = max(slowest, time.perf_counter() - t0)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return False
        last = {e for e, v in x.items() if s.Value(v)}
        return True

    for p in range(P):
        order = [v for v in range(n) if field.pot[v] == p]
        rng.shuffle(order)
        for t in order:
            for q in range(p, P):
                have = sum(1 for u in nb[t] if field.pot[u] == q)
                need = r - have
                if need == 0:
                    continue
                cands = []
                for u in range(n):
                    if field.pot[u] != q or u == t or u in nb[t]:
                        continue
                    if (min(t, u), max(t, u)) not in x:
                        continue
                    if sum(1 for w in nb[u] if field.pot[w] == p) >= r:
                        continue
                    if no_triangle and nb[t] & nb[u]:
                        continue
                    cands.append(u)
                sets = list(combinations(cands, need))
                rng.shuffle(sets)
                chosen = None
                for sset in sets:
                    pairs = [(min(t, u), max(t, u)) for u in sset]
                    if completes(pairs):
                        chosen = pairs
                        break
                    rejects += 1
                if chosen is None:
                    return None
                for a, b in chosen:
                    m.Add(x[(a, b)] == 1)
                    nb[a].add(b)
                    nb[b].add(a)
    if stats is not None:
        stats["solver_calls"] = calls
        stats["rejections"] = rejects
        stats["max_check_s"] = slowest
    return [(a, b) for a in range(n) for b in nb[a] if a < b]
