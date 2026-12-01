"""CP-SAT model of a valid draw on a field (undirected match graph).

build(field, ...) returns (model, x) where x[(u, v)], u < v, is 1 iff u plays v.
Pairs from the same association have no variable.

solve(...) adds optional structure:
  no_triangle        forbid every triangle
  max_k_edges=(k,c)  no k-set with more than c internal matches (lazy cuts)
  fixed / banned     pairs forced in / out (used for sequential-draw lookahead)
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from ortools.sat.python import cp_model

from . import clusters


def build(field, r: int = 2, cap: int = 2, no_triangle: bool = False):
    n = field.n
    m = cp_model.CpModel()
    x = {(u, v): m.NewBoolVar(f"x{u}_{v}") for u, v in combinations(range(n), 2)
         if field.assoc[u] != field.assoc[v]}

    def var(u, v):
        return x.get((min(u, v), max(u, v)))

    assocs = sorted(set(field.assoc))
    for v in range(n):
        for p in range(field.n_pots):
            m.Add(sum(var(v, u) for u in range(n)
                      if u != v and field.pot[u] == p and var(v, u) is not None) == r)
        for a in assocs:
            if a == field.assoc[v]:
                continue
            vs = [var(v, u) for u in range(n) if field.assoc[u] == a]
            if len(vs) > cap:
                m.Add(sum(vs) <= cap)
    if no_triangle:
        for a, b, c in combinations(range(n), 3):
            t = [var(a, b), var(a, c), var(b, c)]
            if all(v is not None for v in t):
                m.Add(sum(t) <= 2)
    return m, x


def solve(field, r: int = 2, cap: int = 2, no_triangle: bool = False, max_k_edges=None,
          fixed=(), banned=(), seed: int = 0, workers: int = 1, time_limit: float = 60.0,
          randomize: bool = False):
    """Return (status, edges). status is 'FEASIBLE', 'INFEASIBLE' or 'UNKNOWN'."""
    m, x = build(field, r, cap, no_triangle)
    for u, v in fixed:
        key = (min(u, v), max(u, v))
        if key not in x:
            return "INFEASIBLE", None
        m.Add(x[key] == 1)
    for u, v in banned:
        key = (min(u, v), max(u, v))
        if key in x:
            m.Add(x[key] == 0)
    while True:
        s = cp_model.CpSolver()
        s.parameters.random_seed = seed
        s.parameters.num_search_workers = workers
        s.parameters.max_time_in_seconds = time_limit
        if randomize:
            s.parameters.randomize_search = True
            s.parameters.search_branching = cp_model.PORTFOLIO_WITH_QUICK_RESTART_SEARCH
        st = s.Solve(m)
        if st == cp_model.INFEASIBLE:
            return "INFEASIBLE", None
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return "UNKNOWN", None
        edges = [e for e, v in x.items() if s.Value(v)]
        if max_k_edges is None:
            return "FEASIBLE", edges
        k, c = max_k_edges
        adj = clusters.adjacency(field.n, edges)
        e = clusters.internal_edges(adj, k)
        bad = clusters._subsets(field.n, k)[e > c]
        if len(bad) == 0:
            return "FEASIBLE", edges
        order = np.argsort(-e[e > c])[:2000]            # densest violators first
        for sset in bad[order]:
            vs = [x[p] for p in combinations(sorted(int(i) for i in sset), 2) if p in x]
            m.Add(sum(vs) <= c)
