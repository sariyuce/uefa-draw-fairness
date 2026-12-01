"""Can a fixed graph seat a field under the strict UEFA rules?

Decide with CP-SAT whether teams can be placed on the vertices of a graph so that
every team has exactly 2 opponents in each pot, none from its own association and
at most `cap` from any other association. The pot split of the vertices is part of
the search (it is not fixed in advance).

  python3 code/census_assign.py --procs 9 --time-limit 60
Input:  out/census/screen.json (graphs with a pot partition)
Output: out/census/assign.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ortools.sat.python import cp_model  # noqa: E402

from census_screen import graph6_edges  # noqa: E402
from core import fields, rules  # noqa: E402

OUT = HERE.parent / "out" / "census"
REAL = ["ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27"]


def seat(n, edges, field, cap=2, time_limit=60.0, seed=0, vertex_transitive=True, r=2, banned=()):
    """Return (status, team_of_vertex). Teams of the same (pot, association) are interchangeable.
    r: opponents per pot; banned: pairs of association names that may not meet (UEFA's prohibited clashes)."""
    types = sorted(Counter(zip(field.pot, field.assoc)).items())
    m = cp_model.CpModel()
    w = [[m.NewBoolVar(f"w{v}_{i}") for i in range(len(types))] for v in range(n)]
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    for v in range(n):
        m.AddExactlyOne(w[v])
    for i, (_, count) in enumerate(types):
        m.Add(sum(w[v][i] for v in range(n)) == count)
    by_pot = {p: [i for i, ((q, _), _) in enumerate(types) if q == p] for p in range(field.n_pots)}
    sizes = field.assoc_sizes()
    by_assoc = {a: [i for i, ((_, b), _) in enumerate(types) if b == a] for a in sizes}
    for v in range(n):
        for p, idx in by_pot.items():
            m.Add(sum(w[u][i] for u in nb[v] for i in idx) == r)
        for a, idx in by_assoc.items():
            if sizes[a] > cap:
                m.Add(sum(w[u][i] for u in nb[v] for i in idx) <= cap)
    for a, idx in by_assoc.items():
        if sizes[a] >= 2:
            for u, v in edges:
                m.Add(sum(w[u][i] + w[v][i] for i in idx) <= 1)
    for x_, y_ in banned:                      # prohibited clashes between two associations
        ix = [i for i, ((_, b), _) in enumerate(types) if field.assoc_names[b] == x_]
        iy = [i for i, ((_, b), _) in enumerate(types) if field.assoc_names[b] == y_]
        if ix and iy:
            for u, v in edges:
                m.Add(sum(w[u][i] for i in ix) + sum(w[v][i] for i in iy) <= 1)
                m.Add(sum(w[v][i] for i in ix) + sum(w[u][i] for i in iy) <= 1)
    if vertex_transitive:                      # any one team may be put on vertex 0
        big = max(range(len(types)), key=lambda i: sizes[types[i][0][1]])
        m.Add(w[0][big] == 1)
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.random_seed = seed
    s.parameters.max_time_in_seconds = time_limit
    st = s.Solve(m)
    if st == cp_model.INFEASIBLE:
        return "INFEASIBLE", None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "UNKNOWN", None
    pools = {}
    for t in range(field.n):
        pools.setdefault((field.pot[t], field.assoc[t]), []).append(t)
    team_of = [pools[types[next(i for i in range(len(types)) if s.Value(w[v][i]))][0]].pop()
               for v in range(n)]
    return "FEASIBLE", team_of


def one(job):
    gid, g6, fname, cap, tl = job
    n, edges = graph6_edges(g6)
    field, _ = fields.load_real(fname)
    t0 = time.time()
    st, team_of = seat(n, edges, field, cap=cap, time_limit=tl)
    if team_of:
        assert rules.violations(field, [(team_of[u], team_of[v]) for u, v in edges], cap=cap) == []
    return {"id": gid, "field": fname, "cap": cap, "status": st,
            "seconds": round(time.time() - t0, 1), "team_of": team_of}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=60)
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--fields", default=",".join(REAL))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="assign.json")
    a = ap.parse_args()
    graphs = [r for r in json.loads((OUT / "screen.json").read_text()) if r["pots"] == "FEASIBLE"]
    graphs = graphs[: a.limit]
    jobs = [(r["id"], r["g6"], f, a.cap, a.time_limit) for r in graphs for f in a.fields.split(",")]
    recs = []
    with Pool(a.procs) as pool:
        for rec in pool.imap_unordered(one, jobs, chunksize=4):
            recs.append(rec)
    recs.sort(key=lambda r: (r["id"], r["field"]))
    (OUT / a.out).write_text(json.dumps(recs))
    for f in a.fields.split(","):
        c = Counter(r["status"] for r in recs if r["field"] == f)
        print(f, dict(c), flush=True)


if __name__ == "__main__":
    main()
