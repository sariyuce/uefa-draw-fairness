"""Screen the Royle-Holt census of vertex-transitive graphs: order 36, valency 8.

For each graph: triangles, densest 5- and 6-set, number of 5-sets at the maximum,
and whether a pot partition exists (4 classes of 9 with every vertex having exactly
2 neighbours in every class, its own included). One pot partition is stored.

  python3 -I code/census_screen.py data/census/alltrans36_k=08.gz --procs 9
Output: out/census/screen.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402

from core import clusters  # noqa: E402

OUT = HERE.parent / "out" / "census"


def graph6_edges(line: str):
    """Decode a graph6 string with n <= 62."""
    data = [ord(c) - 63 for c in line.strip()]
    n, bits = data[0], []
    for d in data[1:]:
        bits += [(d >> s) & 1 for s in range(5, -1, -1)]
    edges, i = [], 0
    for v in range(1, n):
        for u in range(v):
            if bits[i]:
                edges.append((u, v))
            i += 1
    return n, edges


def pot_partition(n, edges, pots=4, r=2, time_limit=60.0):
    """Return (status, class list)."""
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
    s.parameters.num_search_workers = 1
    s.parameters.max_time_in_seconds = time_limit
    st = s.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "FEASIBLE", [next(p for p in range(pots) if s.Value(y[v][p])) for v in range(n)]
    return ("INFEASIBLE" if st == cp_model.INFEASIBLE else "UNKNOWN"), None


def connected(n, edges):
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    seen, stack = {0}, [0]
    while stack:
        for u in nb[stack.pop()]:
            if u not in seen:
                seen.add(u)
                stack.append(u)
    return len(seen) == n


def one(item):
    idx, line = item
    n, edges = graph6_edges(line)
    adj = clusters.adjacency(n, edges)
    e5 = clusters.internal_edges(adj, 5)
    rec = {"id": idx, "g6": line.strip(), "connected": connected(n, edges),
           "triangles": clusters.triangles(adj), "max5": int(e5.max()),
           "n_max5": int((e5 == e5.max()).sum()), "n5_ge7": int((e5 >= 7).sum())}
    st, part = pot_partition(n, edges)
    rec["pots"] = st
    if part:
        rec["pot_partition"] = part
        rec["max6"] = clusters.max_density(adj, 6)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gz")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    lines = [ln for ln in gzip.open(a.gz, "rt") if ln.strip()][: a.limit]
    print(len(lines), "graphs", flush=True)
    with Pool(a.procs) as pool:
        recs = list(pool.imap(one, enumerate(lines), chunksize=16))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "screen.json").write_text(json.dumps(recs))
    ok = [r for r in recs if r["pots"] == "FEASIBLE"]
    print("pot partition:", len(ok), "feasible,",
          sum(r["pots"] == "UNKNOWN" for r in recs), "unknown")
    print("triangle-free with pots:", sum(r["triangles"] == 0 for r in ok))
    print("max5 distribution with pots:", np.bincount([r["max5"] for r in ok]).tolist())


if __name__ == "__main__":
    main()
