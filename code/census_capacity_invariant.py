"""c(G): the largest set I of vertices of G that could host one association under the
strict rules, i.e. I is independent and every vertex outside I has at most 2 neighbours in I.
Computed for every pot-legal census graph. Output: out/census/c_invariant.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ortools.sat.python import cp_model  # noqa: E402

from census_screen import graph6_edges  # noqa: E402

OUT = HERE.parent / "out" / "census"


def c_invariant(item):
    gid, g6 = item
    n, edges = graph6_edges(g6)
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{v}") for v in range(n)]
    for u, v in edges:
        m.Add(x[u] + x[v] <= 1)
    for v in range(n):
        m.Add(sum(x[u] for u in nb[v]) <= 2)
    m.Add(x[0] == 1)                       # vertex-transitive: some optimal set contains vertex 0
    m.Maximize(sum(x))
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.max_time_in_seconds = 120
    st = s.Solve(m)
    return gid, int(s.ObjectiveValue()), st == cp_model.OPTIMAL


if __name__ == "__main__":
    graphs = [(r["id"], r["g6"]) for r in json.loads((OUT / "screen.json").read_text())
              if r["pots"] == "FEASIBLE"]
    with Pool(8) as pool:
        res = pool.map(c_invariant, graphs, chunksize=8)
    (OUT / "c_invariant.json").write_text(json.dumps(res))
    from collections import Counter
    print("all optimal:", all(r[2] for r in res))
    print("c(G) distribution:", sorted(Counter(r[1] for r in res).items()))
