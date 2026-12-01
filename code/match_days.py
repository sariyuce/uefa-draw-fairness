"""Can each census design be split into eight match days?  (a proper 8-edge-colouring: every team plays once per day)

  python3 code/match_days.py --procs 88 --out out/census/match_days.json [--only triangle_free] [--limit k]
For each of the 443 pot-legal designs (web/data/designs-ucl-all.json), CP-SAT looks for a colouring of the 144 matches with
eight colours such that every team meets every colour exactly once (each colour class is a perfect matching of 18 matches).
Colours are symmetric, so the eight matches of position 0 take colours 0..7 in order. Home and away need no search: a
connected graph with every degree even has an Eulerian orientation, which gives every team four home and four away matches.
Output: per design the status (FEASIBLE / INFEASIBLE / UNKNOWN) and the colouring."""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parent.parent
D = json.load(open(ROOT / "web/data/designs-ucl-all.json"))


def solve(job):
    did, tl = job
    x = next(y for y in D if y["id"] == did)
    e = x["edges"]; edges = list(zip(e[0::2], e[1::2]))
    inc = [[] for _ in range(36)]
    for i, (u, v) in enumerate(edges):
        inc[u].append(i); inc[v].append(i)
    m = cp_model.CpModel()
    c = [[m.NewBoolVar("") for _ in range(8)] for _ in edges]
    for i in range(len(edges)):
        m.AddExactlyOne(c[i])
    for v in range(36):
        for k in range(8):
            m.AddExactlyOne(c[i][k] for i in inc[v])
    for k, i in enumerate(inc[0]):
        m.Add(c[i][k] == 1)
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = tl; s.parameters.num_search_workers = 1
    t0 = time.time(); st = s.Solve(m)
    name = {cp_model.OPTIMAL: "FEASIBLE", cp_model.FEASIBLE: "FEASIBLE", cp_model.INFEASIBLE: "INFEASIBLE"}.get(st, "UNKNOWN")
    col = [next(k for k in range(8) if s.Value(c[i][k])) for i in range(len(edges))] if name == "FEASIBLE" else None
    if col:                                           # check: every vertex sees every colour once; 18 matches per day
        for v in range(36):
            assert sorted(col[i] for i in inc[v]) == list(range(8))
        assert all(col.count(k) == 18 for k in range(8))
    return did, x["name"], x["triangle_free"], name, round(time.time() - t0, 1), col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--tl", type=float, default=120.0)
    ap.add_argument("--only", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "out/census/match_days.json"))
    a = ap.parse_args()
    ids = [x["id"] for x in D if not a.only or x["triangle_free"]]
    if a.limit: ids = ids[:a.limit]
    res = {}
    with Pool(a.procs) as p:
        for did, name, tf, st, sec, col in p.imap_unordered(solve, [(i, a.tl) for i in ids]):
            res[did] = {"name": name, "triangle_free": tf, "status": st, "seconds": sec, "colouring": col}
    Path(a.out).write_text(json.dumps(res))
    from collections import Counter
    print(len(res), "designs;", Counter(v["status"] for v in res.values()), "max seconds", max(v["seconds"] for v in res.values()))


if __name__ == "__main__":
    main()
