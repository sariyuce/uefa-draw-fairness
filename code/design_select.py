"""Sparsest strictly-compliant vertex-transitive design for each field.

Candidates: the 33 triangle-free, pot-legal vertex-transitive graphs, ordered sparsest
first (out/census/design_metrics.json). Fields: the six real UCL/UEL fields, and every
admissible profile under --placements empirical pot placements.

For each (graph, field) the strict seating test of census_assign.seat is run; the
selected design for a field is the first feasible graph in the sparsity order.

  python3 code/design_select.py --procs 8 --placements 4
Output: out/census/design_select.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from census_assign import REAL, seat  # noqa: E402
from census_screen import graph6_edges  # noqa: E402
from core import fields, rules  # noqa: E402

OUT = HERE.parent / "out" / "census"


def get_field(spec):
    if spec[0] == "real":
        return fields.load_real(spec[1])[0]
    return fields.from_profile(spec[1], "empirical", random.Random(spec[2]))


def one(job):
    gid, g6, spec, tl = job
    n, edges = graph6_edges(g6)
    field = get_field(spec)
    st, team_of = seat(n, edges, field, time_limit=tl)
    if team_of:
        assert rules.violations(field, [(team_of[u], team_of[v]) for u, v in edges]) == []
    return {"id": gid, "field": spec, "status": st, "team_of": team_of if spec[0] == "real" else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--placements", type=int, default=4)
    ap.add_argument("--time-limit", type=float, default=120)
    a = ap.parse_args()
    metrics = json.loads((OUT / "design_metrics.json").read_text())      # sparsest first
    order = [m["id"] for m in metrics]
    g6 = {r["id"]: r["g6"] for r in json.loads((OUT / "screen.json").read_text())}
    profs = json.loads((OUT.parent / "profiles.json").read_text())
    specs = [("real", f) for f in REAL] + [("profile", pr, s) for pr in profs for s in range(a.placements)]
    jobs = [(i, g6[i], sp, a.time_limit) for sp in specs for i in order]
    with Pool(a.procs) as pool:
        recs = list(pool.imap(one, jobs, chunksize=8))
    (OUT / "design_select.json").write_text(json.dumps(recs))
    name = {m["id"]: str(m.get("circulant", "non-circulant #%d" % m["id"])) for m in metrics}
    best = {}
    for r in recs:
        key = json.dumps(r["field"])
        if r["status"] == "FEASIBLE" and key not in best:
            best[key] = r["id"]
    print("unknown:", sum(r["status"] == "UNKNOWN" for r in recs))
    for f in REAL:
        b = best.get(json.dumps(["real", f]))
        print(f, "->", name.get(b), flush=True)
    c = Counter(name.get(best.get(json.dumps(list(sp)))) for sp in specs if sp[0] == "profile")
    print("selected design over profile fields:")
    for k, v in c.most_common():
        print("  ", v, k)


if __name__ == "__main__":
    main()
