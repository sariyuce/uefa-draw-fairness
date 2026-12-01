"""Country capacity of selected census graphs: on how many admissible fields can each
graph seat the teams under the strict rules?

Fields: every profile in out/profiles.json under placements spread, random 0, random 1.

  python3 code/census_profiles.py --ids 658,1003,925,977 --procs 8
Output: out/census/capacity_cap<cap>.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from census_assign import seat  # noqa: E402
from census_screen import graph6_edges  # noqa: E402
from core import fields, rules  # noqa: E402

OUT = HERE.parent / "out" / "census"
PLACES = [("spread", 0), ("random", 0), ("random", 1)]


def one(job):
    gid, g6, pairs, placement, pseed, cap, tl = job
    n, edges = graph6_edges(g6)
    field = fields.from_profile(pairs, placement, random.Random(pseed))
    t0 = time.time()
    st, team_of = seat(n, edges, field, cap=cap, time_limit=tl)
    if team_of:
        assert rules.violations(field, [(team_of[u], team_of[v]) for u, v in edges], cap=cap) == []
    return {"id": gid, "profile": pairs, "placement": placement, "pseed": pseed, "cap": cap,
            "status": st, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=60)
    ap.add_argument("--cap", type=int, default=2)
    a = ap.parse_args()
    ids = [int(i) for i in a.ids.split(",")]
    g6 = {r["id"]: r["g6"] for r in json.loads((OUT / "screen.json").read_text())}
    profs = json.loads((OUT.parent / "profiles.json").read_text())
    jobs = [(i, g6[i], pr, pl, ps, a.cap, a.time_limit) for i in ids for pr in profs for pl, ps in PLACES]
    with Pool(a.procs) as pool:
        recs = list(pool.imap_unordered(one, jobs, chunksize=4))
    recs.sort(key=lambda r: (r["id"], r["placement"], r["pseed"], r["profile"]))
    (OUT / f"capacity_cap{a.cap}.json").write_text(json.dumps(recs))
    for i in ids:
        print(i, dict(Counter(r["status"] for r in recs if r["id"] == i)), flush=True)


if __name__ == "__main__":
    main()
