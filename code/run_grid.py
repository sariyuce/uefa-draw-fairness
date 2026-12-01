"""Exact existence questions over the association profiles UEFA's access list allows.

For every profile [(a1, b1), ...] in out/profiles.json and every pot placement
(spread, top, and --random random placements), decide with CP-SAT:
  valid      does any valid draw exist?
  trifree    does a triangle-free valid draw exist? (then no k-set exceeds the Turan bound)
  cap6       does a valid draw exist in which no 5-set has more than 6 internal matches?

  python3 code/run_grid.py --procs 9 --time-limit 120
Output: out/grid/existence.json (one record per profile/placement/question, with a witness).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import clusters, fields, model, rules  # noqa: E402
import random  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out" / "grid"
QUESTIONS = {"valid": {}, "trifree": {"no_triangle": True}, "cap6": {"max_k_edges": (5, 6)}}


def one(job):
    pairs, placement, pseed, q, tl = job
    f = fields.from_profile(pairs, placement, random.Random(pseed))
    t0 = time.time()
    status, edges = model.solve(f, time_limit=tl, workers=1, **QUESTIONS[q])
    rec = {"profile": pairs, "placement": placement, "pseed": pseed, "question": q, "status": status,
           "seconds": round(time.time() - t0, 2)}
    if edges:
        assert rules.violations(f, edges) == []
        adj = clusters.adjacency(f.n, edges)
        rec["max5"] = clusters.max_density(adj, 5)
        rec["triangles"] = clusters.triangles(adj)
        assert q != "trifree" or rec["triangles"] == 0
        assert q != "cap6" or rec["max5"] <= 6
        rec["witness"] = [list(e) for e in edges]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=120)
    ap.add_argument("--random", type=int, default=5, help="random placements per profile")
    ap.add_argument("--questions", default="valid,trifree")
    a = ap.parse_args()
    profs = json.loads((OUT.parent / "profiles.json").read_text())
    places = [("spread", 0), ("top", 0)] + [("random", i) for i in range(a.random)]
    jobs = [(pr, pl, ps, q, a.time_limit) for pr in profs for pl, ps in places
            for q in a.questions.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    recs = []
    with Pool(a.procs) as pool:
        for rec in pool.imap_unordered(one, jobs):
            recs.append(rec)
            print(rec["profile"], rec["placement"], rec["pseed"], rec["question"], rec["status"],
                  rec["seconds"], flush=True)
    recs.sort(key=lambda r: (r["question"], r["placement"], r["pseed"], r["profile"]))
    (OUT / "existence.json").write_text(json.dumps(recs))


if __name__ == "__main__":
    main()
