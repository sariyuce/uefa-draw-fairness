"""Does some vertex-transitive design always fit? Counterexample search over fields.

  python3 code/universal.py hard --procs 8
      The sampled realistic fields (design_select) that admit a valid draw but that none of the 33
      triangle-free designs seats: try all 443 pot-legal designs (triangles allowed) under cap 2.
Output: out/universal/hard.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from census_assign import seat  # noqa: E402
from core import fields, rules  # noqa: E402
from find_designs import candidates  # noqa: E402

OUT = HERE.parent / "out" / "universal"


def _try(job):
    fspec, cand, tl = job
    f = fields.from_profile([tuple(x) for x in fspec[1]], "empirical", random.Random(fspec[2]))
    st, team_of = seat(36, cand["edges"], f, cap=2, time_limit=tl)
    if team_of:
        assert rules.violations(f, [(team_of[u], team_of[v]) for u, v in cand["edges"]]) == []
    return json.dumps(fspec), cand["id"], cand["triangles"], cand["D5"], st


def cmd_hard(a):
    uns = json.loads((HERE.parent / "out" / "checks" / "unseatable.json").read_text())["rows"]
    hard = [r["field"] for r in uns if r["valid"] == "FEASIBLE"]          # a valid draw exists
    cands = candidates("ucl", "all")
    jobs = [(f, c, a.time_limit) for f in hard for c in cands]
    res = {}
    with Pool(a.procs) as pool:
        for k, (fs, cid, tri, d5, st) in enumerate(pool.imap_unordered(_try, jobs, chunksize=4)):
            res.setdefault(fs, []).append({"id": cid, "triangles": tri, "D5": d5, "status": st})
            if k % 500 == 0:
                print(k, "of", len(jobs), flush=True)
    rows = []
    for fs, lst in res.items():
        fit = [x for x in lst if x["status"] == "FEASIBLE"]
        unk = [x for x in lst if x["status"] == "UNKNOWN"]
        best = min(fit, key=lambda x: (x["D5"], x["triangles"])) if fit else None
        rows.append({"field": json.loads(fs), "fits": len(fit), "unknown": len(unk), "best": best})
    out = {"fields": len(rows), "with_a_fit": sum(r["fits"] > 0 for r in rows),
           "no_fit_proven": sum(r["fits"] == 0 and r["unknown"] == 0 for r in rows),
           "undecided": sum(r["fits"] == 0 and r["unknown"] > 0 for r in rows), "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hard.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hard"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=60)
    a = ap.parse_args()
    {"hard": cmd_hard}[a.cmd](a)


if __name__ == "__main__":
    main()
