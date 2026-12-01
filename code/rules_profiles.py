"""Which association profiles can a 36-team league phase have, judged by the draw rules alone (no access list)?

A profile is a partition of 36 (club counts per association). The draw rules bound it from above only:
an association of a clubs needs 8a opponents among the other 36 - a clubs, each facing at most 2 of them,
so a <= 7. All 4,011 partitions of 36 with parts <= 7 are tested.

A profile is FEASIBLE if some field (placement of its clubs into 4 pots of 9) admits a valid draw (R1)-(R3).
  1. Look for a table passing the single-association condition (G): s_a + n[a][q] <= 9 for every association
     a and pot q (necessary, Guyon et al. Prop. C.1 / Appendix C of the paper). None -> INFEASIBLE (proof:
     (G) is necessary).
  2. Solve the exact type-level model (count_fields.build_type_model) on that table; if feasible, realise an
     explicit club-level draw and check it with rules.py -> FEASIBLE (certificate: the draw).
  3. If the type model is infeasible for that table, exclude the table and try another (up to --tries).
     Exhausted -> UNDECIDED (would be a table passing (G) without a draw).

  python3 code/rules_profiles.py run --part i --nparts n --procs k     -> out/rules_profiles/part{i}.json
  python3 code/rules_profiles.py merge                                  -> out/rules_profiles/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ortools.sat.python import cp_model  # noqa: E402

from core import rules  # noqa: E402
import count_fields as cf  # noqa: E402

OUT = HERE.parent / "out" / "rules_profiles"
P, S, R, CAP = 4, 9, 2, 2


def partitions(n=36, k=7):
    def rec(n, k):
        if n == 0:
            yield ()
            return
        for a in range(min(n, k), 0, -1):
            for rest in rec(n - a, a):
                yield (a,) + rest
    return list(rec(n, k))


def find_table(sizes, banned, seed):
    """A table (rows = per-association pot counts) with column sums 9 passing (G), avoiding `banned` tables."""
    m = cp_model.CpModel()
    big = [i for i, s in enumerate(sizes) if s > 1]
    n = {(i, q): m.NewIntVar(0, min(sizes[i], S - sizes[i]), f"n{i}_{q}") for i in big for q in range(P)}
    for i in big:
        m.Add(sum(n[i, q] for q in range(P)) == sizes[i])
    singles = len(sizes) - len(big)
    sig = [m.NewIntVar(0, S, f"s{q}") for q in range(P)]         # single-club associations per pot
    for q in range(P):
        m.Add(sum(n[i, q] for i in big) + sig[q] == S)
    m.Add(sum(sig) == singles)
    for tb in banned:                                            # no-good cuts
        lits = []
        for (i, q), v in n.items():
            b = m.NewBoolVar("")
            m.Add(v == tb[i][q]).OnlyEnforceIf(b)
            m.Add(v != tb[i][q]).OnlyEnforceIf(b.Not())
            lits.append(b.Not())
        m.AddBoolOr(lits)
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.random_seed = seed
    s.parameters.max_time_in_seconds = 60
    st = s.Solve(m)
    if st == cp_model.INFEASIBLE:
        return "INFEASIBLE", None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "UNKNOWN", None
    rows = []
    sv = [s.Value(x) for x in sig]
    for i, a in enumerate(sizes):
        if a > 1:
            rows.append([s.Value(n[i, q]) for q in range(P)])
    for q in range(P):                                           # singles as one-club rows
        rows += [[int(q == r) for r in range(P)]] * sv[q]
    return "FOUND", rows


def check_profile(sizes, tries=20):
    """FEASIBLE with an explicit draw, INFEASIBLE (no table passes (G)), UNDECIDED or UNKNOWN."""
    nbig = sum(1 for a in sizes if a > 1)          # sizes are sorted, so big rows come first in every table
    banned = []
    for t in range(tries):
        st, rows = find_table(sizes, banned, seed=t)
        if st == "INFEASIBLE":
            if not banned:
                return {"status": "INFEASIBLE", "reason": "no table passes (G)"}
            return {"status": "UNDECIDED", "reason": f"all {t} tables passing (G) had no type-level solution"}
        if st == "UNKNOWN":
            return {"status": "UNKNOWN", "reason": "table search timed out", "tables_tried": t}
        tst, sol = cf.type_solve(rows, time_limit=120)
        if tst == "FEASIBLE":
            f, edges = cf.realize(rows, sol)
            v = rules.violations(f, edges)
            if v:
                return {"status": "ERROR", "reason": f"realised draw fails rules: {v[:3]}", "table": rows}
            return {"status": "FEASIBLE", "table": rows[:nbig], "tables_tried": t + 1}
        if tst == "UNKNOWN":
            return {"status": "UNKNOWN", "reason": "type model timed out", "table": rows[:nbig]}
        banned.append(rows[:nbig])
    return {"status": "UNDECIDED", "reason": f"{tries} tables passing (G) without a type-level solution"}


def _job(sizes):
    return list(sizes), check_profile(list(sizes))


def cmd_run(a):
    parts = partitions()
    mine = [p for k, p in enumerate(parts) if k % a.nparts == a.part]
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.procs) as pool:
        res = pool.map(_job, mine, chunksize=1)
    (OUT / f"part{a.part:03d}.json").write_text(json.dumps([{"profile": s, **r} for s, r in res]))
    print(a.part, Counter(r["status"] for _, r in res), flush=True)


def cmd_merge(a):
    rows = []
    for f in sorted(OUT.glob("part*.json")):
        rows += json.loads(f.read_text())
    parts = partitions()
    assert sorted(tuple(r["profile"]) for r in rows) == sorted(parts), "missing or duplicate profiles"
    st = Counter(r["status"] for r in rows)
    feas = [r["profile"] for r in rows if r["status"] == "FEASIBLE"]
    maxcount = {k: max((Counter(p)[k] for p in feas), default=0) for k in range(1, 8)}
    joint = Counter(tuple(sorted(((a, c) for a, c in Counter(p).items() if a >= 5), reverse=True)) for p in feas)
    out = {"partitions_tested": len(rows), "status": dict(st), "feasible": len(feas),
           "max_associations_of_size": maxcount,
           "largest_association": dict(Counter(max(p) for p in feas)),
           "big_association_patterns": {str(k): v for k, v in sorted(joint.items())},
           "infeasible_examples": [r["profile"] for r in rows if r["status"] == "INFEASIBLE"][:20]}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "infeasible_examples"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "merge"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    {"run": cmd_run, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
