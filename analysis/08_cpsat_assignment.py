"""Assign the 36 UCL 2026/27 teams to the vertices of C(36; +/-{1,4,10,17})
via CP-SAT (Google OR-Tools), honouring UEFA's pot rule (team pot matches vertex
pot = v mod 4 + 1) and the no-same-country-adjacency rule, under a small
country-rule relaxation (max 3 opponents from any single foreign country, instead
of UEFA's strict max 2). Count how many of the resulting 144 matches would
VIOLATE the strict max-2 rule.

Reproduces the abstract's "14 of 144 matches needs the country-rule relaxation"
number. Deterministic (CP-SAT seed = 42).

Run: python3 analysis/08_cpsat_assignment.py
"""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from pathlib import Path

from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vis" / "scripts"))
from symmetric_draw import build_circulant  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

N = 36
GENS = {1, 4, 10, 17}
MAX_SAME_COUNTRY_RELAXED = 3
MAX_SAME_COUNTRY_STRICT = 2
DATASET = ROOT / "vis" / "datasets" / "ucl-26-27.json"
SEED = 42


def solve_assignment(nodes, adj):
    pot_of_vertex = {v: v % 4 + 1 for v in range(N)}
    vertices_by_pot = defaultdict(list)
    for v, p in pot_of_vertex.items():
        vertices_by_pot[p].append(v)

    model = cp_model.CpModel()
    x = {}
    for t in nodes:
        for v in vertices_by_pot[t["pot"]]:
            x[(t["id"], v)] = model.NewBoolVar(f"x_{t['id']}_{v}")

    for t in nodes:
        model.AddExactlyOne(x[(t["id"], v)] for v in vertices_by_pot[t["pot"]])
    for v in range(N):
        p = pot_of_vertex[v]
        model.AddExactlyOne(x[(t["id"], v)] for t in nodes if t["pot"] == p)

    by_country = defaultdict(list)
    for t in nodes:
        by_country[t["country"]].append(t)
    # (a) no same-country adjacency
    for u in range(N):
        for v in adj[u]:
            if u >= v:
                continue
            for country, ts in by_country.items():
                if len(ts) < 2:
                    continue
                vars_ = []
                for t in ts:
                    if t["pot"] == pot_of_vertex[u]:
                        vars_.append(x[(t["id"], u)])
                    if t["pot"] == pot_of_vertex[v]:
                        vars_.append(x[(t["id"], v)])
                if len(vars_) >= 2:
                    model.Add(sum(vars_) <= 1)
    # (b) at-most-k per country, per team's neighborhood (relaxed)
    for v in range(N):
        for country, ts in by_country.items():
            if len(ts) <= MAX_SAME_COUNTRY_RELAXED:
                continue
            vars_ = []
            for u in adj[v]:
                for t in ts:
                    if t["pot"] == pot_of_vertex[u]:
                        vars_.append(x[(t["id"], u)])
            if vars_:
                model.Add(sum(vars_) <= MAX_SAME_COUNTRY_RELAXED)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 60.0
    solver.parameters.random_seed = SEED
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT failed: status {status}")
    return {v: tid for (tid, v), var in x.items() if solver.Value(var) == 1}


def main():
    d = json.loads(DATASET.read_text())
    nodes = d["nodes"]
    adj = build_circulant(N, GENS)
    print(f"Assigning UCL 2026/27 teams to C(36; +/-{sorted(GENS)}) via CP-SAT...")
    print(f"  Relaxation: max {MAX_SAME_COUNTRY_RELAXED} opponents per foreign country (strict rule: {MAX_SAME_COUNTRY_STRICT})")
    vertex_to_team = solve_assignment(nodes, adj)
    team_country = {n["id"]: n["country"] for n in nodes}

    # Count how many matches violate the strict rule. For each team T and foreign
    # country C where T has k > 2 opponents of C, the EXCESS (k - 2) matches are
    # the "would-be violators" under strict enforcement. We pick them canonically
    # by opponent-vertex id ascending.
    violations = set()
    for v in range(N):
        tv = vertex_to_team[v]
        cv = team_country[tv]
        opp_by_country = defaultdict(list)
        for u in adj[v]:
            opp_by_country[team_country[vertex_to_team[u]]].append(u)
        for country, opps in opp_by_country.items():
            if country == cv:
                for u in opps:
                    violations.add(frozenset({v, u}))
            if len(opps) > MAX_SAME_COUNTRY_STRICT:
                opps_sorted = sorted(opps)
                for u in opps_sorted[MAX_SAME_COUNTRY_STRICT:]:
                    violations.add(frozenset({v, u}))

    n_edges = sum(len(a) for a in adj.values()) // 2
    print(f"Total matches: {n_edges}")
    print(f"Matches needing the small country-rule relaxation (excess-only count): {len(violations)}")

    (OUT / "08_cpsat_assignment.json").write_text(json.dumps({
        "generators": sorted(GENS),
        "n_matches": n_edges,
        "n_violations_strict": len(violations),
        "max_same_country_relaxed": MAX_SAME_COUNTRY_RELAXED,
        "max_same_country_strict": MAX_SAME_COUNTRY_STRICT,
        "seed": SEED,
    }, indent=2))
    print(f"\nwrote {OUT / '08_cpsat_assignment.json'}")


if __name__ == "__main__":
    main()
