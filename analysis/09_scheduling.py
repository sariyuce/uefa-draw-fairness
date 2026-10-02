"""Verify that C(36; +/-{1, 4, 10, 17}) is class-1 (8-edge-colorable),
so its 144 matches split into 8 matchdays of 18 matches each with every team
playing once per matchday.

Reproduces the abstract's "the 8-matchday schedule is feasible by construction"
claim. The verification is by CP-SAT: we ask whether a proper edge-colouring
with 8 colours exists. If yes, the graph is class-1.
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from pathlib import Path

from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vis" / "scripts"))
from symmetric_draw import build_circulant  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

N = 36
GENS = {1, 4, 10, 17}


def main():
    adj = build_circulant(N, GENS)

    edges = []
    for u in range(N):
        for v in adj[u]:
            if u < v:
                edges.append((u, v))
    assert len(edges) == 144, f"expected 144 edges, got {len(edges)}"

    # CP-SAT: proper edge-colouring with K=8 colours.
    K = 8
    model = cp_model.CpModel()
    colour = [model.NewIntVar(0, K - 1, f"c{i}") for i in range(len(edges))]
    inc = {v: [] for v in range(N)}
    for i, (u, v) in enumerate(edges):
        inc[u].append(i); inc[v].append(i)
    for es in inc.values():
        model.AddAllDifferent([colour[i] for i in es])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 60.0
    solver.parameters.random_seed = 42
    status = solver.Solve(model)
    chi_1 = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)

    if chi_1:
        colour_vals = [solver.Value(c) for c in colour]
        sizes = Counter(colour_vals)
        print(f"CP-SAT: an 8-edge-colouring exists -> C(36; +/-{sorted(GENS)}) is CLASS-1.")
        print(f"Matchday sizes (18 matches each, 8 matchdays): {sorted(sizes.values(), reverse=True)}")
        print(f"Interpretation: the 144 matches split into 8 matchdays of 18 matches each,")
        print(f"and every team plays exactly once per matchday.")
    else:
        print(f"CP-SAT could not find an 8-edge-colouring (status {status}).")
        print(f"The graph may be class-2 (chromatic index 9).")

    (OUT / "09_scheduling.json").write_text(json.dumps({
        "generators": sorted(GENS),
        "n_edges": len(edges),
        "degree": 8,
        "is_class_1_by_cpsat": chi_1,
    }, indent=2))
    print(f"\nwrote {OUT / '09_scheduling.json'}")


if __name__ == "__main__":
    main()
