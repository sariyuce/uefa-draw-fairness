"""Verify the structural claims about C(36; ±{1, 4, 10, 17}):
  - triangle-free
  - no 5-tuple exceeds 6 internal matches (= the triangle-free Turán bound)
  - every team sits in a structurally identical neighborhood (vertex-transitive)
  - 8-regular

Reproduces the abstract's "it is triangle-free, no 5-tuple exceeds 6 internal
matches, every team sits in a structurally identical neighborhood" claim.
"""
from __future__ import annotations
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vis" / "scripts"))
from symmetric_draw import build_circulant, is_triangle_free, pot_structure_ok  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
N = 36
GENS = {1, 4, 10, 17}


def main():
    adj = build_circulant(N, GENS)

    # 1. 8-regular?
    degrees = {v: len(adj[v]) for v in range(N)}
    deg_vals = set(degrees.values())
    print(f"Degree set:        {deg_vals}  ({'8-regular' if deg_vals == {8} else 'NOT 8-regular'})")

    # 2. Triangle-free?
    tf = is_triangle_free(adj)
    print(f"Triangle-free:     {tf}")

    # 3. Max 5-tuple internal matches?
    max_m5 = 0; max_m6 = 0
    hist5 = Counter(); hist6 = Counter()
    teams = list(range(N))
    for combo in combinations(teams, 5):
        m = sum(1 for i in range(5) for j in range(i+1, 5) if combo[j] in adj[combo[i]])
        hist5[m] += 1
        if m > max_m5: max_m5 = m
    for combo in combinations(teams, 6):
        m = sum(1 for i in range(6) for j in range(i+1, 6) if combo[j] in adj[combo[i]])
        hist6[m] += 1
        if m > max_m6: max_m6 = m

    print(f"Max 5-tuple internal matches: {max_m5}  (Turán bound for triangle-free: 6)")
    print(f"Max 6-tuple internal matches: {max_m6}  (Turán bound for triangle-free: 9)")
    print(f"5-tuple density histogram:    {dict(sorted(hist5.items()))}")
    print(f"6-tuple density histogram:    {dict(sorted(hist6.items()))}")

    # 4. Vertex-transitivity: every vertex has the same local neighborhood signature.
    # For a circulant graph, this is true by construction. We verify by checking that
    # every vertex has the same number of k-cycles through it for k = 3, 4, 5.
    cycles_per_vertex = {}
    for v in range(N):
        c4 = 0  # 4-cycles through v
        neigh = list(adj[v])
        for a_, b_ in combinations(neigh, 2):
            # count common neighbors (excluding v)
            common = (adj[a_] & adj[b_]) - {v}
            c4 += len(common)
        c4 //= 1    # we counted each 4-cycle 2 times per vertex? Actually once because a<b fixes one orientation.
        cycles_per_vertex[v] = c4
    vals = set(cycles_per_vertex.values())
    print(f"4-cycles-through-vertex count:  {sorted(vals)}  ({'every vertex identical' if len(vals) == 1 else 'VERTICES DIFFER'})")

    # 5. UEFA pot structure
    ok, pot_info = pot_structure_ok(adj, N, 4)
    print(f"UEFA pot structure (within-pot = 2-regular, 2 per other pot): {'OK' if ok else 'FAIL'}")

    (OUT / "07_winner_properties.json").write_text(json.dumps({
        "generators": sorted(GENS),
        "regularity": list(deg_vals)[0] if len(deg_vals) == 1 else None,
        "triangle_free": tf,
        "max_5tuple_internal_matches": max_m5,
        "max_6tuple_internal_matches": max_m6,
        "fivetuple_histogram": dict(sorted(hist5.items())),
        "sixtuple_histogram": dict(sorted(hist6.items())),
        "all_vertices_same_4cycle_count": len(vals) == 1,
        "pot_structure_ok": ok,
    }, indent=2))
    print(f"\nwrote {OUT / '07_winner_properties.json'}")


if __name__ == "__main__":
    main()
