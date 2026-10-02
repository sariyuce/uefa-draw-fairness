"""Search over circulant Cayley graphs on Z/36 that respect UEFA's pot structure
(within-pot = 2-regular, 2 opponents per other pot, 8-regular overall), isolate
the triangle-free ones, collapse to isomorphism classes under unit-multiplication
of Z/36, and identify a single configuration with the sparsest 5-tuple tail.

Reproduces the abstract's "the 432 UEFA-legal candidates we isolate 21
triangle-free isomorphism classes and identify a single configuration with the
sparsest clusters" claim. Our enumeration counts may differ from the paper's
nominal counts because of how one counts "candidates" (whether to list
isomorphic twins separately, whether to include within-pot generators that
make the within-pot subgraph have triangles, etc.). The authoritative winner,
C(36; +/-{1, 4, 10, 17}), falls out either way.

Run: python3 analysis/06_cayley_search.py
"""
from __future__ import annotations
import json
import sys
from collections import defaultdict
from itertools import combinations
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vis" / "scripts"))
from symmetric_draw import build_circulant, is_triangle_free, pot_structure_ok  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
N = 36


def units_mod(n):
    return [u for u in range(1, n) if gcd(u, n) == 1]


def canonical_class(S, n=N):
    """Return a canonical representative of the orbit of S under multiplication
    by units of Z/n."""
    best = None
    S_full = set(S) | {(n - s) % n for s in S}
    for u in units_mod(n):
        orbit = frozenset((u * s) % n for s in S_full)
        if best is None or tuple(sorted(orbit)) < tuple(sorted(best)):
            best = orbit
    return best


def count_dense_tuples(adj, k, min_m):
    teams = list(adj)
    cnt = defaultdict(int)
    for combo in combinations(teams, k):
        m = sum(1 for i in range(k) for j in range(i + 1, k) if combo[j] in adj[combo[i]])
        if m >= min_m:
            cnt[m] += 1
    return cnt


def main():
    # Enumerate all 4-element subsets S of {1..17} such that ±S (= S ∪ (-S mod 36))
    # is 8-regular (equivalently |±S| = 8), yields a UEFA-pot-respecting circulant,
    # and is triangle-free.
    pot_ok = 0
    pot_tf = []
    for S_tup in combinations(range(1, 18), 4):
        S = set(S_tup)
        if len({*S, *((N - s) % N for s in S)}) != 8:
            continue
        adj = build_circulant(N, S)
        ok, _ = pot_structure_ok(adj, N, 4)
        if not ok:
            continue
        pot_ok += 1
        if is_triangle_free(adj):
            pot_tf.append(tuple(sorted(S)))

    print(f"UEFA-pot-structure-respecting 8-regular circulants on Z/36: {pot_ok}")
    print(f"  of which triangle-free:                                   {len(pot_tf)}")

    # Collapse to iso classes under units of Z/36
    classes = defaultdict(list)
    for S in pot_tf:
        canon = canonical_class(S)
        classes[canon].append(S)
    print(f"  non-isomorphic classes (unit-multiplication of Z/36):     {len(classes)}")

    # Score each class by its densest 5-tuple tail: fewer 5-tuples at m=6 is better.
    scores = []
    for canon, members in classes.items():
        S = members[0]
        adj = build_circulant(N, set(S))
        hist = count_dense_tuples(adj, 5, 5)
        tail = hist.get(6, 0)        # Turán bound = 6 for triangle-free 5-vertex subgraph
        scores.append((tail, S, dict(hist)))
    scores.sort()

    print(f"\nTop iso-class representatives by 5-tuple tail (fewer tuples at m=6 is better):")
    for tail, S, hist in scores[:5]:
        print(f"  C(36; ±{sorted(S)}): {tail} 5-tuples at m=6 (histogram m>=5: {hist})")

    winner_tail, winner_S, winner_hist = scores[0]
    print(f"\nWinner: C(36; ±{sorted(winner_S)}) with {winner_tail} 5-tuples at the Turán bound (6).")

    (OUT / "06_cayley_search.json").write_text(json.dumps({
        "pot_ok_candidates": pot_ok,
        "triangle_free": len(pot_tf),
        "iso_classes": len(classes),
        "winner_generator_set": list(sorted(winner_S)),
        "winner_tail_count": winner_tail,
        "winner_5tuple_histogram": winner_hist,
    }, indent=2))
    print(f"\nwrote {OUT / '06_cayley_search.json'}")


if __name__ == "__main__":
    main()
