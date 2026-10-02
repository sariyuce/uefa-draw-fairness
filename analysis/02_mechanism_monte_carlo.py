"""Headline result #2: controlled Monte Carlo confirming the variance-of-minimum
mechanism.

For a toy cluster of k median-Elo teams embedded in the actual 2025/26 UCL
field, vary the within-cluster internal-match count m from 0 to C(k,2) and
measure:
  P_all(m)  = P(all k teams reach top-24)
  P_km1(m)  = P(at least k-1 of k teams reach top-24)

The variance-of-minimum story predicts the density penalty attaches to P_all
and vanishes under relaxation to P_km1. Reproduces the paper's 57% / 39%
numbers at k=6 / k=5.

Run: python3 analysis/02_mechanism_monte_carlo.py [--sims N]
"""
from __future__ import annotations
import argparse, json, random, statistics, sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vis" / "scripts"))
from sim_elo import fetch_elo_snapshot  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)


def match_points(elo_a, elo_b, rng):
    pa = 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400))
    r = rng.random()
    if r < pa * 0.85:            return (3, 0)
    if r < pa * 0.85 + (1 - pa) * 0.85: return (0, 3)
    return (1, 1)


def estimate_top24_threshold(elos_list, rng, n_sims=1000):
    thresholds = []
    for _ in range(n_sims):
        field_points = []
        for team_elo in elos_list:
            pts = 0
            opps = rng.sample([e for e in elos_list if e != team_elo], 8)
            for oe in opps:
                p, _ = match_points(team_elo, oe, rng)
                pts += p
            field_points.append(pts)
        field_points.sort(reverse=True)
        thresholds.append(field_points[23])
    return sum(thresholds) / len(thresholds)


def curve(k, cluster_elo, pool_other, threshold, rng, n_sims):
    all_pairs = list(combinations(range(k), 2))
    results = []
    for m in range(0, len(all_pairs) + 1):
        hits_all = hits_km1 = 0
        for _ in range(n_sims):
            pts = [0] * k
            # pick m internal pairs with no team exceeding 8 internal games
            for _try in range(50):
                internal = rng.sample(all_pairs, m)
                deg = [0] * k
                for i, j in internal:
                    deg[i] += 1; deg[j] += 1
                if max(deg) <= 8: break
            else:
                continue
            for i, j in internal:
                pa, pb = match_points(cluster_elo, cluster_elo, rng)
                pts[i] += pa; pts[j] += pb
            for i in range(k):
                n_ext = 8 - deg[i]
                opps = rng.sample(pool_other, n_ext)
                for oe in opps:
                    p, _ = match_points(cluster_elo, oe, rng)
                    pts[i] += p
            advanced = sum(1 for p in pts if p >= threshold)
            if advanced == k:    hits_all += 1
            if advanced >= k - 1: hits_km1 += 1
        results.append((m, hits_all / n_sims, hits_km1 / n_sims))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=20000, help="Monte Carlo samples per m-value")
    args = ap.parse_args()

    rng = random.Random(42)
    elo = fetch_elo_snapshot("2025-08-01")
    elos = sorted(elo.values())
    median = elos[len(elos) // 2]
    pool_other = [e for e in elos if e != median]

    threshold = estimate_top24_threshold(elos, rng, 1000)
    print(f"Estimated top-24 threshold: {threshold:.2f} points\n")

    all_curves = {}
    for k in (5, 6):
        print(f"=== k = {k} ===")
        print(f"{'m':>3s}  {'P_all':>8s}  {'P_>=k-1':>8s}")
        results = curve(k, median, pool_other, threshold, rng, args.sims)
        all_curves[k] = results
        for m, p_all, p_km1 in results:
            print(f"{m:>3d}  {p_all*100:>7.2f}%  {p_km1*100:>7.2f}%")
        p_all_vals = [r[1] for r in results]
        p_km1_vals = [r[2] for r in results]
        rel_all = (p_all_vals[0] - p_all_vals[-1]) / p_all_vals[0]
        rel_km1 = (p_km1_vals[0] - p_km1_vals[-1]) / p_km1_vals[0]
        print(f"Relative drop (m=0 to m={results[-1][0]}): P_all {rel_all*100:.0f}%, P_>=k-1 {rel_km1*100:.0f}%")
        print()

    (OUT / "02_mechanism_monte_carlo.json").write_text(json.dumps({
        "threshold": threshold,
        "sims": args.sims,
        "curves": {str(k): [(m, p1, p2) for m, p1, p2 in v] for k, v in all_curves.items()},
    }, indent=2))
    print(f"wrote {OUT / '02_mechanism_monte_carlo.json'}")


if __name__ == "__main__":
    main()
