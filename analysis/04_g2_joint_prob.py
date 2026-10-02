"""Headline result: joint P(all 5 of G2 cluster reach top-24) under the actual
2025/26 UCL fixtures, with Elo-weighted outcomes, versus a strength-matched
baseline of 5-tuples with similar per-team Elos but drawn at the typical
~2 internal matches.

Reproduces the abstract's "1.4% versus 4.2%" number.

Run: python3 analysis/04_g2_joint_prob.py [--sims N]
"""
from __future__ import annotations
import argparse, json, random, statistics, sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vis" / "scripts"))
from sim_elo import simulate, load_dataset, fetch_elo_snapshot, joint_advance  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

G2 = ["napoli", "benfica", "chelsea", "ajax", "qarabag"]
BASELINE_N = 200
BASELINE_TOL = 0.03
BASELINE_INTERNAL_CAP = 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=10000)
    args = ap.parse_args()

    ds = load_dataset()
    elo = fetch_elo_snapshot("2025-08-01")
    teams = [n["id"] for n in ds["nodes"]]
    missing = [t for t in teams if t not in elo]
    if missing:
        sys.exit(f"missing Elo for: {missing}")

    print(f"Running {args.sims} Monte Carlo simulations of the actual UCL 25-26 draw...")
    res = simulate(ds, elo, args.sims, seed=42)
    ranks = res["ranks"]

    g2_joint = joint_advance(ranks, G2, 24)
    print(f"G2 cluster (Napoli, Benfica, Chelsea, Ajax, Qarabag): joint P(all 5 top-24) = {g2_joint*100:.2f}%")

    # Strength-matched baseline: 5-tuples whose total Elo is within ±3% of G2's,
    # AND whose actual internal-match count in the real draw is at most 2.
    g2_elo = sum(elo[t] for t in G2)
    lo, hi = g2_elo * (1 - BASELINE_TOL), g2_elo * (1 + BASELINE_TOL)
    adj = {t: set() for t in teams}
    for e in ds["edges"]:
        adj[e["source"]].add(e["target"]); adj[e["target"]].add(e["source"])
    def internal(combo):
        return sum(1 for i in range(5) for j in range(i+1, 5) if combo[j] in adj[combo[i]])

    rng = random.Random(42)
    picked = []; tries = 0
    while len(picked) < BASELINE_N and tries < 100000:
        tries += 1
        g = tuple(rng.sample(teams, 5))
        if not (lo <= sum(elo[t] for t in g) <= hi):
            continue
        if internal(g) > BASELINE_INTERNAL_CAP:
            continue
        picked.append(g)

    baseline_joints = [joint_advance(ranks, list(g), 24) for g in picked]
    base_mean = statistics.mean(baseline_joints) if baseline_joints else float("nan")
    base_std  = statistics.stdev(baseline_joints) if len(baseline_joints) > 1 else 0.0

    print(f"Strength-matched baseline (±3% total Elo, ≤{BASELINE_INTERNAL_CAP} internal matches, N={len(picked)}):")
    print(f"  mean joint P(all 5 top-24) = {base_mean*100:.2f}%  (stdev {base_std*100:.2f}%)")

    reduction = (base_mean - g2_joint) / base_mean * 100 if base_mean > 0 else 0
    print(f"\nRelative reduction (G2 vs baseline): {reduction:.0f}%")

    (OUT / "04_g2_joint_prob.json").write_text(json.dumps({
        "g2_cluster": G2, "n_sims": args.sims,
        "g2_joint_p_top24": g2_joint,
        "baseline_n": len(picked),
        "baseline_mean": base_mean,
        "baseline_std": base_std,
        "relative_reduction_pct": reduction,
    }, indent=2))
    print(f"\nwrote {OUT / '04_g2_joint_prob.json'}")


if __name__ == "__main__":
    main()
