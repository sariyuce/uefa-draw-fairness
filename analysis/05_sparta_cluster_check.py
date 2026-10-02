"""Headline result: the 2024/25 UCL Sparta cluster
(Leverkusen, Atletico, Feyenoord, Salzburg, Sparta Prague; 9 of 10
internal pairings) had 4 of 5 teams top-24 by UEFA 5-year coefficient
going into the season; the actual end-of-season outcome was 3 of 5,
with Salzburg (pre-season rank 23) missing.

Reproduces the abstract's "Salzburg missed, the extra failure the
cluster predicts" claim.

Run: python3 analysis/05_sparta_cluster_check.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"

CLUSTER = ["bayer-leverkusen", "atletico-madrid", "feyenoord",
           "red-bull-salzburg", "sparta-prague"]


def main() -> None:
    coefs = json.loads((DATA / "coefficients" / "dataset_coefs.json").read_text())["ucl-24-25"]
    standings = json.loads((DATA / "standings" / "all_standings.json").read_text())["ucl-24-25"]
    d = json.loads((ROOT / "vis" / "datasets" / "ucl-24-25.json").read_text())
    labels = {n["id"]: n["label"] for n in d["nodes"]}

    # Rank all 36 teams by coefficient (descending)
    teams = [n["id"] for n in d["nodes"]]
    ranked = sorted(teams, key=lambda t: -coefs[t]["coef"])
    rank_of = {t: i + 1 for i, t in enumerate(ranked)}
    top24 = set(standings["top24"])

    print(f"{'Team':<22s}  coef    rank   top-24 by coef   top-24 actual")
    print("-" * 75)
    top24_pre = 0; top24_actual = 0
    for t in CLUSTER:
        r = rank_of[t]
        c = coefs[t]["coef"]
        pre = r <= 24
        act = t in top24
        if pre: top24_pre += 1
        if act: top24_actual += 1
        print(f"  {labels[t]:<20s}  {c:5.1f}   {r:>3d}       {'YES' if pre else ' no':>6s}          {'YES' if act else ' no':>6s}")

    print()
    print(f"Pre-season (by UEFA 5-year coefficient): {top24_pre}/5 teams were top-24")
    print(f"End-of-season (actual standings):        {top24_actual}/5 teams made top-24")
    print()
    missed_pre = [t for t in CLUSTER if rank_of[t] <= 24 and t not in top24]
    for t in missed_pre:
        print(f"  Pre-season top-24 team that MISSED: {labels[t]} (coef rank {rank_of[t]}) -- the extra failure the cluster predicts.")

    (Path(__file__).resolve().parent / "out" / "05_sparta_cluster_check.json").write_text(json.dumps({
        "cluster": CLUSTER,
        "cluster_labels": [labels[t] for t in CLUSTER],
        "per_team": [{"id": t, "label": labels[t], "coef": coefs[t]["coef"],
                      "coef_rank": rank_of[t], "top24_pre_by_coef": rank_of[t] <= 24,
                      "top24_actual": t in top24} for t in CLUSTER],
        "top24_pre": top24_pre, "top24_actual": top24_actual,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
