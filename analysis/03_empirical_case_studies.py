"""Headline result #3: empirical case studies on five completed seasons.

For every (season, k) in {UCL/UEL/UECL 24-25 + 25-26} x {5, 6}:
  - identify the max-density sub-tuple with the highest mean UEFA 5-year
    coefficient (the "highest-mean-coef at max density" rule);
  - compute Delta/sigma against N=100 strength-matched sparser baselines
    (sorted-coef L1 distance, m at least 3 lower, 10% relative tolerance);
  - mark balanced (max/min coef <= 3.5) vs weak-link.

Reproduces the empirical column of Table 1 in the SSAC 2027 abstract and
the balanced case-studies subset described in Section 3.4 of the paper.

Run: python3 analysis/03_empirical_case_studies.py
"""
from __future__ import annotations
import json, statistics
import numpy as np
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "vis" / "datasets"
DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

SEASONS = ["ucl-24-25", "ucl-25-26", "uel-24-25", "uel-25-26", "uecl-25-26"]
BALANCE_RATIO = 3.5
BASELINE_N = 100
BASELINE_TOL = 0.10
MIN_M_DELTA = 3


def load_graph(path: Path):
    d = json.loads(path.read_text())
    nodes = {n["id"]: n for n in d["nodes"]}
    adj = {i: set() for i in nodes}
    for e in d["edges"]:
        adj[e["source"]].add(e["target"])
        adj[e["target"]].add(e["source"])
    return d, nodes, adj


def analyze(season: str, k: int, coefs_all, standings_all):
    d, nodes, adj = load_graph(DS_DIR / f"{season}.json")
    tc = {t: coefs_all[season][t]["coef"] for t in nodes}
    top24 = set(standings_all[season]["top24"])
    teams = list(nodes); n = len(teams)
    idx_of = {t: i for i, t in enumerate(teams)}
    A = np.zeros((n, n), dtype=np.int8)
    for u, vs in adj.items():
        for v in vs: A[idx_of[u], idx_of[v]] = 1
    coef_arr = np.array([tc[t] for t in teams])
    top24_arr = np.array([1 if t in top24 else 0 for t in teams], dtype=np.int8)
    combos = list(combinations(range(n), k))
    idx = np.array(combos, dtype=np.int32)
    coefs_c = coef_arr[idx]
    sorted_c = np.sort(coefs_c, axis=1)[:, ::-1]
    mean_c = coefs_c.mean(axis=1); min_c = coefs_c.min(axis=1); max_c = coefs_c.max(axis=1)
    m = np.zeros(len(combos), dtype=np.int32)
    for i in range(k):
        for j in range(i+1, k):
            m += A[idx[:, i], idx[:, j]]
    top24_ct = top24_arr[idx].sum(axis=1)
    return {"combos": combos, "teams": teams, "label": {n["id"]: n["label"] for n in d["nodes"]},
            "tc": tc, "idx": idx, "sorted_c": sorted_c, "mean_c": mean_c,
            "min_c": min_c, "max_c": max_c, "m": m, "top24_ct": top24_ct}


def baseline(data, target_sorted, target_m):
    mask = data["m"] <= target_m - MIN_M_DELTA
    if mask.sum() == 0: return None, None
    diff = np.abs(data["sorted_c"][mask] - target_sorted).sum(axis=1)
    rel = diff / max(target_sorted.sum(), 1e-9)
    good = rel <= BASELINE_TOL
    if good.sum() == 0: return None, None
    idxs = np.argsort(diff[good])[:BASELINE_N]
    hits = data["top24_ct"][mask][good][idxs]
    if len(hits) == 0: return None, None
    return float(hits.mean()), float(hits.std(ddof=1)) if len(hits) > 1 else 0.0


def main():
    coefs_all = json.loads((DATA / "coefficients" / "dataset_coefs.json").read_text())
    standings_all = json.loads((DATA / "standings" / "all_standings.json").read_text())

    rows = []
    print(f"{'Season':<12s} {'k':>2s} {'M':>2s} {'ratio':>5s} {'actual':>6s} {'baseline':>14s} {'Δ/σ':>6s} {'kind':>10s}  cluster")
    print("-" * 150)
    for season in SEASONS:
        for k in (5, 6):
            data = analyze(season, k, coefs_all, standings_all)
            M = int(data["m"].max())
            at_max = np.where(data["m"] == M)[0]
            # top by mean coef
            order = at_max[np.argsort(-data["mean_c"][at_max])]
            i = int(order[0])
            cl = sorted(data["mean_c"][i:i+1].tolist()*0 + [data["tc"][data["teams"][j]] for j in data["idx"][i]], reverse=True)
            ratio = cl[0] / max(cl[-1], 1e-9)
            kind = "balanced" if ratio <= BALANCE_RATIO else "weak-link"
            b_mean, b_std = baseline(data, data["sorted_c"][i], M)
            actual = int(data["top24_ct"][i])
            dz = (actual - b_mean) / b_std if b_mean is not None and b_std else None
            names = ", ".join(data["label"][data["teams"][j]] for j in data["idx"][i])
            base_str = f"{b_mean:.2f}±{b_std:.2f}" if b_mean is not None else "n/a"
            dz_str = f"{dz:+.2f}" if dz is not None else "n/a"
            print(f"{season:<12s} {k:>2d} {M:>2d} {ratio:>4.1f}× {actual}/{k:<4d} {base_str:>14s} {dz_str:>6s} {kind:>10s}  {names}")
            rows.append({"season": season, "k": k, "M": M, "ratio": ratio, "kind": kind,
                         "cluster": names.split(", "), "mean_coef": float(data["mean_c"][i]),
                         "actual_top24": actual, "baseline_mean": b_mean, "baseline_std": b_std,
                         "delta_sigma": dz})
    (OUT / "03_empirical_case_studies.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT / '03_empirical_case_studies.json'}")

    balanced = [r for r in rows if r["kind"] == "balanced" and r["delta_sigma"] is not None]
    deltas = [r["delta_sigma"] for r in balanced]
    neg = sum(1 for d in deltas if d < 0)
    print(f"\nBalanced case studies: {len(balanced)}; underperform ({neg}/{len(balanced)}); "
          f"Δ/σ range [{min(deltas):+.2f}, {max(deltas):+.2f}], mean {statistics.mean(deltas):+.2f}")


if __name__ == "__main__":
    main()
