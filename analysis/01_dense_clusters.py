"""Headline result #1: dense clusters recur in every completed and upcoming
league-phase draw.

For every dataset (eight draws across UCL/UEL/UECL, 2024/25-2026/27), enumerate
all 5- and 6-team sub-tuples and print the max observed density together with
the number of tuples attaining it.

Reproduces Table 1 of the SSAC 2027 abstract (columns M_5 and M_6).

Run: python3 analysis/01_dense_clusters.py
"""
from __future__ import annotations
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "vis" / "datasets"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

DATASETS = [
    "ucl-24-25", "ucl-25-26", "ucl-26-27",
    "uel-24-25", "uel-25-26", "uel-26-27",
    "uecl-25-26", "uecl-26-27",
]


def load_adj(path: Path):
    d = json.loads(path.read_text())
    nodes = {n["id"]: n for n in d["nodes"]}
    adj = {i: set() for i in nodes}
    for e in d["edges"]:
        adj[e["source"]].add(e["target"])
        adj[e["target"]].add(e["source"])
    return d, nodes, adj


def internal(combo, adj):
    return sum(1 for i in range(len(combo)) for j in range(i+1, len(combo)) if combo[j] in adj[combo[i]])


def densest(adj, k: int):
    teams = list(adj); best = -1; result = []
    for combo in combinations(teams, k):
        m = internal(combo, adj)
        if m > best:
            best = m; result = [list(combo)]
        elif m == best:
            result.append(list(combo))
    return best, result


def main() -> None:
    rows = []
    print(f"{'Dataset':<12s}  {'M5 (n)':>10s}  {'M6 (n)':>10s}  example densest 5-tuple")
    print("-" * 95)
    for name in DATASETS:
        d, nodes, adj = load_adj(DS_DIR / f"{name}.json")
        label = {n["id"]: n["label"] for n in d["nodes"]}
        m5, t5 = densest(adj, 5)
        m6, t6 = densest(adj, 6)
        example = ", ".join(label[t] for t in t5[0])
        print(f"{name:<12s}  {m5:>2d} ({len(t5):>4d})  {m6:>2d} ({len(t6):>4d})  {example}")
        rows.append({"dataset": name, "max_m5": m5, "n_m5": len(t5),
                     "max_m6": m6, "n_m6": len(t6),
                     "sample_5tuple": [label[t] for t in t5[0]],
                     "sample_6tuple": [label[t] for t in t6[0]]})
    (OUT / "01_dense_clusters.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT / '01_dense_clusters.json'}")


if __name__ == "__main__":
    main()
