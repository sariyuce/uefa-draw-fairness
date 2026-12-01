"""Local-sparsity metrics for every triangle-free, pot-legal vertex-transitive graph
on 36 vertices (33 graphs: 21 circulant classes + 12 others), with a circulant name
where one exists. Output: out/census/design_metrics.json, sorted sparsest first.
"""
import json
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import networkx as nx  # noqa: E402

from census_screen import graph6_edges  # noqa: E402
import numpy as np  # noqa: E402

from core import clusters, metrics  # noqa: E402

OUT = HERE.parent / "out" / "census"


def circulant(gens):
    return sorted({(min(i, (i + s) % 36), max(i, (i + s) % 36)) for i in range(36) for s in gens})


def work(rec):
    n, edges = graph6_edges(rec["g6"])
    m = metrics.all_metrics(n, edges)
    m["id"] = rec["id"]
    m["cycles"] = {str(k): v for k, v in m["cycles"].items()}
    return m


if __name__ == "__main__":
    graphs = [r for r in json.loads((OUT / "screen.json").read_text())
              if r["pots"] == "FEASIBLE" and r["triangles"] == 0]
    with Pool(8) as pool:
        ms = pool.map(work, graphs)
    # name the circulants: lexicographically smallest generator set of each class
    def spectrum(edges):
        return tuple(np.round(np.linalg.eigvalsh(clusters.adjacency(36, edges).astype(float)), 6))

    G = {r["id"]: graph6_edges(r["g6"])[1] for r in graphs}
    spec = {i: spectrum(e) for i, e in G.items()}
    for gens in combinations(range(1, 18), 4):
        e = circulant(gens)
        if len(e) != 144 or clusters.triangles(clusters.adjacency(36, e)):
            continue
        sp = spectrum(e)
        for m in ms:
            if "circulant" not in m and spec[m["id"]] == sp \
                    and nx.is_isomorphic(nx.Graph(e), nx.Graph(G[m["id"]])):
                m["circulant"] = list(gens)
                break
    ms.sort(key=lambda m: (m["at_cap5"], m["cycles"]["4"], m["mutual_sd"]))
    (OUT / "design_metrics.json").write_text(json.dumps(ms))
    print(f"{'id':>5} {'circulant':<16} at_cap5 4cyc  cyc_unif cyc_wt  mut_sd mut_max biclq  max6")
    for m in ms:
        print(f"{m['id']:>5} {str(m.get('circulant', '-')):<16} {m['at_cap5']:>6} {m['cycles']['4']:>4} "
              f"{m['cyc_uniform']:>9} {m['cyc_weighted']:>7} {m['mutual_sd']:>6.2f} {m['mutual_max']:>5} "
              f"{m['biclique_total']:>6} {m['max6']:>4}")
