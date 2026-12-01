"""Which of the 443 pot-legal census designs are circulants, and with which generators?

  python3 code/circulant_ids.py   ->  out/census/circulant_ids.json   {"census-<id>": [s1, s2, s3, s4], ...}
A design is the circulant C36(s1..s4) if it is isomorphic to it; candidates are filtered by the adjacency spectrum, then
decided by an isomorphism test (networkx VF2). The design finder shows circulants in the circulant layout."""
import json, sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def spec(adj):
    return tuple(np.round(np.linalg.eigvalsh(adj.astype(float)), 5))


def main():
    des = json.loads((ROOT / "web/data/designs-ucl-all.json").read_text())
    circ = defaultdict(list)
    for S in combinations(range(1, 18), 4):
        e = {(min(i, (i + s) % 36), max(i, (i + s) % 36)) for i in range(36) for s in S for s in (s, -s)}
        if len(e) != 144:
            continue
        A = np.zeros((36, 36), dtype=np.uint8)
        for u, v in e:
            A[u, v] = A[v, u] = 1
        circ[spec(A)].append((S, nx.Graph(sorted(e))))
    out = {}
    for d in des:
        ed = d["edges"]
        e = list(zip(ed[0::2], ed[1::2]))
        A = np.zeros((36, 36), dtype=np.uint8)
        for u, v in e:
            A[u, v] = A[v, u] = 1
        G = nx.Graph(e)
        for S, H in circ.get(spec(A), []):
            if nx.is_isomorphic(G, H):
                out[d["id"]] = list(S)
                break
    (ROOT / "out/census").mkdir(parents=True, exist_ok=True)
    (ROOT / "out/census/circulant_ids.json").write_text(json.dumps(out))
    print(len(out), "circulants among", len(des), "designs", flush=True)


if __name__ == "__main__":
    main()
