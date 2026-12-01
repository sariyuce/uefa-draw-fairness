"""Which of the 443 pot-legal census designs are Cayley graphs?

  python3 code/cayley_all.py --procs 88 --out out/census/cayley_all.json [--groups Z36,D18] [--limit k]
Every 8-regular Cayley graph on 36 vertices is Cay(G, S) for one of the 14 groups G of order 36 (uecl.groups36) and an
inverse-closed set S of 8 non-identity elements. There are 1,012,112 such pairs (G, S) in all. For each pair we build the graph,
compute a canonical certificate (pynauty; two graphs are isomorphic iff their certificates agree) and look it up among the
certificates of the 443 designs of web/data/designs-ucl-all.json. A design is a Cayley graph exactly when some (G, S) matches.
Without pynauty (a local smoke test) a Weisfeiler-Leman hash plus networkx isomorphism stands in for the certificate."""
from __future__ import annotations
import argparse, itertools, json, sys, time
from collections import defaultdict
from math import comb
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import networkx as nx  # noqa: E402
import uecl  # noqa: E402

try:
    import pynauty
except ImportError:
    pynauty = None

DESIGNS = json.load(open(ROOT / "web/data/designs-ucl-all.json"))
GRP = {}
CERT = {}


def graph_of(edges):
    G = nx.Graph(); G.add_nodes_from(range(36)); G.add_edges_from(edges); return G


def certificate(G):
    if pynauty is not None:
        return pynauty.certificate(pynauty.Graph(36, adjacency_dict={v: list(G[v]) for v in G}))
    return nx.weisfeiler_lehman_graph_hash(G, iterations=5)


def init():
    for g in uecl.groups36():
        GRP[g.name] = (g.T.tolist(), [int(x) for x in g.inv], g.e, g.n)
    for x in DESIGNS:
        e = x["edges"]
        G = graph_of(zip(e[0::2], e[1::2]))
        assert G.number_of_edges() == 144 and all(d == 8 for _, d in G.degree())
        CERT.setdefault(certificate(G), []).append((x["id"], G))


def work(job):
    name, S = job
    T, inv, e, n = GRP[name]
    G = nx.Graph(); G.add_nodes_from(range(n))
    for a in range(n):
        for s in S:
            G.add_edge(a, T[a][s])                                   # a -- a*s (S is inverse-closed)
    if G.number_of_edges() != 144:
        return None
    c = certificate(G)
    for did, H in CERT.get(c, []):
        if pynauty is not None or nx.is_isomorphic(G, H):
            return did, name, list(S)
    return None


def connection_sets(name):
    T, inv, e, n = GRP[name]
    I = [i for i in range(n) if i != e and inv[i] == i]
    P = sorted({min(i, inv[i]) for i in range(n) if i != e and inv[i] != i})
    for b in range(0, 5):
        a = 8 - 2 * b
        if a > len(I) or b > len(P):
            continue
        for ci in itertools.combinations(I, a):
            for cp in itertools.combinations(P, b):
                yield name, tuple(ci) + tuple(x for p in cp for x in (p, inv[p]))


def tasks(names, limit):
    k = 0
    for nm in names:
        for t in connection_sets(nm):
            yield t
            k += 1
            if limit and k >= limit:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--groups", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "out/census/cayley_all.json"))
    a = ap.parse_args()
    init()
    names = a.groups.split(",") if a.groups else [g.name for g in uecl.groups36()]
    total = 0
    for nm in names:
        T, inv, e, n = GRP[nm]
        I = sum(1 for i in range(n) if i != e and inv[i] == i); P = (n - 1 - I) // 2
        total += sum(comb(I, 8 - 2 * b) * comb(P, b) for b in range(5) if 8 - 2 * b <= I and b <= P)
    print(len(DESIGNS), "designs;", total, "connection sets;", "pynauty" if pynauty else "networkx fallback", flush=True)
    found = defaultdict(list)
    t0 = time.time(); done = 0
    with Pool(a.procs, initializer=init) as p:
        for r in p.imap_unordered(work, tasks(names, a.limit), chunksize=300):
            done += 1
            if r:
                found[r[0]].append((r[1], r[2]))
            if done % 100000 == 0:
                print(done, round(time.time() - t0), "s", len(found), "designs matched", flush=True)
    out = {"tested": done, "seconds": round(time.time() - t0), "pynauty": pynauty is not None, "designs": {}}
    for x in DESIGNS:
        m = found.get(x["id"], [])
        out["designs"][x["id"]] = {"name": x["name"], "triangle_free": x["triangle_free"], "cayley": bool(m), "n_matches": len(m),
                                   "groups": sorted({g for g, _ in m}), "first": m[0] if m else None}
    Path(a.out).write_text(json.dumps(out))
    cay = [k for k, v in out["designs"].items() if v["cayley"]]
    print(len(cay), "of", len(DESIGNS), "designs are Cayley graphs; not Cayley:", [v["name"] for v in out["designs"].values() if not v["cayley"]][:50])


if __name__ == "__main__":
    main()
