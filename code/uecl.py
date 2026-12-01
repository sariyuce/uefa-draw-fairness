"""Conference League (UECL): six pots of six, one opponent from every pot, six matches per team.

  python3 code/uecl.py design            Cayley designs on Z18 x Z2 with pots = cosets of <(3,0)>
  python3 code/uecl.py seat              seat the real UECL fields on the chosen design (strict rules)
  python3 code/uecl.py draws --draws 500 UEFA-style draws of the real UECL fields, with and without the cap
  python3 code/uecl.py groups            connection sets with one element per coset of every normal subgroup of
                                         order 6, on all 14 groups of order 36 (~7 min on 8 cores); --draft-groups
                                         restricts to the earlier draft's Z36, Z12xZ3, Z6xZ6, Z18xZ2, D18 (~4.5 min)
Output: out/uecl/{design,seat,draws}.json; groups -> out/uecl/groups.json

Why not a circulant on Z36 with residue pots? Pots would be residues mod 6, and each team needs one
opponent per residue class. A connection set S = -S then needs exactly one element in residue 3, and that
element must be its own inverse; the only involution of Z36 is 18, which lies in residue 0. So no such
circulant exists (checked below as well), and we use the group Z18 x Z2, which has more involutions.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from itertools import combinations, product
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

from core import clusters, fields, rules  # noqa: E402
from core.uefa import uefa_draw  # noqa: E402

OUT = HERE.parent / "out" / "uecl"
REAL = ["uecl-24-25", "uecl-25-26", "uecl-26-27"]
OLD_DRAFT_S = [(1, 0), (2, 1), (9, 0), (9, 1), (16, 1), (17, 0)]   # construction of the earlier draft
# UEFA's prohibited clashes between associations (pairs that may not be drawn together)
BANNED = [("Armenia", "Azerbaijan"), ("Gibraltar", "Spain"), ("Kosovo", "Bosnia and Herzegovina"),
          ("Kosovo", "Serbia"), ("Kosovo", "Russia"), ("Russia", "Ukraine"), ("Belarus", "Ukraine")]


# --------------------------------------------------------------------------- group Z18 x Z2
ELEMS = [(a, b) for b in range(2) for a in range(18)]
IDX = {g: i for i, g in enumerate(ELEMS)}


def add(g, h):
    return ((g[0] + h[0]) % 18, (g[1] + h[1]) % 2)


def neg(g):
    return ((-g[0]) % 18, g[1])


def pot_of(g):
    """Cosets of H = <(3,0)>: six pots of six, labelled 0..5 by (a mod 3, b)."""
    return (g[0] % 3) + 3 * g[1]


def cayley_edges(S):
    return sorted({(min(IDX[g], IDX[add(g, s)]), max(IDX[g], IDX[add(g, s)])) for g in ELEMS for s in S})


def connection_sets():
    """All symmetric S with exactly one element in every pot (coset)."""
    nonzero = [g for g in ELEMS if g != (0, 0)]
    by_pot = {p: [g for g in nonzero if pot_of(g) == p] for p in range(6)}
    out = set()
    for choice in product(*[by_pot[p] for p in range(6)]):
        S = set(choice)
        if all(neg(s) in S for s in S):
            out.add(tuple(sorted(S)))
    return sorted(out)


def metrics(edges, n=36):
    adj = clusters.adjacency(n, edges)
    e5 = clusters.internal_edges(adj, 5)
    d5 = int(e5.max())
    G = nx.Graph(edges)
    A = adj.astype(np.int64)
    A2 = A @ A                                    # common opponents of every pair
    tot4 = int((A2 * (A2 - 1) // 2)[np.triu_indices(n, 1)].sum() // 2)   # each 4-cycle counted by 2 pairs
    return {"triangles": int(clusters.triangles(adj)), "D5": d5, "at_D5": int((e5 == d5).sum()),
            "D6": int(clusters.max_density(adj, 6)), "four_cycles": tot4,
            "connected": nx.is_connected(G), "bipartite": nx.is_bipartite(G)}


def cmd_design(a):
    # Z36 with residue pots: show that no valid connection set exists
    z36 = []
    for S in combinations(range(1, 36), 6):
        if set(S) == {(-s) % 36 for s in S} and sorted(s % 6 for s in S) == list(range(6)):
            z36.append(S)
    sets = connection_sets()
    rows, classes = [], []
    for S in sets:
        e = cayley_edges(S)
        if len(e) != 108:
            continue
        m = metrics(e)
        if m["triangles"] or not m["connected"] or m["bipartite"]:
            continue
        G = nx.Graph(e)
        for c in classes:
            if nx.is_isomorphic(G, c["G"]):
                c["sets"].append(S)
                break
        else:
            classes.append({"G": G, "sets": [S], "m": m})
    for c in classes:
        rows.append({"S": [list(s) for s in c["sets"][0]], "n_sets": len(c["sets"]), **c["m"]})
    rows.sort(key=lambda r: (r["D5"], r["at_D5"], r["four_cycles"]))
    old = metrics(cayley_edges(OLD_DRAFT_S))
    best = rows[0]
    best_is_old = any(tuple(sorted(OLD_DRAFT_S)) in c["sets"] for c in classes
                      if [list(s) for s in c["sets"][0]] == best["S"])
    res = {"z36_residue_circulants": len(z36), "connection_sets": len(sets),
           "trifree_connected_nonbipartite_classes": len(rows), "classes": rows,
           "old_draft_S": [list(s) for s in OLD_DRAFT_S], "old_draft_metrics": old,
           "chosen": best, "chosen_is_old_draft_class": bool(best_is_old)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "design.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "classes"}, indent=1))


def chosen_edges():
    d = json.loads((OUT / "design.json").read_text())
    return cayley_edges([tuple(s) for s in d["chosen"]["S"]])


def cmd_seat(a):
    from census_assign import seat
    e = chosen_edges()
    out = {}
    for name in REAL:
        f, _ = fields.load_real(name)
        st, team_of = seat(36, e, f, cap=2, time_limit=120, r=1, banned=BANNED)
        rec = {"status": st, "max_assoc": max(f.assoc_sizes().values()), "associations": len(f.assoc_sizes())}
        if team_of:
            mapped = [(team_of[u], team_of[v]) for u, v in e]
            rec["violations"] = len(rules.violations(f, mapped, r=1, cap=2))
            pairs = {frozenset(p) for p in BANNED}
            rec["banned_clashes"] = sum(frozenset((f.assoc_names[f.assoc[a_]], f.assoc_names[f.assoc[b_]])) in pairs
                                        for a_, b_ in mapped)
            adj = clusters.adjacency(36, mapped)
            rec.update(D5=int(clusters.max_density(adj, 5)), triangles=int(clusters.triangles(adj)))
            rec["assignment"] = {f.names[team_of[v]]: list(ELEMS[v]) for v in range(36)}
        out[name] = rec
        print(name, {k: v for k, v in rec.items() if k != "assignment"}, flush=True)
    (OUT / "seat.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


def _one(job):
    name, seed, capped = job
    f, _ = fields.load_real(name)
    e = uefa_draw(f, random.Random(seed), no_triangle=capped, r=1)
    if e is None:
        return name, capped, None
    adj = clusters.adjacency(36, e)
    e5 = clusters.internal_edges(adj, 5)
    return name, capped, {"D5": int(e5.max()), "N57": int((e5 >= 7).sum()), "tri": int(clusters.triangles(adj)),
                          "D6": int(clusters.max_density(adj, 6))}


def cmd_draws(a):
    jobs = [(nm, a.seed + i, capped) for nm in REAL for capped in (False, True) for i in range(a.draws)]
    with Pool(a.procs) as pool:
        res = pool.map(_one, jobs, chunksize=4)
    out = {}
    for nm in REAL:
        for capped in (False, True):
            rs = [r for n_, c, r in res if n_ == nm and c == capped]
            ok = [r for r in rs if r]
            key = f"{nm}|{'capped' if capped else 'uefa'}"
            out[key] = {"draws": len(rs), "failed": len(rs) - len(ok),
                        "D5_dist": dict(Counter(r["D5"] for r in ok)),
                        "D6_dist": dict(Counter(r["D6"] for r in ok)),
                        "N57_mean": float(np.mean([r["N57"] for r in ok])),
                        "p_N57_pos": float(np.mean([r["N57"] > 0 for r in ok])),
                        "tri_mean": float(np.mean([r["tri"] for r in ok])),
                        "N57_list": [r["N57"] for r in ok]}
            if not capped:                       # where the real draw sits in the simulated distribution
                real = next(x for x in json.loads((HERE.parent / "out" / "analysis" / "real_draws.json").read_text())
                            if x["draw"] == nm)
                out[key]["real_N57"] = real["n5_dense"]
                out[key]["real_pct_le"] = float(np.mean([r["N57"] <= real["n5_dense"] for r in ok]))
            print(key, {k: v for k, v in out[key].items() if k != "N57_list"}, flush=True)
    (OUT / "draws.json").write_text(json.dumps(out, indent=1))

# --------------------------------------------------------------------------- `groups`: Cayley designs on every group of order 36
# A finite group is an explicit multiplication table over indices 0..35, so non-abelian groups work as well.
class FGroup:
    def __init__(self, name, elems, mul, desc=""):
        self.name, self.desc = name, desc
        self.elems = list(elems)
        ix = {g: i for i, g in enumerate(self.elems)}
        self.T = np.array([[ix[mul(a, b)] for b in self.elems] for a in self.elems], dtype=np.int64)
        n = len(self.elems)
        self.e = next(i for i in range(n) if (self.T[i] == np.arange(n)).all())
        self.inv = np.array([int(np.nonzero(self.T[i] == self.e)[0][0]) for i in range(n)])

    @property
    def n(self):
        return len(self.elems)

    def check(self):
        T, n = self.T, self.n
        assert sorted(set(T.ravel().tolist())) == list(range(n))
        for i in range(n):
            assert len(set(T[i].tolist())) == n and len(set(T[:, i].tolist())) == n      # Latin square
        a = np.arange(n)
        assert (T[T[a[:, None, None], a[None, :, None]], a[None, None, :]] ==
                T[a[:, None, None], T[a[None, :, None], a[None, None, :]]]).all(), self.name   # associative

    def order(self, i):
        k, x = 1, i
        while x != self.e:
            x, k = self.T[x, i], k + 1
        return k

    def closure(self, gens):
        H, frontier = {self.e}, [self.e]
        while frontier:
            new = []
            for h in frontier:
                for g in gens:
                    x = int(self.T[h, g])
                    if x not in H:
                        H.add(x)
                        new.append(x)
            frontier = new
        return frozenset(H)

    def is_normal(self, H):
        return all(int(self.T[self.T[g, h], self.inv[g]]) in H for g in range(self.n) for h in H)

    def invariants(self):
        """Isomorphism invariants: abelian, element-order histogram, centre size, derived subgroup size."""
        T, n = self.T, self.n
        ab = bool((T == T.T).all())
        orders = tuple(sorted(Counter(self.order(i) for i in range(n)).items()))
        centre = sum(all(T[z, g] == T[g, z] for g in range(n)) for z in range(n))
        comms = {int(T[T[a, b], T[self.inv[a], self.inv[b]]]) for a in range(n) for b in range(n)}
        return {"abelian": ab, "orders": orders, "centre": int(centre), "derived": len(self.closure(list(comms)))}


def _abelian(ns):
    return [tuple(x) for x in product(*[range(m) for m in ns])], \
        (lambda a, b: tuple((x + y) % m for x, y, m in zip(a, b, ns)))


def abelian(name, ns):
    el, mul = _abelian(ns)
    return FGroup(name, el, mul, f"Z{' x Z'.join(map(str, ns))}")


def semidirect(name, ns, phi, m, desc):
    """(Z_n1 x ...) x| Z_m, the generator of Z_m acting by the automorphism phi (a function on tuples)."""
    el, add_ = _abelian(ns)
    pw = [lambda x: x]
    for _ in range(1, m):
        pw.append((lambda f: (lambda x: phi(f(x))))(pw[-1]))
    elems = [(a, k) for a in el for k in range(m)]
    return FGroup(name, elems, lambda g, h: (add_(g[0], pw[g[1]](h[0])), (g[1] + h[1]) % m), desc)


def direct(name, G1, G2, desc):
    elems = [(i, j) for i in range(G1.n) for j in range(G2.n)]
    return FGroup(name, elems, lambda g, h: (int(G1.T[g[0], h[0]]), int(G2.T[g[1], h[1]])), desc)


def groups36():
    """All 14 groups of order 36 (SmallGroup(36, i), i = 1..14), as multiplication tables."""
    neg_ = lambda ms: (lambda x: tuple((-v) % q for v, q in zip(x, ms)))  # noqa: E731
    S3 = semidirect("S3", (3,), neg_((3,)), 2, "Z3 x| Z2")
    A4 = semidirect("A4", (2, 2), lambda x: (x[1], (x[0] + x[1]) % 2), 3, "(Z2 x Z2) x| Z3")
    Dic3 = semidirect("Dic3", (3,), neg_((3,)), 4, "Z3 x| Z4")
    GD9 = semidirect("Dih(Z3xZ3)", (3, 3), neg_((3, 3)), 2, "(Z3 x Z3) x| Z2, inversion")
    gs = [
        semidirect("Dic9", (9,), neg_((9,)), 4, "Z9 x| Z4, inversion (dicyclic)"),               # 36,1
        abelian("Z36", (36,)),                                                                   # 36,2
        semidirect("(Z2xZ2)xZ9", (2, 2), lambda x: (x[1], (x[0] + x[1]) % 2), 9,
                   "(Z2 x Z2) x| Z9, Z9 acting through Z3"),                                     # 36,3
        semidirect("D18", (18,), neg_((18,)), 2, "Z18 x| Z2, dihedral of order 36"),            # 36,4
        abelian("Z18xZ2", (18, 2)),                                                              # 36,5
        direct("Z3xDic3", abelian("Z3", (3,)), Dic3, "Z3 x Dic3"),                              # 36,6
        semidirect("(Z3xZ3)xZ4inv", (3, 3), neg_((3, 3)), 4, "(Z3 x Z3) x| Z4, Z4 acting by inversion"),  # 36,7
        abelian("Z12xZ3", (12, 3)),                                                              # 36,8
        semidirect("(Z3xZ3)xZ4", (3, 3), lambda x: ((-x[1]) % 3, x[0]), 4,
                   "(Z3 x Z3) x| Z4, faithful action of order 4"),                               # 36,9
        direct("S3xS3", S3, S3, "S3 x S3"),                                                      # 36,10
        direct("Z3xA4", abelian("Z3", (3,)), A4, "Z3 x A4"),                                     # 36,11
        direct("Z6xS3", abelian("Z6", (6,)), S3, "Z6 x S3"),                                     # 36,12
        direct("Z2xDih(Z3xZ3)", abelian("Z2", (2,)), GD9, "Z2 x ((Z3 x Z3) x| Z2)"),            # 36,13
        abelian("Z6xZ6", (6, 6)),                                                                # 36,14
    ]
    return gs


DRAFT_GROUPS = ["Z36", "Z12xZ3", "Z6xZ6", "Z18xZ2", "D18"]


def _group_job(gname):
    G = next(g for g in groups36() if g.name == gname)
    T, inv, e, n = G.T, G.inv, G.e, G.n
    inv_set = {i for i in range(n) if i != e and inv[i] == i}
    subs = {G.closure([a, b]) for a in range(n) for b in range(a, n)}
    normal6 = sorted((H for H in subs if len(H) == 6 and G.is_normal(H)), key=sorted)
    n_sub6 = sum(len(H) == 6 for H in subs)
    rows, reps = [], []                          # reps: (graph, metrics, H index, S) per class within G
    for hi, H in enumerate(normal6):
        # cosets gH, the identity coset first
        cos, seen = [], set()
        for g in [e] + list(range(n)):
            if g in seen:
                continue
            c = frozenset(int(T[g, h]) for h in H)
            cos.append(c)
            seen |= c
        coset_of = {x: ci for ci, c in enumerate(cos) for x in c}
        qmul = lambda a, b: coset_of[int(T[next(iter(cos[a])), next(iter(cos[b]))])]  # noqa: E731
        q_ab = all(qmul(a, b) == qmul(b, a) for a in range(6) for b in range(6))
        q_inv = [coset_of[int(inv[next(iter(c))])] for c in cos]
        selfinv = [ci for ci in range(1, 6) if q_inv[ci] == ci]
        criterion = bool(any(x in inv_set for x in cos[0]) and all(any(x in inv_set for x in cos[ci]) for ci in selfinv))
        # brute force: one non-identity element per coset, keep the symmetric choices
        choices = [[x for x in c if x != e] for c in cos]
        Ss = []
        for ch in product(*choices):
            st = set(ch)
            if all(int(inv[x]) in st for x in ch):
                Ss.append(tuple(sorted(ch)))
        # closed-form count: an involution in H and in every self-inverse coset, a free element per inverse pair
        formula = sum(x in inv_set for x in cos[0])
        for ci in selfinv:
            formula *= sum(x in inv_set for x in cos[ci])
        formula *= 6 ** ((5 - len(selfinv)) // 2)
        assert len(Ss) == formula, (gname, len(Ss), formula)
        assert (len(Ss) > 0) == criterion, (gname, hi)
        good, n_tri, n_disc, n_bip = [], 0, 0, 0
        cls = []                                  # classes for this H: [graph, wl, count, S]
        for S in Ss:
            edges = sorted({(min(g, int(T[g, s])), max(g, int(T[g, s]))) for g in range(n) for s in S})
            assert len(edges) == 108
            adj = clusters.adjacency(n, edges)
            if clusters.triangles(adj):
                n_tri += 1
                continue
            Gx = nx.Graph(edges)
            if not nx.is_connected(Gx):
                n_disc += 1
                continue
            if nx.is_bipartite(Gx):
                n_bip += 1
                continue
            good.append(S)
            wl = nx.weisfeiler_lehman_graph_hash(Gx, iterations=4)
            for c in cls:
                if c[1] == wl and nx.is_isomorphic(c[0], Gx):
                    c[2] += 1
                    break
            else:
                cls.append([Gx, wl, 1, S, edges])
        crow = []
        for Gx, wl, cnt, S, edges in cls:
            m = metrics(edges)
            crow.append({"S": [str(G.elems[x]) for x in S], "n_sets": cnt, "wl": wl, **m})
            reps.append({"G": Gx, "wl": wl, "H": hi, "m": m, "S": [str(G.elems[x]) for x in S]})
        crow.sort(key=lambda r: (r["D5"], r["at_D5"], r["four_cycles"]))
        rows.append({
            "H": [str(G.elems[x]) for x in sorted(H)], "H_cyclic": any(G.order(x) == 6 for x in H),
            "quotient": "Z6" if q_ab else "S3", "self_inverse_nonidentity_cosets": len(selfinv),
            "involutions_in_H": sum(x in inv_set for x in H),
            "involutions_in_self_inverse_cosets": [sum(x in inv_set for x in cos[ci]) for ci in selfinv],
            "criterion": criterion, "connection_sets": len(Ss), "connection_sets_formula": formula,
            "with_triangles": n_tri, "disconnected": n_disc, "bipartite": n_bip,
            "valid": len(good), "classes": len(cls), "best_D5": min((r["D5"] for r in crow), default=None),
            "class_list": crow})
    # isomorphism classes within G, over all H
    gcls = []
    for r in reps:
        for c in gcls:
            if c["wl"] == r["wl"] and nx.is_isomorphic(c["G"], r["G"]):
                c["H"].add(r["H"])
                break
        else:
            gcls.append({**r, "H": {r["H"]}})
    inv_ = G.invariants()
    return {"group": gname, "desc": G.desc, "invariants": {**inv_, "orders": [list(x) for x in inv_["orders"]]},
            "involutions": len(inv_set), "subgroups_order6": n_sub6, "normal_subgroups_order6": len(normal6),
            "per_H": rows, "valid_sets": sum(r["valid"] for r in rows),
            "classes": len(gcls), "best_D5": min((c["m"]["D5"] for c in gcls), default=None),
            "exists": any(r["connection_sets"] for r in rows),
            "exists_valid_design": any(r["valid"] for r in rows),
            "_reps": [{"edges": sorted(c["G"].edges()), "wl": c["wl"], "D5": c["m"]["D5"], "S": c["S"],
                       "H": sorted(c["H"])} for c in gcls]}


def cmd_groups(a):
    gs = groups36()
    for G in gs:
        G.check()
    inv = [json.dumps(G.invariants(), sort_keys=True) for G in gs]
    assert len(set(inv)) == len(gs) == 14, "groups not pairwise non-isomorphic"
    names = DRAFT_GROUPS if a.draft_groups else [G.name for G in gs]
    with Pool(min(a.procs, len(names))) as pool:
        res = pool.map(_group_job, names)
    # isomorphism classes across groups
    glob = []
    for r in res:
        for c in r["_reps"]:
            Gx = nx.Graph(c["edges"])
            for g in glob:
                if g["wl"] == c["wl"] and nx.is_isomorphic(g["G"], Gx):
                    g["groups"].add(r["group"])
                    break
            else:
                glob.append({"G": Gx, "wl": c["wl"], "D5": c["D5"], "groups": {r["group"]}, "S": c["S"],
                             "first": r["group"]})
    for r in res:
        del r["_reps"]
    # Z18 x Z2 with H = <(3,0)> must reproduce `design`
    z = next((r for r in res if r["group"] == "Z18xZ2"), None)
    design_check = None
    if z is not None and (OUT / "design.json").exists():
        d = json.loads((OUT / "design.json").read_text())
        h = next(row for row in z["per_H"] if sorted(row["H"]) == sorted(str((3 * k % 18, 0)) for k in range(6)))
        design_check = {"connection_sets": [h["connection_sets"], d["connection_sets"]],
                        "classes": [h["classes"], d["trifree_connected_nonbipartite_classes"]],
                        "best_D5": [h["best_D5"], d["chosen"]["D5"]]}
        design_check["ok"] = all(x == y for x, y in design_check.values())
    out = {"groups_covered": names, "all_14_groups_constructed": [G.name for G in gs],
           "invariants_distinct": True,
           "criterion": "a valid S exists iff H contains an involution of G and every non-identity self-inverse "
                        "coset of H contains an involution of G",
           "criterion_verified": all(row["criterion"] == (row["connection_sets"] > 0) for r in res for row in r["per_H"]),
           "summary": [{"group": r["group"], "normal_H6": r["normal_subgroups_order6"],
                        "H_with_sets": sum(row["connection_sets"] > 0 for row in r["per_H"]),
                        "connection_sets": sum(row["connection_sets"] for row in r["per_H"]),
                        "valid_sets": r["valid_sets"], "classes": r["classes"], "best_D5": r["best_D5"]}
                       for r in res],
           "cross_group_classes": len(glob),
           "cross_group": sorted([{"groups": sorted(g["groups"]), "D5": g["D5"], "S": g["S"], "S_group": g["first"],
                                   "edges": sorted([min(u, v), max(u, v)] for u, v in g["G"].edges())}
                                  for g in glob], key=lambda x: (x["D5"], x["groups"])),
           "best_D5_overall": min((g["D5"] for g in glob), default=None),
           "design_check": design_check, "groups": res}
    (OUT / "groups.json").write_text(json.dumps(out, indent=1))
    for s in out["summary"]:
        print(s)
    print({k: out[k] for k in ("criterion_verified", "cross_group_classes", "best_D5_overall", "design_check")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["design", "seat", "draws", "groups"])
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--draft-groups", action="store_true",
                    help="groups: only Z36, Z12xZ3, Z6xZ6, Z18xZ2, D18 (default: all 14 groups of order 36)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"design": cmd_design, "seat": cmd_seat, "draws": cmd_draws, "groups": cmd_groups}[a.cmd](a)


if __name__ == "__main__":
    main()
