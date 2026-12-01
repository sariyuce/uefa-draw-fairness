"""Smaller solver and enumeration checks behind statements in the paper.

  python3 code/checks.py <name> [--workers 8]
  names: model, cliques, circulants, potcount, potsplits, orbits, unseatable, cap3, cap3min, densek, forced,
         capped_timing, zerosum, random_baseline, all

  model       2025/26 field: a triangle-free valid draw exists; a valid draw with max 6 edges per
              five-set but with triangles exists; four disjoint round-robin groups of nine violate (R1) (illustrates Prop. 2).
  cliques     which pot patterns of a clique can occur in a valid 2025/26 draw (K8 yes, K9 no).
  circulants  triangle-free circulants with residue pots: isomorphism classes, and which census graphs
              they are.
  potcount    number of pot distributions (association x pot tables) per profile.
  potsplits   all pot splits of C(36;+-{1,4,10,17}) and how the at-cap five-sets sit in the pots.
  orbits      edge orbits of the 33 triangle-free census candidates.
  unseatable  fields of the design selection that no candidate seats: is any valid draw possible,
              and a triangle-free one?
  cap3        C(36;+-{1,4,10,17}) and the non-circulant census graph 977 (H977) on the three UCL fields
              with the association cap 2 and 3.
  cap3min     what the cap 3 costs: for the same two graphs and fields, the fewest teams that face three
              clubs of one association in any seating under the cap 3 (CP-SAT, proven optimal), the
              (team, association) pairs with three opponents in the optimal witness (witness-dependent, not
              quoted), and the same team count in the arbitrary seating of check_cap3 (~35 s on 8 workers).
  densek      exact densest 5..9-team groups of the main designs and the real draws.
  forced      fields with no triangle-free draw: does a draw with at most six matches per five-set exist?
  capped_timing  cost of a live capped draw: 100 capped draws of the 2025/26 field (UEFA procedure with
              the triangle ban), one at a time on one core; CPU time per complete draw and the slowest
              single completion check. Machine-dependent; the machine is recorded.
  zerosum     the totals every draw shares: over all C(36,5) five-team groups, the sum and the variance of
              the number of internal matches (closed form for any 8-regular graph on 36 teams, and exact
              enumeration on the six real UCL/UEL draws and on the 1,000 + 1,000 draws of the 2025/26 field
              under UEFA's procedure without and with the cap in out/implications/team_effects_{uefa,capped}.npz);
              and exactly 24 teams in the top 24 of every simulated season (the p24 columns of those runs sum
              to 24 in every draw), so exactly C(24,5) five-team groups finish entirely in the top 24.
  random_baseline  schedules built without regard to overlap: 2,000 graphs that obey only the pot rule (R1), each
              pot and each pair of pots wired by a configuration model with rejection (uniform over the simple
              graphs that obey R1; no country rules); their triangles and dense five-team groups (N_{5,7}),
              against UEFA's procedure (Sec. 3.2, "Typical"; ~30 s).
Output: out/checks/<name>.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

from core import clusters, fields, model, profiles, rules  # noqa: E402

OUT = HERE.parent / "out"
UCL = ["ucl-24-25", "ucl-25-26", "ucl-26-27"]


def circulant(gens):
    return sorted({(min(i, (i + s) % 36), max(i, (i + s) % 36)) for i in range(36) for s in gens})


def _density(edges):
    adj = clusters.adjacency(36, edges)
    return {"triangles": int(clusters.triangles(adj)), "max5": int(clusters.max_density(adj, 5)),
            "max6": int(clusters.max_density(adj, 6))}


def check_model(a):
    f, _ = fields.load_real("ucl-25-26")
    res = {}
    for key, kw in (("trifree", {"no_triangle": True}), ("max5_le6", {"max_k_edges": (5, 6)})):
        st, e = model.solve(f, workers=a.workers, time_limit=300, seed=0, **kw)
        res[key] = {"status": st, **(_density(e) if e else {}),
                    "violations": len(rules.violations(f, e)) if e else None}
    g = fields.synthetic(1, 1)                               # 36 singletons: no association rules bind
    pots = [[v for v in range(36) if g.pot[v] == p] for p in range(4)]
    groups, ptr = [[] for _ in range(4)], [0] * 4
    for gi in range(4):                                      # group gi: 3 teams of pot gi, 2 of each other pot
        for p in range(4):
            c = 3 if p == gi else 2
            groups[gi] += pots[p][ptr[p]:ptr[p] + c]
            ptr[p] += c
    e = [pr for grp in groups for pr in combinations(grp, 2)]
    res["four_K9"] = {"edges": len(e), "violations": len(rules.violations(g, e))}
    return res


def check_cliques(a):
    """For each pot pattern, try random association-distinct team sets and ask CP-SAT for a valid
    draw containing the clique. Infeasible for every tried set does not prove impossibility; the
    K9 statement is proved in the paper, this check only exhibits the feasible patterns."""
    f, _ = fields.load_real("ucl-25-26")
    rng = random.Random(0)
    out = {}
    for pat in [(2, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2, 1), (2, 2, 2, 2), (3, 1, 1, 1), (3, 2, 2, 2)]:
        found = None
        for _ in range(30):
            S, used = [], set()
            for p, c in enumerate(pat):
                cand = [v for v in range(36) if f.pot[v] == p and f.assoc[v] not in used]
                rng.shuffle(cand)
                pick = []
                for v in cand:
                    if f.assoc[v] not in used and len(pick) < c:
                        pick.append(v)
                        used.add(f.assoc[v])
                S += pick
            if len(S) < sum(pat):
                continue
            st, e = model.solve(f, fixed=list(combinations(sorted(S), 2)), time_limit=20, seed=0,
                                workers=a.workers)
            if st == "FEASIBLE":
                assert rules.violations(f, e) == []
                found = [f.names[v] for v in S]
                break
        out[str(pat)] = {"size": sum(pat), "witness": found}
        print(pat, sum(pat), found, flush=True)
    return out


def _spec(adj):
    return tuple(np.round(np.linalg.eigvalsh(adj.astype(float)), 6))


def check_circulants(a):
    from census_screen import graph6_edges
    screen = json.loads((OUT / "census" / "screen.json").read_text())
    classes = defaultdict(list)
    n_sets = 0
    for gens in combinations(range(1, 18), 4):
        e = circulant(gens)
        if len(e) != 144:
            continue
        adj = clusters.adjacency(36, e)
        if clusters.triangles(adj):
            continue
        if not all(sum(1 for g in gens for s in (g, -g) if s % 4 == r) == 2 for r in range(4)):
            continue
        n_sets += 1
        classes[_spec(adj)].append((gens, nx.Graph(e)))
    iso = []
    for lst in classes.values():
        reps = []
        for gens, G in lst:
            for r in reps:
                if nx.is_isomorphic(G, r[1]):
                    r[2].append(gens)
                    break
            else:
                reps.append([gens, G, [gens]])
        iso += reps
    cen = {}
    for r in screen:
        if r["triangles"] == 0 and r["pots"] == "FEASIBLE":
            n, e = graph6_edges(r["g6"])
            cen[r["id"]] = (_spec(clusters.adjacency(n, e)), nx.Graph(e))
    rows, hit = [], set()
    for gens, G, members in iso:
        sp = _spec(nx.to_numpy_array(G, nodelist=range(36)).astype(np.uint8))
        m = [i for i, (s2, G2) in cen.items() if s2 == sp and nx.is_isomorphic(G, G2)]
        hit.update(m)
        rows.append({"generators": list(gens), "sets": len(members), "census_ids": m})
    return {"generator_sets": n_sets, "classes": len(iso), "rows": rows,
            "census_trifree_with_pots": len(cen), "non_circulant_ids": sorted(set(cen) - hit)}


def check_potcount(a):
    def comps(x):
        return [c for c in product(range(x + 1), repeat=4) if sum(c) == x and max(c) <= 9]

    def guyon_ok(c):                       # Guyon et al. Prop. C.1, one association on its own
        n = sorted(c, reverse=True)
        r = n[1] + n[2] + n[3]
        return not (n[0] >= 5 or (n[0] == 4 and r >= 2) or (n[0] == 3 and r >= 4) or n == [2, 2, 2, 2])

    def count(pairs, only_ok):
        state = {(0, 0, 0, 0): 1}
        for x, b in pairs:
            cs = [c for c in comps(x) if guyon_ok(c) or not only_ok]
            cur = defaultdict(int)
            for k, v in state.items():
                cur[(k, 0)] = v
            for c in cs:
                nxt = defaultdict(int)
                for (col, used), v in cur.items():
                    for mult in range(0, b - used + 1):
                        nc = tuple(col[i] + mult * c[i] for i in range(4))
                        if max(nc) > 9:
                            break
                        nxt[(nc, used + mult)] += v
                cur = nxt
            state = defaultdict(int)
            for (col, used), v in cur.items():
                if used == b:
                    state[col] += v
        return state.get((9, 9, 9, 9), 0)

    res = {}
    for name in UCL:
        f, _ = fields.load_real(name)
        pr = profiles.to_pairs(f.assoc_sizes().values())
        res[name] = {"all": count(pr, False), "single_assoc_ok": count(pr, True)}
    P = json.loads((OUT / "profiles.json").read_text())
    res["all_profiles_single_assoc_ok"] = sum(count([tuple(x) for x in p], True) for p in P)
    return res


def check_potsplits(a):
    import edge_types as E
    e = circulant((1, 4, 10, 17))
    parts = E.pot_partitions(36, e)
    residue = E.describe(36, e, [v % 4 for v in range(36)])
    kinds = Counter()
    worst32 = 0
    for p in parts:
        d = E.describe(36, e, p)
        sparse_same = sum(c for k, v in d["match_types_by_pot_pair"].items() if k[0] == k[2]
                          for t, c in v.items() if t == "6|0")
        n32 = d["cap5_pot_pattern"].get(str((3, 2)), 0)
        worst32 = max(worst32, n32)
        kinds[f"{sparse_same}|{n32}"] += 1
    return {"partitions": len(parts), "residue": residue, "max_32_pattern": worst32,
            "by_sparse_same_pot_and_32": dict(kinds)}


def check_orbits(a):
    import edge_types as E
    from census_screen import graph6_edges
    metrics = json.loads((OUT / "census" / "design_metrics.json").read_text())
    g6 = {r["id"]: r["g6"] for r in json.loads((OUT / "census" / "screen.json").read_text())}
    out = {}
    for m in metrics:
        n, edges = graph6_edges(g6[m["id"]])
        out[m["id"]] = {"circulant": m.get("circulant"), "orbits": sorted(len(c) for c in E.edge_orbits_at_0(n, edges))}
    return {"designs": out, "edge_transitive": [i for i, r in out.items() if r["orbits"] == [8]]}


def check_unseatable(a):
    R = json.loads((OUT / "census" / "design_select.json").read_text())
    feas, keys = defaultdict(int), {}
    for r in R:
        k = json.dumps(r["field"])
        keys[k] = r["field"]
        feas[k] += r["status"] == "FEASIBLE"
    none = [f for k, f in keys.items() if f[0] == "profile" and feas[k] == 0]
    rows = []
    for f in none:
        fld = fields.from_profile([tuple(x) for x in f[1]], "empirical", random.Random(f[2]))
        st, _ = model.solve(fld, time_limit=120, workers=a.workers, seed=0)
        st2 = model.solve(fld, time_limit=300, workers=a.workers, seed=0, no_triangle=True)[0] if st == "FEASIBLE" else None
        rows.append({"field": f, "amax": f[1][0][0], "valid": st, "trifree": st2})
        print(f, st, st2, flush=True)
    return {"rows": rows, "valid": dict(Counter(f"{r['amax']}:{r['valid']}" for r in rows)),
            "trifree": dict(Counter(f"{r['amax']}:{r['trifree']}" for r in rows if r["trifree"]))}


def check_cap3(a):
    """Seat C(36;+-{1,4,10,17}) (keys "<field>|cap<k>") and the non-circulant census graph 977, H977
    (keys "H977|<field>|cap<k>"), on the three UCL fields under the association cap 2 and 3."""
    from census_assign import seat
    from census_screen import graph6_edges
    g6 = {r["id"]: r["g6"] for r in json.loads((OUT / "census" / "screen.json").read_text())}
    graphs = {"": circulant((1, 4, 10, 17)), "H977|": graph6_edges(g6[977])[1]}
    out = {}
    for prefix, e in graphs.items():
        for name in UCL:
            f, _ = fields.load_real(name)
            for cap in (2, 3):
                st, team_of = seat(36, e, f, cap=cap, time_limit=300)
                if team_of:
                    assert rules.violations(f, [(team_of[u], team_of[v]) for u, v in e], cap=cap) == []
                out[f"{prefix}{name}|cap{cap}"] = st
                print(prefix or "C36(1,4,10,17)|", name, cap, st, flush=True)
    return out


def min_three(edges, field, time_limit=120, workers=8):
    """The seating model of census_assign.seat with cap 3 (pot split free, the largest type on vertex 0, which
    loses nothing in a vertex-transitive graph: the objective is invariant under automorphisms), minimising the
    number of teams that face three clubs of one association. Returns (status, objective, team_of_vertex)."""
    from ortools.sat.python import cp_model
    n = 36
    types = sorted(Counter(zip(field.pot, field.assoc)).items())
    m = cp_model.CpModel()
    w = [[m.NewBoolVar(f"w{v}_{i}") for i in range(len(types))] for v in range(n)]
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    for v in range(n):
        m.AddExactlyOne(w[v])
    for i, (_, count) in enumerate(types):
        m.Add(sum(w[v][i] for v in range(n)) == count)
    by_pot = {p: [i for i, ((q, _), _) in enumerate(types) if q == p] for p in range(field.n_pots)}
    sizes = field.assoc_sizes()
    by_assoc = {a: [i for i, ((_, b), _) in enumerate(types) if b == a] for a in sizes}
    t = [m.NewBoolVar(f"t{v}") for v in range(n)]          # team on v faces three clubs of some association
    for v in range(n):
        for p, idx in by_pot.items():
            m.Add(sum(w[u][i] for u in nb[v] for i in idx) == 2)
        for a, idx in by_assoc.items():
            if sizes[a] > 2:
                s = sum(w[u][i] for u in nb[v] for i in idx)
                b = m.NewBoolVar(f"b{v}_{a}")
                m.Add(s <= 3)                                 # the relaxed country cap (R3 with cap 3)
                m.Add(s <= 2).OnlyEnforceIf(b.Not())          # three opponents from a only if b
                m.AddImplication(b, t[v])
    for a, idx in by_assoc.items():
        if sizes[a] >= 2:                                     # country ban (R2)
            for u, v in edges:
                m.Add(sum(w[u][i] + w[v][i] for i in idx) <= 1)
    big = max(range(len(types)), key=lambda i: sizes[types[i][0][1]])
    m.Add(w[0][big] == 1)
    m.Minimize(sum(t))
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = workers
    s.parameters.max_time_in_seconds = time_limit
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return s.StatusName(st), None, None
    pools = {}
    for tm in range(field.n):
        pools.setdefault((field.pot[tm], field.assoc[tm]), []).append(tm)
    team_of = [pools[types[next(i for i in range(len(types)) if s.Value(w[v][i]))][0]].pop() for v in range(n)]
    return s.StatusName(st), int(round(s.ObjectiveValue())), team_of


def check_cap3min(a):
    """What a cap of three costs: the fewest teams that must face three clubs of one association when
    C(36;+-{1,4,10,17}) or H977 seats a UCL field under the cap 3 (keys "<graph>|<field>"). The counts of teams
    and of (team, association) pairs with three opponents are recounted from the witness. For comparison,
    seat_witness_teams is the same count in the arbitrary seating that census_assign.seat returns (as in check_cap3:
    one worker, seed 0), which does not minimise it."""
    from census_assign import seat
    from census_screen import graph6_edges
    g6 = {r["id"]: r["g6"] for r in json.loads((OUT / "census" / "screen.json").read_text())}
    graphs = {"C36(1,4,10,17)": circulant((1, 4, 10, 17)), "H977": graph6_edges(g6[977])[1]}

    def threes(f, e, team_of):
        """(team, association) pairs with three opponents, after checking the seating against (R1)-(R3), cap 3."""
        matches = [(team_of[u], team_of[v]) for u, v in e]
        assert rules.violations(f, matches, cap=3) == []
        opp = defaultdict(list)
        for x, y in matches:
            opp[x].append(y)
            opp[y].append(x)
        return [(x, c) for x in range(f.n) for c, k in Counter(f.assoc[y] for y in opp[x]).items() if k == 3]

    out = {}
    for gname, e in graphs.items():
        for name in UCL:
            f, _ = fields.load_real(name)
            st, obj, team_of = min_three(e, f, workers=a.workers)
            assert team_of is not None, (gname, name, st)
            three = threes(f, e, team_of)
            teams = len({x for x, _ in three})
            assert teams == obj, (gname, name, teams, obj)
            st0, any_of = seat(36, e, f, cap=3, time_limit=300)
            assert st0 == "FEASIBLE"
            out[f"{gname}|{name}"] = {"status": st, "teams": teams, "pairs": len(three),
                                      "assoc_sizes": sorted(f.assoc_sizes()[c] for _, c in three),
                                      "team_of": team_of,
                                      "seat_witness_teams": len({x for x, _ in threes(f, e, any_of)})}
            print(gname, name, st, "teams", teams, "pairs", len(three),
                  "| arbitrary seating:", out[f"{gname}|{name}"]["seat_witness_teams"], flush=True)
    return out


def densest(edges, k, n=36, time_limit=120, workers=8, fix0=False):
    """Exact densest k-team group by CP-SAT: (internal matches, status). fix0 puts vertex 0 in the group,
    which is without loss of generality for a vertex-transitive graph."""
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    y = [m.NewBoolVar(f"y{v}") for v in range(n)]
    if fix0:
        m.Add(y[0] == 1)
    z = []
    for u, v in edges:
        b = m.NewBoolVar("")
        m.AddImplication(b, y[u])
        m.AddImplication(b, y[v])
        z.append(b)
    m.Add(sum(y) == k)
    m.Maximize(sum(z))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_search_workers = workers
    st = s.Solve(m)
    return int(s.ObjectiveValue()), s.StatusName(st)


def check_densek(a):
    """Densest 5..9-team groups of the designs and the real draws (k=7, 8 are not in Table 4)."""
    from census_screen import graph6_edges
    g6 = {r["id"]: r["g6"] for r in json.loads((OUT / "census" / "screen.json").read_text())}
    graphs = {"C36(1,4,10,17)": circulant((1, 4, 10, 17)), "C36(1,8,10,17)": circulant((1, 8, 10, 17)),
              "C36(1,4,6,17)": circulant((1, 4, 6, 17)), "H977": graph6_edges(g6[977])[1]}
    for name in ["ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27"]:
        graphs[name] = fields.load_real(name)[1]
    out = {}
    for j, (name, e) in enumerate(graphs.items()):
        if j % a.nparts != a.part:
            continue
        out[name] = {}
        for k in range(5, 10):
            val, st = densest(e, k, workers=a.workers)
            out[name][k] = {"edges": val, "status": st, "turan": k * k // 4}
        print(name, {k: v["edges"] for k, v in out[name].items()}, flush=True)
    return out


def check_densek_vt(a):
    """Proofs of the densest 7..9-team groups of the vertex-transitive designs (vertex 0 fixed, long limit)."""
    from census_screen import graph6_edges
    g6 = {r["id"]: r["g6"] for r in json.loads((OUT / "census" / "screen.json").read_text())}
    graphs = {"C36(1,4,10,17)": circulant((1, 4, 10, 17)), "C36(1,4,6,17)": circulant((1, 4, 6, 17)),
              "H977": graph6_edges(g6[977])[1]}
    jobs = [(nm, k) for nm in graphs for k in (7, 8, 9)]
    out = {}
    for j, (nm, k) in enumerate(jobs):
        if j % a.nparts != a.part:
            continue
        val, st = densest(graphs[nm], k, workers=a.workers, time_limit=6 * 3600, fix0=True)
        out.setdefault(nm, {})[k] = {"edges": val, "status": st}
        print(nm, k, val, st, flush=True)
    return out


def check_forced(a):
    """Fields with a valid draw but no triangle-free one: is a dense five-set really forced,
    i.e. is there no valid draw with at most six matches in every five-team group?"""
    rows = json.loads((OUT / "checks" / "unseatable.json").read_text())["rows"]
    out = []
    rows = [r for r in rows if r["trifree"] == "INFEASIBLE"]
    for j, r in enumerate(rows):
        if j % a.nparts != a.part:
            continue
        f = r["field"]
        fld = fields.from_profile([tuple(x) for x in f[1]], "empirical", random.Random(f[2]))
        st, e = model.solve(fld, max_k_edges=(5, 6), time_limit=600, workers=a.workers, seed=0)
        rec = {"field": f, "max5_le6": st}
        if e:
            adj = clusters.adjacency(36, e)
            rec.update(max5=int(clusters.max_density(adj, 5)), triangles=int(clusters.triangles(adj)),
                       violations=len(rules.violations(fld, e)))
        out.append(rec)
        print(f, rec, flush=True)
    return {"rows": out, "status": dict(Counter(r["max5_le6"] for r in out))}


def _cpu_name():
    import platform
    import subprocess
    try:                                                    # macOS
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return platform.processor() or platform.machine()


def check_capped_timing(a, draws=100, seed=7_000_003):
    """Capped draws one after another, as in a live ceremony (each completion check is one
    single-threaded CP-SAT call, see core/uefa.py). --workers is not used: the timing is serial."""
    import platform
    import time

    from core import uefa
    f, _ = fields.load_real("ucl-25-26")
    rows = []
    for i in range(draws):
        st = {}
        c0, t0 = time.process_time(), time.perf_counter()
        e = uefa.uefa_draw(f, random.Random(seed + i), no_triangle=True, stats=st)
        cpu, wall = time.process_time() - c0, time.perf_counter() - t0
        ok = e is not None and rules.violations(f, e) == [] and \
            clusters.triangles(clusters.adjacency(36, e)) == 0
        rows.append({"seed": seed + i, "ok": ok, "cpu_s": cpu, "wall_s": wall, **st})
        if i % 10 == 0:
            print(i, rows[-1], flush=True)
    good = [r for r in rows if r["ok"]]
    return {"field": "ucl-25-26", "draws": draws, "failed": draws - len(good),
            "cpu_s_median": float(np.median([r["cpu_s"] for r in good])),
            "cpu_s_max": float(max(r["cpu_s"] for r in good)),
            "wall_s_median": float(np.median([r["wall_s"] for r in good])),
            "solver_calls_median": float(np.median([r["solver_calls"] for r in good])),
            "max_check_s": float(max(r["max_check_s"] for r in good)),
            "machine": {"platform": platform.platform(), "processor": _cpu_name(),
                        "python": platform.python_version()},
            "rows": rows}


def check_zerosum(a, n=36, k=5, deg=8, top=24):
    """Zero-sum invariants (Section implications). Over all C(n,k) k-team groups S of a deg-regular draw,
    sum_S e(S) = |E| C(n-2,k-2), and sum_S e(S)^2 = |E| C(n-2,k-2) + 2 P C(n-3,k-3) + 2 D C(n-4,k-4), where P =
    n C(deg,2) pairs of matches share a team and D = C(|E|,2) - P are disjoint: both depend only on n, k and deg,
    so the mean and the variance of e(S) are the same for every draw. Checked by enumerating all groups of the
    real draws and of the simulated draws of the team-level study (draw 0 of each npz is the real draw and is
    skipped there). The top-24 count: every simulated season ranks all 36 teams, so the per-team top-24
    probabilities of every draw sum to exactly 24 and exactly C(top,k) groups lie entirely in the top 24."""
    from math import comb
    E = n * deg // 2
    P = n * comb(deg, 2)
    D = comb(E, 2) - P
    s1 = E * comb(n - 2, k - 2)
    s2 = s1 + 2 * P * comb(n - 3, k - 3) + 2 * D * comb(n - 4, k - 4)
    N = comb(n, k)
    theory = {"matches": E, "groups": N, "sum": s1, "sum_sq": s2, "mean": s1 / N, "var": s2 / N - (s1 / N) ** 2,
              "top": top, "top_groups": comb(top, k), "top_share": comb(top, k) / N}

    def stats(edges):
        e = clusters.internal_edges(clusters.adjacency(n, edges), k).astype(np.int64)
        return {"sum": int(e.sum()), "sum_sq": int((e * e).sum()), "max": int(e.max()), "zeros": int((e == 0).sum())}

    def summary(rows):
        return {"draws": len(rows), "sum_equal": all(r["sum"] == s1 for r in rows),
                "sum_sq_equal": all(r["sum_sq"] == s2 for r in rows),
                "max": [min(r["max"] for r in rows), max(r["max"] for r in rows)],
                "zeros": [min(r["zeros"] for r in rows), max(r["zeros"] for r in rows)]}

    out = {"theory": theory, "real": {}, "simulated": {}}
    for name in UCL + ["uel-24-25", "uel-25-26", "uel-26-27"]:
        _, e = fields.load_real(name)
        assert len(e) == E
        out["real"][name] = stats(e)
    out["real_summary"] = summary(list(out["real"].values()))
    for run in ("team_effects_uefa", "team_effects_capped"):
        z = np.load(OUT / "implications" / f"{run}.npz")
        rows = [stats([tuple(x) for x in ed]) for ed in z["edges"][1:]]
        R, cols = z["R"], list(z["cols"])
        p24 = np.bincount(R[:, 0].astype(int), weights=R[:, cols.index("p24")])
        out["simulated"][run] = {**summary(rows), "field": "ucl-25-26",
                                 "p24_sum": [float(p24.min()), float(p24.max())]}
        print(run, out["simulated"][run], flush=True)
    return out


def check_random_baseline(a, graphs=2000, seed=2):
    """Schedules built without regard to overlap (Section existence, "Typical"). Teams 9p..9p+8 form pot p. Each
    pot is wired by a configuration model on its nine teams with two stubs each, rejected if it has a loop or a
    double edge; each of the six pairs of pots by a bipartite configuration model with two stubs per team on each
    side, rejected if it has a double edge. Every simple block arises from the same number of stub matchings, so
    rejection makes each block uniform over its simple graphs, and the union, as the blocks are independent and
    edge-disjoint, uniform over all graphs that obey the pot rule (R1). The country rules (R2), (R3) are ignored.
    For each graph: the triangles (trace(A^3)/6) and, over all C(36,5) five-sets, the number with at least seven
    internal matches (N_{5,7}, dense five-team groups) and the densest (D_5)."""
    rng = random.Random(seed)
    pots = [list(range(9 * p, 9 * p + 9)) for p in range(4)]

    def within(vs):                                          # uniform simple 2-regular graph on the teams vs
        while True:
            st = [v for v in vs for _ in range(2)]
            rng.shuffle(st)
            E = set()
            for x, y in zip(st[::2], st[1::2]):
                e = (min(x, y), max(x, y))
                if x == y or e in E:
                    break
                E.add(e)
            else:
                return E

    def between(A, B):                                       # uniform simple 2-regular bipartite graph A x B
        while True:
            sa = [v for v in A for _ in range(2)]
            sb = [v for v in B for _ in range(2)]
            rng.shuffle(sb)
            E = set()
            for x, y in zip(sa, sb):
                if (x, y) in E:
                    break
                E.add((x, y))
            else:
                return E

    tri, n57, d5 = [], [], []
    for t in range(graphs):
        E = set()
        for P in pots:
            E |= within(P)
        for i, j in combinations(range(4), 2):
            E |= between(pots[i], pots[j])
        adj = clusters.adjacency(36, E)
        assert len(E) == 144 and all(int(adj[v, P].sum()) == 2 for v in range(36) for P in pots)   # (R1), 8-regular
        e5 = clusters.internal_edges(adj, 5)
        tri.append(clusters.triangles(adj))
        n57.append(int((e5 >= 7).sum()))
        d5.append(int(e5.max()))
        if t % 500 == 0:
            print(t, tri[-1], n57[-1], d5[-1], flush=True)
    tri, n57, d5 = map(np.array, (tri, n57, d5))
    return {"graphs": graphs, "seed": seed,
            "sampler": "pot rule only, configuration model with rejection per pot and pot pair",
            "tri_mean": float(tri.mean()), "tri_sd": float(tri.std()),
            "n57_mean": float(n57.mean()), "n57_min": int(n57.min()), "n57_max": int(n57.max()),
            "share_d5_ge7": float((d5 >= 7).mean()), "share_d5_ge8": float((d5 >= 8).mean()),
            "share_d5_ge9": float((d5 >= 9).mean()), "d5_counts": {str(k): int(v) for k, v in
                                                                  sorted(Counter(d5.tolist()).items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", type=int, default=0, help="run only items j with j %% nparts == part")
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    if a.name == "merge":                                    # merge part files of densek / forced
        for n in ("densek", "forced", "densek_vt"):
            parts = sorted((OUT / "checks").glob(f"{n}.part*.json"))
            if not parts:
                continue
            js = [json.loads(q.read_text()) for q in parts]
            if n in ("densek", "densek_vt"):
                res = {}
                for d in js:
                    for k, v in d.items():
                        res.setdefault(k, {}).update(v)
            else:
                rows = [r for d in js for r in d["rows"]]
                res = {"rows": rows, "status": dict(Counter(r["max5_le6"] for r in rows))}
            (OUT / "checks" / f"{n}.json").write_text(json.dumps(res, indent=1, default=str))
            print(f"merged {len(parts)} parts into out/checks/{n}.json")
        return
    names = ["model", "cliques", "circulants", "potcount", "potsplits", "orbits", "unseatable", "cap3",
             "cap3min", "densek", "forced", "capped_timing", "zerosum", "random_baseline"] \
        if a.name == "all" else [a.name]
    (OUT / "checks").mkdir(parents=True, exist_ok=True)
    for n in names:
        res = globals()[f"check_{n}"](a)
        suffix = f".part{a.part:02d}" if a.nparts > 1 else ""
        (OUT / "checks" / f"{n}{suffix}.json").write_text(json.dumps(res, indent=1, default=str))
        print(f"wrote out/checks/{n}{suffix}.json", flush=True)


if __name__ == "__main__":
    main()
