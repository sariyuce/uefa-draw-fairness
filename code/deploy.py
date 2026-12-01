"""Deploying the fixed design: schedule, a ball-by-ball draw ceremony, how many seatings exist, and the design
draw against UEFA's procedure.

The design for the Champions League and Europa League is the circulant C36(1,4,10,17) (vertices Z36, i adjacent
to i+-1, i+-4, i+-10, i+-17) with pot p (0-based) on the residue class p mod 4. Every residue class sees two
neighbours in every class (+-4 its own, +-1 and +-17 the classes r+-1, +-10 the class r+2), so (R1) holds by
construction. For the Conference League it is the Cayley graph of Z18 x Z2 with uecl.OLD_DRAFT_S and pots the
cosets of <(3,0)> (uecl.pot_of).

  python3 code/deploy.py schedule                     8 / 6 match days by CP-SAT, home/away orientation, breaks
  python3 code/deploy.py ceremony --draws 1000        ball-by-ball design draw on the six UCL/UEL fields
  python3 code/deploy.py count --time-limit 120       lower bounds on the number of valid seatings
  python3 code/deploy.py ensemble --seasons 2000      design draw vs UEFA's procedure on the 2025/26 UCL field
Output: out/deploy/<name>.json; ceremony also writes out/deploy/ceremony_edges.npz (seatings of every draw, and
the match lists of the 2025/26 UCL draws, used by ensemble).

Seeds: --seed (default 1). Every random choice is drawn from Python/numpy generators seeded from it. CP-SAT runs
single-threaded with fixed seeds in the ceremony and the count; the schedule solves use several workers, so their
statuses (feasible / infeasible / optimal) are reproducible, the particular witness need not be.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from itertools import groupby, permutations
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402

from core import clusters, fields, rules  # noqa: E402

OUT = HERE.parent / "out" / "deploy"
GENS = (1, 4, 10, 17)
N = 36
UCL = ["ucl-24-25", "ucl-25-26", "ucl-26-27"]
UEL = ["uel-24-25", "uel-25-26", "uel-26-27"]
CAP = {**{f: 3 for f in UCL}, **{f: 2 for f in UEL}}
ENSEMBLE_FIELD = "ucl-25-26"


def design_edges():
    """Undirected edges (u < v) of C36(1,4,10,17); the same list as checks.circulant((1, 4, 10, 17))."""
    return sorted({(min(i, (i + s) % N), max(i, (i + s) % N)) for i in range(N) for s in GENS})


def design_arcs():
    """Home/away orientation: vertex v hosts v + g for g in GENS. Returns (host, visitor) pairs."""
    return [(v, (v + g) % N) for v in range(N) for g in GENS]


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def dist(xs):
    xs = list(xs)
    return {"n": len(xs), "mean": float(np.mean(xs)), "sd": float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0,
            "min": float(min(xs)), "max": float(max(xs)),
            "hist": {str(k): v for k, v in sorted(Counter(int(x) for x in xs).items())}}


# =========================================================================== schedule
def _colouring_model(n, arcs, k, fix_days=True):
    """Proper k-edge-colouring of the graph of `arcs` (host, visitor). x[e][c] = arc e is played on match day c.
    fix_days puts vertex 0's games on days 0..k-1 (valid only when the constraints are invariant under permuting
    the match days: not for breaks or runs, which depend on the order of the days)."""
    m = cp_model.CpModel()
    x = [[m.NewBoolVar(f"x{e}_{c}") for c in range(k)] for e in range(len(arcs))]
    inc = [[] for _ in range(n)]
    for e, (h, a) in enumerate(arcs):
        inc[h].append(e)
        inc[a].append(e)
        m.AddExactlyOne(x[e])
    for v in range(n):
        assert len(inc[v]) == k, "regular of degree k: every team plays once on every match day"
        for c in range(k):
            m.AddExactlyOne(x[e][c] for e in inc[v])
    if fix_days:
        for c, e in enumerate(inc[0]):                  # colour symmetry: vertex 0's games on days 0..k-1
            m.Add(x[e][c] == 1)
    home = [[m.NewBoolVar(f"h{v}_{c}") for c in range(k)] for v in range(n)]   # v plays at home on day c
    for v in range(n):
        for c in range(k):
            m.Add(home[v][c] == sum(x[e][c] for e in inc[v] if arcs[e][0] == v))
    return m, x, home, inc


def _solve(m, workers, time_limit, seed=0):
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = workers
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.random_seed = seed
    st = s.Solve(m)
    return s, s.StatusName(st)


def _venues(s, home, n, k):
    return ["".join("H" if s.Value(home[v][c]) else "A" for c in range(k)) for v in range(n)]


def _breaks(pattern):
    return sum(pattern[i] == pattern[i + 1] for i in range(len(pattern) - 1))


def schedule_design(n, arcs, k, pot_of, workers, time_limit):
    """Colour, check, and the two home/away refinements (pot balance, fewest breaks)."""
    out = {"teams": n, "matches": len(arcs), "match_days": k}
    deg = Counter(v for e in arcs for v in e)
    out["degree"] = sorted(set(deg.values()))
    out["fewer_days_impossible"] = (f"every team has degree {k}, so a team's {k} games need {k} different match "
                                    f"days: at least {k} colours (fact, no solve)")
    hosts = Counter(h for h, _ in arcs)
    aways = Counter(a for _, a in arcs)
    out["home_per_team"] = sorted(set(hosts[v] for v in range(n)))
    out["away_per_team"] = sorted(set(aways[v] for v in range(n)))
    assert out["home_per_team"] == [k // 2] and out["away_per_team"] == [k // 2]

    m, x, home, inc = _colouring_model(n, arcs, k)
    t0 = time.time()
    s, st = _solve(m, workers, time_limit)
    out["colouring"] = {"status": st, "seconds": round(time.time() - t0, 2)}
    assert st in ("OPTIMAL", "FEASIBLE")
    day = [next(c for c in range(k) if s.Value(x[e][c])) for e in range(len(arcs))]
    for v in range(n):                                   # independent check of the colouring
        assert sorted(day[e] for e in inc[v]) == list(range(k))
    per_day = Counter(day)
    assert set(per_day.values()) == {n // 2}
    pat = _venues(s, home, n, k)
    out["colouring"].update(
        matches_per_day=[per_day[c] for c in range(k)],
        home_teams_per_day=[sum(p[c] == "H" for p in pat) for c in range(k)],
        away_teams_per_day=[sum(p[c] == "A" for p in pat) for c in range(k)],
        home_teams_per_day_by_pot=[[sum(pat[v][c] == "H" for v in range(n) if pot_of(v) == p)
                                    for p in sorted({pot_of(v) for v in range(n)})] for c in range(k)],
        breaks_total=sum(_breaks(p) for p in pat), max_breaks_team=max(_breaks(p) for p in pat),
        day_of_match=[[h, a, d] for (h, a), d in zip(arcs, day)])
    out["balanced_days_note"] = (f"every match day is a perfect matching ({n // 2} matches covering all {n} teams) "
                                 f"and every match has one host, so every match day is {n // 2} home vs {n // 2} away "
                                 f"in every proper colouring; the colouring above is such a colouring")
    out["every_day_balanced_exists"] = all(h == n // 2 for h in out["colouring"]["home_teams_per_day"])

    # refinement 1: within every pot, the home teams of every match day differ by at most one from half the pot
    pots = sorted({pot_of(v) for v in range(n)})
    size = Counter(pot_of(v) for v in range(n))
    m1, x1, home1, _ = _colouring_model(n, arcs, k)
    for c in range(k):
        for p in pots:
            sm = sum(home1[v][c] for v in range(n) if pot_of(v) == p)
            m1.Add(sm >= size[p] // 2)
            m1.Add(sm <= (size[p] + 1) // 2)
    t0 = time.time()
    s1, st1 = _solve(m1, workers, time_limit)
    rec = {"rule": "every match day, every pot has floor(s/2) or ceil(s/2) teams at home (s = pot size)",
           "status": st1, "seconds": round(time.time() - t0, 2)}
    if st1 in ("OPTIMAL", "FEASIBLE"):
        p1 = _venues(s1, home1, n, k)
        rec["home_teams_per_day_by_pot"] = [[sum(p1[v][c] == "H" for v in range(n) if pot_of(v) == p)
                                             for p in pots] for c in range(k)]
    out["pot_balanced_days"] = rec

    # refinement 2: fewest breaks (a break = same venue on two consecutive match days), orientation fixed
    m2, x2, home2, _ = _colouring_model(n, arcs, k, fix_days=False)
    brk = []
    for v in range(n):
        for c in range(k - 1):
            b = m2.NewBoolVar(f"b{v}_{c}")
            m2.Add(home2[v][c] == home2[v][c + 1]).OnlyEnforceIf(b)
            m2.Add(home2[v][c] != home2[v][c + 1]).OnlyEnforceIf(b.Not())
            brk.append(b)
    m2.Minimize(sum(brk))
    t0 = time.time()
    s2, st2 = _solve(m2, workers, time_limit)
    rec = {"status": st2, "seconds": round(time.time() - t0, 2)}
    if st2 in ("OPTIMAL", "FEASIBLE"):
        p2 = _venues(s2, home2, n, k)
        b2 = [_breaks(p) for p in p2]
        rec.update(breaks_total=sum(b2), lower_bound=int(s2.BestObjectiveBound()), breaks_per_team=dict(Counter(b2)),
                   max_run=max(len(list(r)) for p in p2 for _, r in groupby(p)),
                   teams_with_three_in_a_row=sum(("HHH" in p) or ("AAA" in p) for p in p2))
        assert sum(b2) == round(s2.ObjectiveValue())
    rec["note"] = ("zero breaks would need every team to alternate H/A; two teams with the same alternating pattern "
                   "never meet, so the graph would have to be bipartite. It is not (odd cycles), so breaks > 0.")
    out["fewest_breaks"] = rec

    # refinement 3: no team plays three consecutive home or three consecutive away matches
    m3, x3, home3, _ = _colouring_model(n, arcs, k, fix_days=False)
    for v in range(n):
        for c in range(k - 2):
            m3.Add(sum(home3[v][c:c + 3]) >= 1)
            m3.Add(sum(home3[v][c:c + 3]) <= 2)
    t0 = time.time()
    s3, st3 = _solve(m3, workers, time_limit)
    rec = {"rule": "no team has three consecutive home or three consecutive away matches", "status": st3,
           "seconds": round(time.time() - t0, 2)}
    if st3 in ("OPTIMAL", "FEASIBLE"):
        p3 = _venues(s3, home3, n, k)
        assert not any(("HHH" in p) or ("AAA" in p) for p in p3)
        rec.update(breaks_total=sum(_breaks(p) for p in p3), max_breaks_team=max(_breaks(p) for p in p3))
    out["no_three_in_a_row"] = rec
    return out


def cmd_schedule(a):
    import networkx as nx
    from uecl import ELEMS, IDX, OLD_DRAFT_S, add, cayley_edges, pot_of
    res = {"seed": 0, "workers": a.workers, "time_limit": a.time_limit}
    arcs = design_arcs()
    assert sorted((min(h, v), max(h, v)) for h, v in arcs) == design_edges()
    assert not nx.is_bipartite(nx.Graph(arcs))
    res["ucl_uel"] = {"design": "C36(1,4,10,17), pots = residues mod 4",
                      "orientation": "vertex v hosts v+g for g in {1,4,10,17}",
                      **schedule_design(N, arcs, 8, lambda v: v % 4, a.workers, a.time_limit)}
    print("UCL/UEL", {k: v for k, v in res["ucl_uel"].items() if k != "colouring"}, flush=True)

    # Conference League: Z18 x Z2, S = OLD_DRAFT_S = {(1,0),(17,0)}, {(2,1),(16,1)}, (9,0), (9,1)
    S = OLD_DRAFT_S
    involutions = [s for s in S if add(s, s) == (0, 0)]
    pairs = [s for s in S if s not in involutions and s[0] < 9]    # one of each pair {s, -s}: (1,0), (2,1)
    assert sorted(involutions) == [(9, 0), (9, 1)] and sorted(pairs) == [(1, 0), (2, 1)]
    uarcs = [(IDX[g], IDX[add(g, s)]) for g in ELEMS for s in pairs]
    uarcs += [(IDX[g], IDX[add(g, (9, 0))]) for g in ELEMS if g[0] < 9]      # (9,0): the side a < 9 hosts
    uarcs += [(IDX[g], IDX[add(g, (9, 1))]) for g in ELEMS if g[0] >= 9]     # (9,1): the side a >= 9 hosts
    assert sorted((min(h, v), max(h, v)) for h, v in uarcs) == cayley_edges(OLD_DRAFT_S)
    res["uecl"] = {"design": "Cay(Z18 x Z2, OLD_DRAFT_S), pots = cosets of <(3,0)>",
                   "S": [list(s) for s in S],
                   "orientation": ("g hosts g+s for s in {(1,0),(2,1)}; for the involution (9,0) the endpoint with "
                                   "first coordinate < 9 hosts, for (9,1) the endpoint with first coordinate >= 9 "
                                   "hosts (so every team has one home and one away game among the two involutions)"),
                   "bipartite": bool(nx.is_bipartite(nx.Graph(uarcs))),
                   **schedule_design(N, uarcs, 6, lambda v: pot_of(ELEMS[v]), a.workers, a.time_limit)}
    print("UECL", {k: v for k, v in res["uecl"].items() if k != "colouring"}, flush=True)
    write("schedule", res)


# =========================================================================== seating model (pots fixed)
def seating_model(field, edges, cap, pot_vertex=None, r=2):
    """CP-SAT model of seating `field` on the graph `edges` with the pots fixed: pot p goes to the vertices v with
    pot_vertex[v] == p (default: v mod 4). As census_assign.seat, but with the pot split given, so (R1) holds by the
    design. Variables w[(v, i)]: vertex v holds a team of type i = (pot, association); teams of one type are
    interchangeable. Returns (model, w, types)."""
    n = len(pot_vertex) if pot_vertex is not None else N
    if pot_vertex is None:
        pot_vertex = [v % 4 for v in range(n)]
    types = sorted(Counter(zip(field.pot, field.assoc)).items())
    m = cp_model.CpModel()
    w = {(v, i): m.NewBoolVar(f"w{v}_{i}") for v in range(n) for i, ((p, _), _) in enumerate(types)
         if p == pot_vertex[v]}
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    for v in range(n):
        m.AddExactlyOne(w[k] for k in w if k[0] == v)
    for i, (_, count) in enumerate(types):
        m.Add(sum(w[k] for k in w if k[1] == i) == count)
    sizes = field.assoc_sizes()
    by_assoc = {a: [i for i, ((_, b), _) in enumerate(types) if b == a] for a in sizes}
    for a, idx in by_assoc.items():
        if sizes[a] > cap:                                  # (R3)
            for v in range(n):
                m.Add(sum(w[(u, i)] for u in nb[v] for i in idx if (u, i) in w) <= cap)
        if sizes[a] >= 2:                                   # (R2)
            for u, v in edges:
                m.Add(sum(w[(x, i)] for x in (u, v) for i in idx if (x, i) in w) <= 1)
    return m, w, types


def threes(field, matches):
    """Teams that face three clubs of one association."""
    opp = [[] for _ in range(field.n)]
    for x, y in matches:
        opp[x].append(y)
        opp[y].append(x)
    return sum(any(c == 3 for c in Counter(field.assoc[y] for y in opp[x]).values()) for x in range(field.n))


# =========================================================================== ceremony
_CACHE = {}


def ceremony_draw(field, cap, rng, srng, edges=None, stats=None):
    """One ball-by-ball design draw. Pots are emptied in order 1..4, teams of a pot come out in random order, and
    each team goes to a vertex of its pot (residue class) chosen uniformly among the free vertices that keep a full
    seating feasible (shuffle the free vertices, take the first that a CP-SAT completion check accepts, as in
    core/uefa.py). `rng` drives the draw, `srng` only the solver seeds, so the draw depends on `rng` and on the
    feasibility statuses alone. Returns vertex_of_team (list), or None on a deadlock."""
    edges = edges or design_edges()
    m, w, types = seating_model(field, edges, cap)
    tidx = {t: next(i for i, (key, _) in enumerate(types) if key == (field.pot[t], field.assoc[t]))
            for t in range(field.n)}
    last = None
    calls = rejects = unknown = 0
    vertex_of = [None] * field.n
    free = set(range(N))

    def completes(v, i):
        nonlocal last, calls, unknown
        if last is not None and last.get(v) == i:
            return True
        calls += 1
        trial = m.Clone()
        trial.Add(w[(v, i)] == 1)
        s = cp_model.CpSolver()
        s.parameters.num_search_workers = 1
        s.parameters.random_seed = srng.randrange(1 << 30)
        s.parameters.max_time_in_seconds = 60
        st = s.Solve(trial)
        if st == cp_model.UNKNOWN:
            unknown += 1
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return False
        last = {vv: ii for (vv, ii), var in w.items() if s.Value(var)}
        return True

    for p in range(field.n_pots):
        order = [t for t in range(field.n) if field.pot[t] == p]
        rng.shuffle(order)
        for t in order:
            cands = sorted(v for v in free if v % 4 == p)
            rng.shuffle(cands)
            for v in cands:
                if completes(v, tidx[t]):
                    break
                rejects += 1
            else:
                return None
            vertex_of[t] = v
            free.discard(v)
            m.Add(w[(v, tidx[t])] == 1)
    if stats is not None:
        stats.update(solver_calls=calls, rejections=rejects, unknown=unknown)
    return vertex_of


def _ceremony_job(job):
    name, cap, seed = job
    if name not in _CACHE:
        _CACHE[name] = fields.load_real(name)[0]
    f = _CACHE[name]
    edges = design_edges()
    rng, srng = random.Random(seed), random.Random(seed ^ 0x5EED)
    st = {}
    w0, c0 = time.perf_counter(), time.process_time()
    vertex_of = ceremony_draw(f, cap, rng, srng, edges, st)
    rec = {"field": name, "seed": seed, "wall_s": time.perf_counter() - w0, "cpu_s": time.process_time() - c0,
           "ok": vertex_of is not None, **st}
    if vertex_of is None:
        return rec, None
    team_on = {v: t for t, v in enumerate(vertex_of)}
    matches = [(team_on[u], team_on[v]) for u, v in edges]
    adj = clusters.adjacency(N, matches)
    e5 = clusters.internal_edges(adj, 5)
    rec.update(violations=len(rules.violations(f, matches, cap=cap)), D5=int(e5.max()),
               mean5=float(e5.mean()), threes=threes(f, matches),
               pots_ok=all(vertex_of[t] % 4 == f.pot[t] for t in range(f.n)))
    return rec, vertex_of


def cmd_ceremony(a):
    names = {"ucl": UCL, "uel": UEL, "all": UCL + UEL}[a.fields]
    jobs = [(nm, CAP[nm], a.seed * 1_000_003 + j * 100_000 + i) for j, nm in enumerate(names) for i in range(a.draws)]
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(_ceremony_job, jobs, chunksize=4)
    total = time.time() - t0
    out = {"seed": a.seed, "draws_per_field": a.draws, "procs": a.procs, "total_wall_s": round(total, 1),
           "machine": _machine(), "design": "C36(" + ",".join(map(str, GENS)) + "), pot p on residue p mod 4",
           "procedure": ("pots 1-4 in order; teams of a pot in random order; each team to a uniformly random vertex "
                         "of its residue class among the free ones that keep a full seating feasible (CP-SAT "
                         "completion check, single-threaded)"),
           "fields": {}}
    npz = {}
    for nm in names:
        rs = [(r, v) for r, v in res if r["field"] == nm]
        ok = [r for r, v in rs if r["ok"]]
        rec = {"cap": CAP[nm], "draws": len(rs), "deadlocks": len(rs) - len(ok),
               "solver_unknown": sum(r.get("unknown", 0) for r, _ in rs),
               "all_pass_rules": all(r["violations"] == 0 for r in ok),
               "all_pots_on_residues": all(r["pots_ok"] for r in ok),
               "D5_values": sorted({r["D5"] for r in ok}),
               "mean_internal_5set_values": sorted({round(r["mean5"], 10) for r in ok}),
               "wall_s": _timing([r["wall_s"] for r, _ in rs]), "cpu_s": _timing([r["cpu_s"] for r, _ in rs]),
               "solver_calls": _timing([r["solver_calls"] for r in ok]),
               "rejections": dist([r["rejections"] for r in ok])}
        assert rec["all_pass_rules"] and rec["all_pots_on_residues"] and rec["D5_values"] == [6]
        if CAP[nm] == 3:
            rec["teams_facing_three"] = dist([r["threes"] for r in ok])
        out["fields"][nm] = rec
        npz[f"vertex_of_{nm}"] = np.array([v for _, v in rs if v is not None], dtype=np.int8)
        npz[f"seed_{nm}"] = np.array([r["seed"] for r, v in rs if v is not None], dtype=np.int64)
        print(nm, {k: v for k, v in rec.items() if k not in ("wall_s", "cpu_s")}, flush=True)
    f, _ = fields.load_real(ENSEMBLE_FIELD)                 # match lists of the 2025/26 draws (team indices)
    E = []
    for vo in npz[f"vertex_of_{ENSEMBLE_FIELD}"]:
        team_on = {int(v): t for t, v in enumerate(vo)}
        E.append(sorted(tuple(sorted((team_on[u], team_on[v]))) for u, v in design_edges()))
    npz["edges_" + ENSEMBLE_FIELD] = np.array(E, dtype=np.uint8)
    np.savez_compressed(OUT / f"ceremony_edges{a.tag}.npz", **npz)
    out["deadlocks_total"] = sum(r["deadlocks"] for r in out["fields"].values())
    write("ceremony" + a.tag, out)


def _timing(xs):
    return {"median": float(np.median(xs)), "p95": float(np.percentile(xs, 95)), "mean": float(np.mean(xs)),
            "max": float(np.max(xs))}


def _machine():
    import os
    import platform
    import subprocess
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        cpu = ""
    return {"platform": platform.platform(), "cpu": cpu or platform.processor(), "cores": os.cpu_count()}


# =========================================================================== count
def residue_symmetries():
    """The maps x -> x + 1 and x -> -x are automorphisms of C36(1,4,10,17) and act on the residue classes mod 4 as
    r -> r + 1 and r -> -r; they generate the dihedral group D4 on Z4 (order 8). Returns its 8 permutations."""
    E = set(design_edges())
    for f_ in (lambda x: (x + 1) % N, lambda x: (-x) % N):
        assert {(min(f_(u), f_(v)), max(f_(u), f_(v))) for u, v in E} == E
    rot = (1, 2, 3, 0)
    ref = (0, 3, 2, 1)
    group = {(0, 1, 2, 3)}
    while True:
        new = {tuple(g[h[r]] for r in range(4)) for g in group for h in (rot, ref)} | group
        if new == group:
            return sorted(group)
        group = new


def count_mapping(field, cap, pot_to_res, time_limit, seed):
    """Enumerate the type-level seatings with pot p on residue class pot_to_res[p]. Returns (solutions, complete)."""
    pv = [pot_to_res.index(v % 4) for v in range(N)]        # pot held by vertex v
    m, w, types = seating_model(field, design_edges(), cap, pot_vertex=pv)

    class CB(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            super().__init__()
            self.n = 0

        def on_solution_callback(self):
            self.n += 1

    s = cp_model.CpSolver()
    s.parameters.enumerate_all_solutions = True
    s.parameters.num_search_workers = 1
    s.parameters.random_seed = seed
    s.parameters.max_time_in_seconds = time_limit
    cb = CB()
    st = s.Solve(m, cb)
    return cb.n, st == cp_model.OPTIMAL, s.StatusName(st), types


def cmd_count(a):
    D4 = residue_symmetries()
    assert len(D4) == 8
    orbits, seen = [], set()
    for p in permutations(range(4)):
        if p in seen:
            continue
        orb = sorted({tuple(g[p[q]] for q in range(4)) for g in D4})
        seen |= set(orb)
        orbits.append(orb)
    assert len(orbits) == 3 and all(len(o) == 8 for o in orbits)
    ident = (0, 1, 2, 3)
    orbits.sort(key=lambda o: ident not in o)                # the design's own mapping first
    out = {"seed": a.seed, "time_limit_per_mapping_s": a.time_limit,
           "what_is_counted": ("labelled seatings: bijections team -> vertex of C36(1,4,10,17) obeying (R1)-(R3) with "
                               "the cap; teams of one pot and association are distinct. A type-level solution "
                               "(which (pot, association) sits on each vertex) stands for prod_i n_i! seatings, n_i "
                               "the size of type i"),
           "pot_mappings": ("pot p on residue class pi(p). x -> x+1 and x -> -x are automorphisms (checked) acting on "
                            "residues as the dihedral group D4, so pi and g o pi (g in D4) have the same number of "
                            "seatings (compose a seating with the automorphism). The 24 mappings fall into 3 D4-orbits "
                            "of 8; one representative of each is enumerated"),
           "orbits": [[list(p) for p in o] for o in orbits], "fields": {}}
    for nm in (ENSEMBLE_FIELD, a.uel_field):
        f, _ = fields.load_real(nm)
        cap = CAP[nm]
        rows = []
        for oi, orb in enumerate(orbits):
            rep = orb[0] if oi else ident
            t0 = time.time()
            n_sol, complete, status, types = count_mapping(f, cap, list(rep), a.time_limit, a.seed)
            rows.append({"orbit": oi, "representative": list(rep), "type_solutions": n_sol, "complete": complete,
                         "status": status, "seconds": round(time.time() - t0, 1)})
            print(nm, rows[-1], flush=True)
        mult = math.prod(math.factorial(c) for _, c in types)
        canon = rows[0]
        total_types = sum(8 * r["type_solutions"] for r in rows)
        all_exact = all(r["complete"] for r in rows)
        rec = {"cap": cap, "types": len(types), "type_sizes": sorted((c for _, c in types), reverse=True),
               "multiplicity_prod_factorials": mult, "per_orbit": rows,
               "design_mapping": {"type_solutions": canon["type_solutions"], "exact": canon["complete"],
                                  "seatings": canon["type_solutions"] * mult,
                                  "seatings_log10": math.log10(canon["type_solutions"] * mult) if canon["type_solutions"] else None,
                                  "kind": "exact" if canon["complete"] else "lower bound"},
               "all_24_mappings": {"type_solutions": total_types, "exact": all_exact,
                                   "seatings": total_types * mult,
                                   "seatings_log10": math.log10(total_types * mult) if total_types else None,
                                   "kind": "exact" if all_exact else "lower bound"}}
        out["fields"][nm] = rec
        print(nm, {k: v for k, v in rec.items() if k != "per_orbit"}, flush=True)
    write("count", out)


# =========================================================================== ensemble
def season_ranks(edges, mu, seasons, rng):
    """team_effects.simulate (model (c): independent Poisson goals from Elo, neutral venue, ties by goal
    difference, goals for, then at random), returning the rank of every team in every season (0 = top)."""
    e = np.asarray(edges)
    a, b = e[:, 0], e[:, 1]
    ga = rng.poisson(mu[a, b], size=(seasons, len(e)))
    gb = rng.poisson(mu[b, a], size=(seasons, len(e)))
    pa = np.where(ga > gb, 3, np.where(ga == gb, 1, 0))
    pb = np.where(gb > ga, 3, np.where(ga == gb, 1, 0))
    n = mu.shape[0]
    pts, gd, gf = (np.zeros((seasons, n)) for _ in range(3))
    for M, idx, val in ((pts, a, pa), (pts, b, pb), (gd, a, ga - gb), (gd, b, gb - ga), (gf, a, ga), (gf, b, gb)):
        np.add.at(M.T, idx, val.T)
    key = pts * 1e6 + (gd + 200) * 1e3 + gf + rng.random((seasons, n))
    return (-key).argsort(axis=1).argsort(axis=1)


def cmd_ensemble(a):
    from implications import G2, elo_snapshot, load_draw
    from team_effects import goal_rates, simulate
    f, real = fields.load_real(ENSEMBLE_FIELD)
    nodes = sorted(load_draw(ENSEMBLE_FIELD)["nodes"], key=lambda x: (x["pot"], x["id"]))
    ids = [x["id"] for x in nodes]
    snap = elo_snapshot()
    elo = np.array([snap[i] for i in ids])
    mu = goal_rates(elo)
    g = [ids.index(t) for t in G2]

    # check season_ranks against team_effects.simulate on the real draw (same generator state -> same numbers)
    p24_ref = simulate(real, mu, 500, np.random.default_rng(0))[0]
    p24_new = (season_ranks(real, mu, 500, np.random.default_rng(0)) < 24).mean(0)
    assert np.allclose(p24_ref, p24_new)

    z = np.load(HERE.parent / "out" / "implications" / "team_effects_uefa.npz")
    assert [str(x) for x in z["names"]] == ids
    R = z["R"]
    assert (R[:36, 0] == 0).all()                           # edges[0] is the real draw
    uefa = [e.astype(np.int64) for e in z["edges"][1:]]
    cz = np.load(OUT / "ceremony_edges.npz")
    design = [e.astype(np.int64) for e in cz["edges_" + ENSEMBLE_FIELD]]
    real_internal = sum(1 for u, v in real if u in g and v in g)

    out = {"field": ENSEMBLE_FIELD, "group": G2, "real_draw_internal": real_internal, "seasons_per_draw": a.seasons,
           "seed": a.seed, "model": "team_effects model (c): Elo Poisson goals, neutral venue (goal_rates, simulate)",
           "sources": {"uefa": "out/implications/team_effects_uefa.npz (UEFA's procedure, no cap; edges[1:])",
                       "design": "out/deploy/ceremony_edges.npz (deploy.py ceremony, cap 3)"},
           "procedures": {}}
    for pname, draws, sd in (("uefa", uefa, a.seed), ("design", design, a.seed + 1)):
        rng = np.random.default_rng(sd)
        d5, mean5, inter, joint, noise = [], [], [], [], []
        for e in draws:
            adj = clusters.adjacency(N, e)
            assert (adj.sum(1) == 8).all()
            e5 = clusters.internal_edges(adj, 5)
            d5.append(int(e5.max()))
            mean5.append(float(e5.mean()))
            inter.append(int(sum(adj[x, y] for i, x in enumerate(g) for y in g[i + 1:])))
            rk = season_ranks(e, mu, a.seasons, rng)
            p = float((rk[:, g] < 24).all(1).mean())
            joint.append(p)
            noise.append(p * (1 - p) / a.seasons)
        var = float(np.var(joint, ddof=1))
        out["procedures"][pname] = {
            "draws": len(draws), "D5": dist(d5), "G2_internal": dist(inter),
            "G2_joint_top24": {"mean": float(np.mean(joint)), "sd": float(np.sqrt(var)),
                               "mc_noise_sd": float(np.sqrt(np.mean(noise))),
                               "sd_noise_corrected": float(np.sqrt(max(var - np.mean(noise), 0.0))),
                               "min": float(min(joint)), "max": float(max(joint)),
                               "q05": float(np.quantile(joint, 0.05)), "q95": float(np.quantile(joint, 0.95))},
            "mean_internal_all_5sets": {"min": min(mean5), "max": max(mean5),
                                        "theory": 144 * math.comb(34, 3) / math.comb(36, 5)}}
        print(pname, out["procedures"][pname], flush=True)
    write("ensemble", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["schedule", "ceremony", "count", "ensemble"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8, help="CP-SAT workers for schedule")
    ap.add_argument("--time-limit", type=float, default=120)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seasons", type=int, default=2000)
    ap.add_argument("--uel-field", default="uel-25-26")
    ap.add_argument("--fields", default="all", choices=["ucl", "uel", "all"], help="ceremony: which real fields")
    ap.add_argument("--gens", default=None, help="ceremony: circulant generators, e.g. 1,8,10,17 (default 1,4,10,17)")
    ap.add_argument("--cap", type=int, default=None, help="ceremony: country cap for every field (default: UCL 3, UEL 2)")
    ap.add_argument("--tag", default="", help="ceremony: suffix of the output files, e.g. _ucl_c36_1_8_10_17")
    a = ap.parse_args()
    global GENS
    if a.gens:
        GENS = tuple(int(x) for x in a.gens.split(","))
    if a.cap:
        CAP.update({f: a.cap for f in UCL + UEL})
    OUT.mkdir(parents=True, exist_ok=True)
    {"schedule": cmd_schedule, "ceremony": cmd_ceremony, "count": cmd_count, "ensemble": cmd_ensemble}[a.cmd](a)


if __name__ == "__main__":
    main()
