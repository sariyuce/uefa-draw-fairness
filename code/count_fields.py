"""Valid fields of the 2025/26 Champions League profile 6 5 4^2 3 2^3 1^8, and the exact type-level model.

A table T = (n[a][p]) gives the number of clubs of association a in pot p (rows = associations, columns =
pots, every column sums to 9; equal-size associations are interchangeable). A table is valid if some match
graph obeys (R1)-(R3) of core/rules.py. Definitions, the exactness proof of the type-level integer program,
the counting method and the results: Appendix C of the paper.

  python3 code/count_fields.py <cmd> [--procs 9]

  cores      every core orbit (rows of the 6-, 5-, 4-, 4- and 3-club associations, up to relabelling the pots):
             free model (pairs relaxed to single clubs), an explicit draw of it checked with rules.py, and for
             every placement of the three 2-club associations a certificate (Lemma 3: relabel the draw; Lemma 4:
             swap) or 'residual'. -> out/fields/cores.npz, cores.log, residual_todo.json (~30 min)
  residual   exact type model, pairs as their own types, for the residual tables; feasible solutions are
             realised and checked. -> out/fields/residual.json
  summary    valid / invalid tables, labelled and up to relabelling the pots, cross-checked with an
             independent Burnside count. -> out/fields/count.json
  validate   type-level model against the club-level CP-SAT model (core/model.py) on --tables random tables
             (uniform, at the boundary of the single-association condition, residual, one step past it),
             with the counting run's certificate rebuilt as an explicit draw. -> out/fields/validate.json
  others     random tables passing the single-association condition for all 187 admissible profiles: does
             the type model find an invalid one? -> out/fields/other_profiles.json

Library: build_type_model / type_solve (the integer program), realize (type solution -> club-level draw),
table_field (table -> core.fields.Field), certified_draw (the explicit draw behind the count for one table).
"""
from __future__ import annotations

import sys
from itertools import combinations, combinations_with_replacement, permutations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402

from core import fields  # noqa: E402

R, CAP, POT = 2, 2, 9                # opponents per pot, association cap, pot size


# ----------------------------------------------------------------------------- the type-level model
def types_of(rows, merge_singletons=True):
    """Types of a table: (assoc, pot, n). With merge_singletons, all clubs of single-club associations in
    a pot form one 'free' type (assoc = -1 - pot): they may meet each other and no cap binds them."""
    P = len(rows[0])
    out = []
    for a, row in enumerate(rows):
        if merge_singletons and sum(row) == 1:
            continue
        out += [(a, p, row[p]) for p in range(P) if row[p]]
    if merge_singletons:
        for p in range(P):
            s = sum(row[p] for row in rows if sum(row) == 1)
            if s:
                out.append((-1 - p, p, s))
    return out


def build_type_model(rows, merge_singletons=True, r=R, cap=CAP):
    """CP-SAT model of 'does table `rows` admit a valid draw?' at the type level.

    y[i, j] (i < j, different associations) = number of matches between type i and type j;
    z[i] = number of matches inside a free type (merged single-club associations of one pot).
      (T1) sum_{j in pot q} y[i, j] (+ 2 z[i] if q is i's own pot) = r * n_i      for every type i, pot q
      (T3) sum_{j in assoc b} y[i, j] <= cap * n_i      for every type i and association b with > cap clubs
      (T0) 0 <= y[i, j] <= min(n_i n_j, r n_i, r n_j),  0 <= z[i] <= min(C(n_i, 2), n_i)
    """
    ty = types_of(rows, merge_singletons)
    size = {a: sum(row) for a, row in enumerate(rows)}
    P = len(rows[0])
    m = cp_model.CpModel()
    y, z = {}, {}
    for i, j in combinations(range(len(ty)), 2):
        (ai, _, ni), (aj, _, nj) = ty[i], ty[j]
        if ai != aj:
            y[i, j] = m.NewIntVar(0, min(ni * nj, r * ni, r * nj), f"y{i}_{j}")
    for i, (a, p, n) in enumerate(ty):
        if a < 0 and n >= 2:
            z[i] = m.NewIntVar(0, min(n * (n - 1) // 2, n * r // 2), f"z{i}")

    def yv(i, j):
        return y.get((min(i, j), max(i, j)))

    for i, (a, p, n) in enumerate(ty):
        for q in range(P):
            terms = [yv(i, j) for j in range(len(ty)) if j != i and ty[j][1] == q and yv(i, j) is not None]
            if q == p and i in z:
                terms.append(2 * z[i])
            m.Add(sum(terms) == r * n)
        for b, sb in size.items():
            if b != a and sb > cap:
                terms = [yv(i, j) for j in range(len(ty)) if ty[j][0] == b]
                m.Add(sum(terms) <= cap * n)
    return m, y, z, ty


def type_solve(rows, merge_singletons=True, time_limit=60.0, workers=1, seed=0, r=R, cap=CAP):
    """Return (status, solution) with status FEASIBLE / INFEASIBLE / UNKNOWN; solution = (ty, y, z) values."""
    m, y, z, ty = build_type_model(rows, merge_singletons, r, cap)
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = workers
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.random_seed = seed
    st = s.Solve(m)
    if st == cp_model.INFEASIBLE:
        return "INFEASIBLE", None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "UNKNOWN", None
    return "FEASIBLE", (ty, {k: s.Value(v) for k, v in y.items()}, {k: s.Value(v) for k, v in z.items()})


# ----------------------------------------------------------------------------- tables as club-level fields
def table_field(rows):
    """Club-level Field of a table: clubs numbered pot by pot, association ids = row indices."""
    names, pot, assoc = [], [], []
    P = len(rows[0])
    for p in range(P):
        for a, row in enumerate(rows):
            for k in range(row[p]):
                names.append(f"a{a}p{p}#{k}")
                pot.append(p)
                assoc.append(a)
    return fields.Field(names, pot, assoc, [f"a{a}" for a in range(len(rows))])


def clubs_of_types(rows, ty):
    """Club indices (as in table_field) of each type."""
    f = table_field(rows)
    out = []
    for a, p, n in ty:
        if a >= 0:
            vs = [v for v in range(f.n) if f.assoc[v] == a and f.pot[v] == p]
        else:
            vs = [v for v in range(f.n) if f.pot[v] == p and sum(rows[f.assoc[v]]) == 1]
        assert len(vs) == n
        out.append(vs)
    return f, out


# ----------------------------------------------------------------------------- constructive realisation
def _equitable_split(n, targets, pots, assocs, n_pots, Y, r=R, cap=CAP, big=()):
    """Split the aggregate degree vector Y (over target types) of a type with n clubs into n integer per-club
    vectors with every coordinate in {floor(Y/n), ceil(Y/n)}, each obeying the per-club rules (pot sums = r,
    big-association sums <= cap). Exists by total unimodularity (Baum-Trotter); found here with CP-SAT."""
    m = cp_model.CpModel()
    d = [[m.NewIntVar(Y[k] // n, -(-Y[k] // n), "") for k in range(len(targets))] for _ in range(n)]
    for k in range(len(targets)):
        m.Add(sum(d[v][k] for v in range(n)) == Y[k])
    for v in range(n):
        for q in range(n_pots):
            m.Add(sum(d[v][k] for k in range(len(targets)) if pots[k] == q) == r)
        for b in big:
            ks = [k for k in range(len(targets)) if assocs[k] == b]
            if ks:
                m.Add(sum(d[v][k] for k in ks) <= cap)
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    assert s.Solve(m) in (cp_model.OPTIMAL, cp_model.FEASIBLE), "equitable split failed"
    return [[s.Value(x) for x in row] for row in d]


def _bipartite(degA, degB):
    """Simple bipartite graph with the given degree sequences (Gale-Ryser greedy); list of (i, j)."""
    remB = list(degB)
    edges = []
    for i in sorted(range(len(degA)), key=lambda i: -degA[i]):
        js = sorted(range(len(remB)), key=lambda j: -remB[j])[:degA[i]]
        assert len(js) == degA[i] and all(remB[j] > 0 for j in js), "not bigraphic"
        for j in js:
            remB[j] -= 1
            edges.append((i, j))
    assert all(x == 0 for x in remB)
    return edges


def _graph(deg):
    """Simple graph with the given degree sequence (Havel-Hakimi); list of (i, j)."""
    rem = list(deg)
    edges = []
    while any(rem):
        i = max(range(len(rem)), key=lambda k: rem[k])
        others = sorted((k for k in range(len(rem)) if k != i), key=lambda k: -rem[k])[:rem[i]]
        assert len(others) == rem[i] and all(rem[k] > 0 for k in others), "not graphic"
        for k in others:
            rem[k] -= 1
            edges.append((min(i, k), max(i, k)))
        rem[i] = 0
    return edges


def realize(rows, sol, r=R, cap=CAP, fast=True):
    """Turn a type-level solution into a club-level draw (edge list on table_field(rows)), following the
    exactness proof: equitable per-club split of every type's degree vector, then a simple bipartite graph
    (or, inside a free type, a simple graph) with those nearly regular degrees for every pair of types.
    fast: try the greedy split first (checked), fall back to the exact CP-SAT split."""
    ty, y, z = sol
    f, members = clubs_of_types(rows, ty)
    size = {a: sum(row) for a, row in enumerate(rows)}
    big = [b for b, s in size.items() if s > cap]
    T = len(ty)
    deg = {}                                   # deg[i, j][v] = club v of type i: neighbours of type j
    for i, (a, p, n) in enumerate(ty):
        targets, pots, assocs, Y = [], [], [], []
        for j in range(T):
            if j == i:
                if i in z:
                    targets.append("self"); pots.append(p); assocs.append("self"); Y.append(2 * z[i])
                continue
            key = (min(i, j), max(i, j))
            if key in y:
                targets.append(j); pots.append(ty[j][1]); assocs.append(ty[j][0]); Y.append(y[key])
        bb = [b for b in big if b != a]
        d = _fast_split(n, targets, pots, assocs, Y, bb, len(rows[0]), r, cap) if fast else None
        if d is None:
            d = _equitable_split(n, targets, pots, assocs, len(rows[0]), Y, r, cap, bb)
        for k, t in enumerate(targets):
            deg[i, t] = [row[k] for row in d]
    edges = []
    for (i, j), val in y.items():
        if val:
            for u, v in _bipartite(deg[i, j], deg[j, i]):
                edges.append((members[i][u], members[j][v]))
    for i, val in z.items():
        if val:
            for u, v in _graph(deg[i, "self"]):
                edges.append((members[i][u], members[i][v]))
    return f, [(min(u, v), max(u, v)) for u, v in edges]


# ----------------------------------------------------------------------------- enumeration of tables
PROFILE_2526 = (6, 5, 4, 4, 3, 2, 2, 2) + (1,) * 8
CORE = (6, 5, 4, 4, 3)                   # associations with more than CAP clubs: the cap (R3) binds only these
PERMS = list(permutations(range(4)))


def comps(x, P=4):
    """Compositions of x into P parts (clubs of one association per pot), in lexicographic order."""
    return [c for c in product(range(x + 1), repeat=P) if sum(c) == x]


def guyon_ok(c, pot=POT):
    """Single-association condition (Guyon et al., Prop. C.1, as in checks.check_potcount): the s clubs need
    2s opponents in every pot q, and each of the pot-q clubs of other associations takes at most 2 of them,
    so s + n_q <= 9 for every pot q."""
    return sum(c) + max(c) <= pot


def core_orbits():
    """All core tables (rows A6, A5, A4, A4', A3; the two 4-rows unordered) with every association passing
    guyon_ok and every column sum <= 9, up to relabelling the pots.

    Returns (reps, orbit, lists, pmap): reps is an int array (k, 5) of indices into lists = the admissible
    compositions of 6, 5, 4, 4, 3 (the S4-minimal labelled representative, 4-rows sorted), orbit[k] the number
    of labelled core tables in the orbit, pmap[r][g, i] the index of composition i of row r with its pots
    permuted by PERMS[g]."""
    C = {s: [c for c in comps(s) if guyon_ok(c)] for s in set(CORE)}
    lists = [C[s] for s in CORE]
    arr = [np.array(L, dtype=np.int64) for L in lists]
    idx = [{c: i for i, c in enumerate(L)} for L in lists]
    pmap = [np.array([[idx[r][tuple(c[g[p]] for p in range(4))] for c in lists[r]] for g in PERMS])
            for r in range(5)]                          # pmap[r][g, i]: index of composition i with pots permuted by g
    n = [len(L) for L in lists]
    i4a, i4b = np.triu_indices(n[2])                    # unordered pair of 4-rows (i4a <= i4b)
    tri = np.stack(np.meshgrid(np.arange(len(i4a)), np.arange(n[4]), indexing="ij"), -1).reshape(-1, 2)
    t4a, t4b, t3 = i4a[tri[:, 0]], i4b[tri[:, 0]], tri[:, 1]
    s_tri = arr[2][t4a] + arr[3][t4b] + arr[4][t3]
    keys_all, reps = [], []

    def key(a6, a5, lo, hi, a3):
        return (((a6 * n[1] + a5) * n[2] + lo) * n[3] + hi) * n[4] + a3

    for a6 in range(n[0]):
        for a5 in range(n[1]):
            room = POT - arr[0][a6] - arr[1][a5]
            ok = (s_tri <= room).all(axis=1)
            b4a, b4b, b3 = t4a[ok], t4b[ok], t3[ok]
            if not len(b3):
                continue
            own = key(a6, a5, b4a, b4b, b3)
            can = own.copy()
            for g in range(len(PERMS)):
                x, yy = pmap[2][g][b4a], pmap[3][g][b4b]
                kg = key(pmap[0][g][a6], pmap[1][g][a5], np.minimum(x, yy), np.maximum(x, yy), pmap[4][g][b3])
                np.minimum(can, kg, out=can)
            keys_all.append(can)
            sel = own == can
            reps.append(np.stack([np.full(sel.sum(), a6), np.full(sel.sum(), a5), b4a[sel], b4b[sel], b3[sel]], 1))
    keys_all = np.concatenate(keys_all)
    reps = np.concatenate(reps)
    u, cnt = np.unique(keys_all, return_counts=True)
    rk = key(reps[:, 0], reps[:, 1], reps[:, 2], reps[:, 3], reps[:, 4])
    order = np.argsort(rk)
    reps = reps[order]
    assert (u == rk[order]).all()
    return reps, cnt, lists, pmap


def core_rows(rep, lists):
    return [tuple(int(v) for v in lists[r][int(rep[r])]) for r in range(5)]


# ----------------------------------------------------------------------------- free model of a core table
C2 = comps(2)                                          # pot patterns of a two-club association
PLACEMENTS = list(combinations_with_replacement(range(len(C2)), 3))     # the three pairs, unordered


def pair_pots(i):
    """Pots of the two clubs of pair pattern C2[i] (p == q if both are in one pot)."""
    ps = [p for p in range(4) for _ in range(C2[i][p])]
    return ps[0], ps[1]


def sigma_of(core):
    """Small clubs (associations with at most CAP clubs) per pot."""
    return tuple(POT - sum(r[p] for r in core) for p in range(4))


def free_rows(core):
    """The free relaxation of every table with this core: all small clubs become single-club associations."""
    rows = list(core)
    for p, s in enumerate(sigma_of(core)):
        rows += [tuple(int(q == p) for q in range(4))] * s
    return rows


def full_rows(core, placement):
    """The table: core rows, the three pair rows, and the single clubs that fill the remaining places."""
    rows = list(core) + [C2[i] for i in placement]
    col = [sum(r[p] for r in rows) for p in range(4)]
    assert all(c <= POT for c in col)
    for p in range(4):
        rows += [tuple(int(q == p) for q in range(4))] * (POT - col[p])
    return rows


def free_solve(core, time_limit=60.0):
    """Free model of a core (pairs relaxed to single clubs), minimising the matches between small clubs so that
    the pairs are easy to place afterwards. Returns (status, rows, sol, matches among small clubs)."""
    rows = free_rows(core)
    m, y, z, ty = build_type_model(rows)
    free = {i for i, t in enumerate(ty) if t[0] < 0}
    m.Minimize(sum(v for (i, j), v in y.items() if i in free and j in free) + sum(z.values()))
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.max_time_in_seconds = time_limit
    st = s.Solve(m)
    if st == cp_model.INFEASIBLE:
        return "INFEASIBLE", rows, None, -1
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "UNKNOWN", rows, None, -1
    sol = (ty, {k: s.Value(v) for k, v in y.items()}, {k: s.Value(v) for k, v in z.items()})
    return "FEASIBLE", rows, sol, int(round(s.ObjectiveValue()))


def _fast_split(n, targets, pots, assocs, Y, big, n_pots=4, r=R, cap=CAP):
    """Equitable split by a balancing greedy: every club gets floor(Y/n) of each target, and the remainders go,
    target by target (largest association first), to the clubs that still miss opponents in that pot and carry
    the fewest opponents of that association so far. Returns None if the greedy gets stuck or breaks a cap (the
    caller then falls back to the exact CP-SAT split)."""
    T = len(targets)
    d = [[Y[k] // n for k in range(T)] for _ in range(n)]
    need = [[r - sum(Y[k] // n for k in range(T) if pots[k] == q) for q in range(n_pots)] for _ in range(n)]
    load = [{b: sum(Y[k] // n for k in range(T) if assocs[k] == b) for b in big} for _ in range(n)]
    tot = {b: sum(Y[k] for k in range(T) if assocs[k] == b) for b in big}
    order = sorted(range(T), key=lambda k: (-tot.get(assocs[k], -1), str(assocs[k]), pots[k]))
    for k in order:
        q, b, x = pots[k], assocs[k], Y[k] % n
        if not x:
            continue
        cand = [v for v in range(n) if need[v][q] > 0 and (b not in load[v] or load[v][b] < cap)]
        if len(cand) < x:
            return None
        cand.sort(key=lambda v: (load[v].get(b, 0), -need[v][q], v))
        for v in cand[:x]:
            d[v][k] += 1
            need[v][q] -= 1
            if b in load[v]:
                load[v][b] += 1
    if any(any(row) for row in need):
        return None
    return d


def swap_safe(sig, placement):
    """Lemma (pairs): if each pair has a pot holding at least two single clubs, the pairs never decide."""
    pc = [sum(C2[i][p] for i in placement) for p in range(4)]
    s = [sig[p] - pc[p] for p in range(4)]
    return all(s[p] >= 2 or s[q] >= 2 for p, q in map(pair_pots, placement))


def embed_positions(S, adj, placement):
    """Lemma 3: small positions (x, x') for the two clubs of each pair, all distinct, x in the pair's first pot and
    x' in its second, with no two partners adjacent in the free draw; None if there are none."""
    need = [pair_pots(i) for i in placement]

    def rec(k, used, acc):
        if k == len(need):
            return acc
        p, q = need[k]
        for x in S[p]:
            if x in used:
                continue
            for x2 in S[q]:
                if x2 != x and x2 not in used and x2 not in adj[x]:
                    got = rec(k + 1, used | {x, x2}, acc + [(x, x2)])
                    if got is not None:
                        return got
        return None
    return rec(0, frozenset(), [])


def embed(S, adj, placement):
    return embed_positions(S, adj, placement) is not None


def swap_positions(S, adj, placement):
    """Lemma 4, made explicit: put the pairs on any small positions, then move a pair club whose partner is
    adjacent onto a single club's position (in a pot with at least two single clubs) not adjacent to the
    partner. Each move removes one adjacent partner pair and creates none."""
    pos, used = [], set()
    for i in placement:
        p, q = pair_pots(i)
        x = next(v for v in S[p] if v not in used)
        used.add(x)
        x2 = next(v for v in S[q] if v not in used)
        used.add(x2)
        pos.append([x, x2])
    for _ in range(len(pos)):
        bad = [i for i, (x, x2) in enumerate(pos) if x2 in adj[x]]
        if not bad:
            break
        i = bad[0]
        p, q = pair_pots(placement[i])
        for side, (pp, other) in enumerate(((p, pos[i][1]), (q, pos[i][0]))):
            singles = [v for v in S[pp] if v not in used]
            if len(singles) >= 2:
                sgl = next(v for v in singles if v not in adj[other])
                used.discard(pos[i][side])
                used.add(sgl)
                pos[i][side] = sgl
                break
        else:
            return None
    return None if any(x2 in adj[x] for x, x2 in pos) else [tuple(x) for x in pos]


def relabel(core, placement, f_free, e_free, pos):
    """Lemma 3: the draw of the table (core, placement) obtained from a free draw by putting pair i on the small
    positions pos[i] and the single clubs on the remaining small positions. Returns (field, edges)."""
    rows = full_rows(core, placement)
    fT = table_field(rows)
    idx, seen = {}, {}
    for v in range(fT.n):
        key = (fT.assoc[v], fT.pot[v])
        idx[key + (seen.get(key, 0),)] = v
        seen[key] = seen.get(key, 0) + 1
    m, seen = {}, {}
    for v in range(f_free.n):
        a = f_free.assoc[v]
        if a < len(core):
            key = (a, f_free.pot[v])
            m[v] = idx[key + (seen.get(key, 0),)]
            seen[key] = seen.get(key, 0) + 1
    used = set()
    for i, (x, x2) in enumerate(pos):
        p, q = pair_pots(placement[i])
        row = len(core) + i
        m[x], m[x2] = idx[(row, p, 0)], idx[(row, q, 1 if p == q else 0)]
        used |= {x, x2}
    for p in range(4):
        free_pos = [v for v in range(f_free.n) if f_free.pot[v] == p and f_free.assoc[v] >= len(core)
                    and v not in used]
        singles = [v for v in range(fT.n) if fT.pot[v] == p and sum(rows[fT.assoc[v]]) == 1]
        assert len(free_pos) == len(singles)
        m.update(zip(free_pos, singles))
    return fT, [(min(m[u], m[v]), max(m[u], m[v])) for u, v in e_free]


def certified_draw(core, placement):
    """The explicit draw behind the count for one table: free draw + Lemma 3 positions, else Lemma 4, else the
    exact model with the pairs as their own types. Returns (how, field, edges)."""
    st, f, e, _ = free_draw(core)
    if st != "FEASIBLE":
        return st, None, None
    S, adj = small_positions(f, e)
    pos = embed_positions(S, adj, placement)
    how = "embed"
    if pos is None and swap_safe(sigma_of(core), placement):
        pos, how = swap_positions(S, adj, placement), "swap"
    if pos is not None:
        fT, eT = relabel(core, placement, f, e, pos)
        return how, fT, eT
    rows = full_rows(core, placement)
    st, sol = type_solve(rows, time_limit=600)
    if st != "FEASIBLE":
        return st, None, None
    fT, eT = realize(rows, sol)
    return "exact", fT, eT


# ----------------------------------------------------------------------------- symmetry of placements
C2_IDX = {c: i for i, c in enumerate(C2)}
PLACE_IDX = {P: j for j, P in enumerate(PLACEMENTS)}


def stabilizer(rep, pmap):
    """Pot permutations (indices into PERMS) that fix a core representative."""
    out = []
    for g in range(len(PERMS)):
        a6, a5, x, x2, a3 = (int(pmap[r][g][rep[r]]) for r in range(5))
        if (a6, a5, min(x, x2), max(x, x2), a3) == tuple(int(v) for v in rep):
            out.append(g)
    return out


def permute_placement(j, g):
    """Placement index j with its pots permuted by PERMS[g] (same convention as core_orbits)."""
    gg = PERMS[g]
    return PLACE_IDX[tuple(sorted(C2_IDX[tuple(C2[i][gg[p]] for p in range(4))] for i in PLACEMENTS[j]))]


def fits(sig, P):
    pc = [sum(C2[i][p] for i in P) for p in range(4)]
    return all(pc[p] <= sig[p] for p in range(4))


def fit_mask(sig):
    return sum(1 << j for j, P in enumerate(PLACEMENTS) if fits(sig, P))


def mask_words(m):
    return [(m >> (64 * w)) & ((1 << 64) - 1) for w in range(4)]


def words_mask(ws):
    return sum(int(w) << (64 * i) for i, w in enumerate(ws))


# ----------------------------------------------------------------------------- command: cores
OUT = HERE.parent / "out" / "fields"
_W = {}


def _init_worker():
    reps, cnt, lists, pmap = core_orbits()
    _W.update(reps=reps, cnt=cnt, lists=lists, pmap=pmap)


def free_draw(core):
    """Explicit valid draw of the free relaxation of a core: free model, realisation, rules check.
    Returns (status, field, edges, matches among small clubs)."""
    from core import rules
    st, rows, sol, obj = free_solve(core)
    if st != "FEASIBLE":
        return st, None, None, obj
    for fast in (True, False):                 # the greedy split first, then the exact CP-SAT split
        try:
            f, e = realize(rows, sol, fast=fast)
        except AssertionError:
            continue
        if rules.violations(f, e) == []:
            return st, f, e, obj
    return "REALISE_FAILED", None, None, obj   # never happens if the exactness proof is right


def small_positions(f, e):
    """Small clubs per pot of a free draw (all single-club associations there) and their small neighbours."""
    size = f.assoc_sizes()
    S = [[v for v in range(f.n) if f.pot[v] == p and size[f.assoc[v]] == 1] for p in range(4)]
    small = {v for ps in S for v in ps}
    adj = {v: set() for v in small}
    for u, v in e:
        if u in small and v in small:
            adj[u].add(v)
            adj[v].add(u)
    return S, adj


def core_job(ks):
    """For each core orbit: an explicit valid draw G of its free relaxation (checked with core/rules.py); then,
    for every pair placement that fits, an embedding of the pairs into the small positions of G with no two
    partners adjacent (an explicit valid draw of the table), else the swap lemma, else 'residual' (decided
    later by the exact model)."""
    res = []
    for k in ks:
        core = core_rows(_W["reps"][k], _W["lists"])
        sig = sigma_of(core)
        st, f, e, obj = free_draw(core)
        swap = emb = 0
        resid = []
        if st == "FEASIBLE":
            S, adj = small_positions(f, e)
            for j, P in enumerate(PLACEMENTS):
                if not fits(sig, P):
                    continue
                if embed(S, adj, P):
                    emb |= 1 << j
                elif swap_safe(sig, P):
                    swap |= 1 << j
                else:
                    resid.append(j)
        res.append((int(k), st, obj, swap, emb, resid))
    return res


CODE = {"FEASIBLE": 1, "INFEASIBLE": 0, "UNKNOWN": -1, "REALISE_FAILED": -3}


def _imap(func, jobs, procs):
    """Results of func over jobs, in any order, with `procs` worker processes (procs == 1: in this process)."""
    from multiprocessing import Pool
    if procs <= 1:
        if "reps" not in _W:
            _init_worker()
        for job in jobs:
            yield func(job)
        return
    with Pool(procs, initializer=_init_worker) as pool:
        yield from pool.imap_unordered(func, jobs)


def cmd_cores(a):
    """All core orbits (writes cores.npz; then run `residual` and `summary`), or with --nparts one shard: the
    core orbits k with k % nparts == part (round-robin over the orbits, which are ordered by the pot pattern of
    the 6-club association, then the 5-club one, so every shard gets the same mix of easy and extreme cores),
    including the exact model for the shard's residual tables; writes part{part}.json (then run `merge`)."""
    import json
    import platform
    import time
    reps, cnt, lists, pmap = core_orbits()
    K = len(reps) if a.limit is None else min(a.limit, len(reps))
    ks = list(range(K)) if a.nparts is None else [k for k in range(K) if k % a.nparts == a.part]
    chunks = [ks[i:i + a.chunk] for i in range(0, len(ks), a.chunk)]
    rec = {}
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if a.nparts is None else f".part{a.part}"
    log = open(OUT / f"cores{tag}.log", "w")
    nres = 0
    for c, res in enumerate(_imap(core_job, chunks, a.procs)):
        for k, st, obj, sw, em, rs in res:
            rec[k] = (CODE[st], obj, sw, em, rs)
            nres += len(rs)
        if c % 50 == 0 or c == len(chunks) - 1:
            st = [v[0] for v in rec.values()]
            msg = (f"{len(rec)}/{len(ks)} cores, {time.time() - t0:.0f}s, infeasible {st.count(0)}, "
                   f"unknown {st.count(-1)}, realise failed {st.count(-3)}, residual {nres}")
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
    if a.nparts is None:
        status = np.full(K, -2, dtype=np.int8)       # 1 feasible, 0 infeasible, -1 unknown, -3 realisation failed
        ss = np.full(K, -1, dtype=np.int16)
        swap = np.zeros((K, 4), dtype=np.uint64)
        emb = np.zeros((K, 4), dtype=np.uint64)
        resid = []
        for k, (st, obj, sw, em, rs) in rec.items():
            status[k], ss[k], swap[k], emb[k] = st, obj, mask_words(sw), mask_words(em)
            resid += [(k, j) for j in rs]
        np.savez_compressed(OUT / "cores.npz", status=status, ss=ss, swap=swap, embed=emb, reps=reps[:K],
                            orbit=cnt[:K])
        (OUT / "residual_todo.json").write_text(json.dumps(sorted(resid)))
        print("wrote", OUT / "cores.npz", f"{time.time() - t0:.0f}s")
        return
    todo = [(k, j) for k, v in rec.items() for j in v[4]]
    done = {}
    for k, j, st in _imap(residual_job, todo, a.procs):
        done[k, j] = st
    out = {"part": a.part, "nparts": a.nparts, "K": K, "host": platform.node(), "cpu": platform.processor(),
           "seconds": round(time.time() - t0, 1),
           "cores": [[k, st, obj, format(sw, "x"), format(em, "x"), [[j, done[k, j]] for j in rs]]
                     for k, (st, obj, sw, em, rs) in sorted(rec.items())]}
    (OUT / f"part{a.part}.json").write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", OUT / f"part{a.part}.json", f"{time.time() - t0:.0f}s, {len(todo)} residual tables",
          dict((s, list(done.values()).count(s)) for s in set(done.values())))


def cmd_merge(a):
    """Combine part{i}.json (i < nparts) into cores.npz, residual_todo.json and residual.json; check that every
    core orbit is covered exactly once; then write the counts (summary) if the shards cover all orbits."""
    import json
    files = sorted((q for q in OUT.glob("part*.json") if q.stem[4:].isdigit()), key=lambda q: int(q.stem[4:]))
    parts = [json.loads(q.read_text()) for q in files]
    assert parts, f"no part files in {OUT}"
    n, K = parts[0]["nparts"], parts[0]["K"]
    assert all(x["nparts"] == n and x["K"] == K for x in parts), "shards from different runs"
    assert sorted(x["part"] for x in parts) == list(range(n)), f"missing parts: {set(range(n)) - {x['part'] for x in parts}}"
    reps, cnt, lists, pmap = core_orbits()
    status = np.full(K, -2, dtype=np.int8)
    ss = np.full(K, -1, dtype=np.int16)
    swap = np.zeros((K, 4), dtype=np.uint64)
    emb = np.zeros((K, 4), dtype=np.uint64)
    todo, resid, seen = [], [], np.zeros(K, dtype=np.int64)
    for x in parts:
        for k, st, obj, sw, em, rs in x["cores"]:
            seen[k] += 1
            status[k], ss[k], swap[k], emb[k] = st, obj, mask_words(int(sw, 16)), mask_words(int(em, 16))
            todo += [(k, j) for j, _ in rs]
            resid += [[k, j, r] for j, r in rs]
    assert (seen == 1).all(), "a core orbit is missing or duplicated"
    np.savez_compressed(OUT / "cores.npz", status=status, ss=ss, swap=swap, embed=emb, reps=reps[:K], orbit=cnt[:K])
    (OUT / "residual_todo.json").write_text(json.dumps(sorted(todo)))
    (OUT / "residual.json").write_text(json.dumps(sorted(resid)))
    secs = [x["seconds"] for x in parts]
    print(f"merged {n} parts: {K} core orbits, {len(resid)} residual tables, shard time "
          f"min {min(secs):.0f}s / max {max(secs):.0f}s on {parts[0]['host']}")
    if K == len(reps):
        cmd_summary(a)


# ----------------------------------------------------------------------------- command: residual
def residual_job(item):
    """Exact type model (pairs explicit) of one table; a feasible solution is realised as a club-level draw
    and checked against the rules."""
    from core import rules
    k, j = item
    core = core_rows(_W["reps"][k], _W["lists"])
    rows = full_rows(core, PLACEMENTS[j])
    st, sol = type_solve(rows, merge_singletons=True, time_limit=600)
    if st == "FEASIBLE":
        try:
            f, e = realize(rows, sol)
            ok = rules.violations(f, e) == [] and len(e) == 144
        except AssertionError:
            ok = False
        if not ok:
            st = "REALISE_FAILED"
    return k, j, st


def cmd_residual(a):
    import json
    todo = [tuple(x) for x in json.loads((OUT / "residual_todo.json").read_text())]
    out = []
    for n, (k, j, st) in enumerate(_imap(residual_job, todo, a.procs)):
        out.append([k, j, st])
        if n % 1000 == 0:
            print(n, "of", len(todo), flush=True)
    (OUT / "residual.json").write_text(json.dumps(sorted(out)))
    print({s: sum(r[2] == s for r in out) for s in ("FEASIBLE", "INFEASIBLE", "UNKNOWN", "REALISE_FAILED")})


# ----------------------------------------------------------------------------- command: validate
def permute_rows(rows, g):
    return [tuple(row[g[p]] for p in range(4)) for row in rows]


def aggregate_ok(rows, field, edges, r=R, cap=CAP):
    """The club-level draw, summed by type, satisfies the type-level constraints (T0, T1, T3)."""
    ty = types_of(rows, merge_singletons=False)
    tid = {(a, p): i for i, (a, p, n) in enumerate(ty)}
    y = {}
    for u, v in edges:
        i, j = tid[field.assoc[u], field.pot[u]], tid[field.assoc[v], field.pot[v]]
        if ty[i][0] == ty[j][0]:
            return False
        key = (min(i, j), max(i, j))
        y[key] = y.get(key, 0) + 1
    size = {a: sum(row) for a, row in enumerate(rows)}
    for (i, j), val in y.items():
        if val > ty[i][2] * ty[j][2]:
            return False
    for i, (a, p, n) in enumerate(ty):
        for q in range(4):
            if sum(y.get((min(i, j), max(i, j)), 0) for j in range(len(ty)) if ty[j][1] == q) != r * n:
                return False
        for b, sb in size.items():
            if b != a and sb > cap and sum(y.get((min(i, j), max(i, j)), 0)
                                           for j in range(len(ty)) if ty[j][0] == b) > cap * n:
                return False
    return True


def validate_job(job):
    """One table: type model (singletons merged and not merged), realisation of a type solution, club-level
    CP-SAT model of core/model.py, and the aggregate of a club-level solution."""
    import time
    from core import model, rules
    kind, rows, extra, tl = job
    out = {"kind": kind, "rows": [list(r) for r in rows], **extra}
    t = time.time()
    st, sol = type_solve(rows, merge_singletons=True)
    out["type"], out["type_s"] = st, round(time.time() - t, 4)
    out["type_unmerged"] = type_solve(rows, merge_singletons=False)[0]
    if st == "FEASIBLE":
        f, e = realize(rows, sol)
        out["realised_ok"] = rules.violations(f, e) == []
    f = table_field(rows)
    t = time.time()
    cst, e = model.solve(f, workers=1, time_limit=tl, seed=0)
    out["club"], out["club_s"] = cst, round(time.time() - t, 3)
    if cst == "FEASIBLE":
        out["club_draw_ok"] = rules.violations(f, e) == []
        out["aggregate_ok"] = aggregate_ok(rows, f, e)
    if "core" in extra:                        # the counting run's own certificate, rebuilt as an explicit draw
        _init_core_lists()
        how, fc, ec = certified_draw(core_rows(_W["reps"][extra["core"]], _W["lists"]), PLACEMENTS[extra["placement"]])
        out["cert_built"] = how
        out["cert_ok"] = fc is not None and len(ec) == 144 and rules.violations(fc, ec) == []
    return out


def _init_core_lists():
    if "reps" not in _W:
        _init_worker()


def past_boundary(rows, rng):
    """One move past the single-association condition: a club of the 6- or 5-club association moves into the
    pot where that association already has the most clubs (so s + max goes from 9 to 10), and a small club
    moves the other way. None if no such move exists."""
    for a in rng.sample([0, 1], 2):
        r = rows[a]
        q = max(range(4), key=lambda p: (r[p], rng.random()))
        if sum(r) + r[q] != POT:
            continue
        for p in rng.sample([p for p in range(4) if p != q and r[p] > 0], len([p for p in range(4) if p != q and r[p] > 0])):
            smalls = [b for b in range(5, len(rows)) if rows[b][q] > 0]
            if not smalls:
                continue
            b = rng.choice(smalls)
            new = [list(x) for x in rows]
            new[a][p] -= 1; new[a][q] += 1; new[b][q] -= 1; new[b][p] += 1
            new = [tuple(x) for x in new]
            if sum(new[a]) + max(new[a]) == POT + 1 and all(guyon_ok(new[c]) for c in range(5) if c != a):
                return new
    return None


def cmd_validate(a):
    """Type-level model against the club-level model of core/model.py on random tables of four kinds:
      uniform   uniformly random labelled tables passing the single-association condition;
      tight     the 6-club association has 3 clubs in some pot and the 5-club association 4 (both at the
                boundary of the condition), uniformly among such cores, random pairs;
      residual  tables whose pairs the counting run could not place on its free draw (decided by the exact model);
      past      a tight table moved one step past the condition (s + max = 10 for the 6- or 5-club association)."""
    import json
    import random
    from collections import Counter
    from multiprocessing import Pool
    rng = random.Random(2526)
    nrng = np.random.default_rng(2526)
    reps, cnt, lists, pmap = core_orbits()
    z = np.load(OUT / "cores.npz")
    swap, emb = z["swap"], z["embed"]
    sig = [sigma_of(core_rows(reps[k], lists)) for k in range(len(reps))]
    fitlist = {s: [j for j, P in enumerate(PLACEMENTS) if fits(s, P)] for s in set(sig)}
    nfit = np.array([len(fitlist[s]) for s in sig], dtype=float)
    w = cnt * nfit
    tight = np.array([max(lists[0][reps[k][0]]) == 3 and max(lists[1][reps[k][1]]) == 4 for k in range(len(reps))])
    resid = json.loads((OUT / "residual.json").read_text()) if (OUT / "residual.json").exists() else []

    def table(k, j=None):
        j = rng.choice(fitlist[sig[k]]) if j is None else j
        how = "embed" if words_mask(emb[k]) >> j & 1 else "swap" if words_mask(swap[k]) >> j & 1 else "residual"
        g = PERMS[rng.randrange(24)]
        return permute_rows(full_rows(core_rows(reps[k], lists), PLACEMENTS[j]), g), \
            {"core": int(k), "placement": int(j), "certificate": how}

    n4 = a.tables // 4
    jobs = []
    for k in nrng.choice(len(reps), size=n4, p=w / w.sum()):
        jobs.append(("uniform",) + table(int(k)) + (a.time_limit,))
    wt = w * tight
    for k in nrng.choice(len(reps), size=n4, p=wt / wt.sum()):
        jobs.append(("tight",) + table(int(k)) + (a.time_limit,))
    for i in nrng.choice(len(resid), size=min(n4, len(resid)), replace=False) if resid else []:
        k, j, st = resid[int(i)]
        jobs.append(("residual",) + table(k, j) + (a.time_limit,))
    while len(jobs) < a.tables:
        k = int(nrng.choice(len(reps), p=wt / wt.sum()))
        rows, ex = table(k)
        new = past_boundary(rows, rng)
        if new is not None:
            jobs.append(("past", new, {"from_core": k}, a.time_limit))
    print(Counter(j[0] for j in jobs), flush=True)
    res = []
    with Pool(a.procs) as pool:
        for n, r in enumerate(pool.imap_unordered(validate_job, jobs, chunksize=4)):
            res.append(r)
            if n % 1000 == 0:
                print(n, "of", len(jobs), flush=True)
    mism = [r for r in res if {r["type"], r["club"]} == {"FEASIBLE", "INFEASIBLE"}
            or r["type"] != r["type_unmerged"] or (r.get("certificate") and r["type"] != "FEASIBLE")
            or r.get("cert_ok") is False]
    summ = {}
    for kind in ("uniform", "tight", "residual", "past"):
        rs = [r for r in res if r["kind"] == kind]
        if rs:
            summ[kind] = {"tables": len(rs), "type_vs_club": dict(Counter(f"{r['type']}/{r['club']}" for r in rs)),
                          "certificates": dict(Counter(r.get("certificate", "-") for r in rs)),
                          "certificates_rebuilt": dict(Counter(r.get("cert_built", "-") for r in rs)),
                          "certificate_draws_ok": all(r.get("cert_ok", True) for r in rs),
                          "max_type_s": max(r["type_s"] for r in rs), "max_club_s": max(r["club_s"] for r in rs),
                          "mean_club_s": round(float(np.mean([r["club_s"] for r in rs])), 3)}
    out = {"tables": len(res), "mismatches": len(mism), "mismatch_rows": mism,
           "realised_ok": all(r.get("realised_ok", True) for r in res),
           "club_draws_ok": all(r.get("club_draw_ok", True) for r in res),
           "aggregates_ok": all(r.get("aggregate_ok", True) for r in res),
           "club_unknown": sum(r["club"] == "UNKNOWN" for r in res), "by_kind": summ, "rows": res}
    head = json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1)
    (OUT / "validate.json").write_text(head[:-2] + ',\n "rows": [\n' +
                                      ",\n".join(json.dumps(r, separators=(",", ":")) for r in res) + "\n ]\n}\n")
    print(head)


def burnside_tables(guyon=True, checked=(6, 5, 3)):
    """Labelled tables and their number up to relabelling the pots, by Burnside's lemma over the 24 pot
    permutations, counted directly (independent of core_orbits). A table is fixed by g if g maps the row of each
    single association to itself and the multisets of 4-rows and of 2-rows to themselves; the single clubs then
    follow. guyon=True applies (G) to the associations whose sizes are in `checked` (for the 4-, 2- and 1-club
    associations it always holds). Returns (labelled, orbits, fixed points per permutation)."""
    from collections import Counter

    def conv(A, B):
        out = Counter()
        for a, x in A.items():
            for b, y in B.items():
                c = tuple(i + j for i, j in zip(a, b))
                if max(c) <= POT:
                    out[c] += x * y
        return out

    def colsum(rows):
        return tuple(sum(r[p] for r in rows) for p in range(4))

    fixed = []
    for g in PERMS:
        def act(c):
            return tuple(c[g[p]] for p in range(4))
        parts = []
        for size in (6, 5, 3):
            parts.append(Counter(c for c in comps(size) if (guyon_ok(c) or not guyon or size not in checked)
                                 and act(c) == c))
        c4 = comps(4)
        parts.append(Counter(colsum([c4[i], c4[j]]) for i in range(len(c4)) for j in range(i, len(c4))
                             if sorted([act(c4[i]), act(c4[j])]) == sorted([c4[i], c4[j]])))
        parts.append(Counter(colsum([C2[i] for i in P]) for P in PLACEMENTS
                             if sorted(act(C2[i]) for i in P) == sorted(C2[i] for i in P)))
        acc = Counter({(0, 0, 0, 0): 1})
        for part in parts:
            acc = conv(acc, part)
        fixed.append(sum(acc.values()))
    return fixed[0], sum(fixed) // len(PERMS), fixed


# ----------------------------------------------------------------------------- command: summary
def cmd_summary(a):
    """Counts from cores.npz and residual.json: labelled tables, and tables up to relabelling the pots (Burnside
    over the stabiliser of each core representative; the valid and invalid sets are closed under it, since
    validity does not depend on pot labels)."""
    import json
    z = np.load(OUT / "cores.npz")
    status, reps, cnt = z["status"], z["reps"], z["orbit"]
    swap, emb = z["swap"], z["embed"]
    _, _, lists, pmap = core_orbits()
    resid = json.loads((OUT / "residual.json").read_text()) if (OUT / "residual.json").exists() else []
    rmap = {}
    for k, j, st in resid:
        rmap.setdefault(k, {})[j] = st
    fm = {}
    tot = {"tables": 0, "valid": 0, "invalid": 0, "undecided": 0, "invalid_core": 0, "invalid_pairs": 0,
           "valid_by_relabelling": 0, "valid_by_swap": 0, "valid_by_exact_model": 0}
    orb = {"tables": 0, "valid": 0, "invalid": 0, "undecided": 0}
    cores = {"orbits": int(len(reps)), "labelled": int(cnt.sum()), "free_feasible_orbits": int((status == 1).sum()),
             "free_infeasible_orbits": int((status == 0).sum()),
             "unknown_or_failed_orbits": int(((status != 1) & (status != 0)).sum()),
             "free_feasible_labelled": int(cnt[status == 1].sum()),
             "free_infeasible_labelled": int(cnt[status == 0].sum()),
             "residual_tables": len(resid), "residual_status": {}}
    for _, _, st in resid:
        cores["residual_status"][st] = cores["residual_status"].get(st, 0) + 1

    def pop(m):
        return bin(m).count("1")

    def close(mask, stab):
        out = mask
        for g in stab:
            for j in range(len(PLACEMENTS)):
                if mask >> j & 1:
                    out |= 1 << permute_placement(j, g)
        return out

    def burnside(mask, stab):
        return sum(sum(1 for j in range(len(PLACEMENTS)) if mask >> j & 1 and permute_placement(j, g) == j)
                   for g in stab) // len(stab)

    for k in range(len(reps)):
        sig = sigma_of(core_rows(reps[k], lists))
        if sig not in fm:
            fm[sig] = fit_mask(sig)
        fit = fm[sig]
        w = int(cnt[k])
        valid = bad = 0
        if status[k] == 1:
            sw, em = words_mask(swap[k]), words_mask(emb[k])
            ex = sum(1 << j for j, st in rmap.get(k, {}).items() if st == "FEASIBLE")
            bad = sum(1 << j for j, st in rmap.get(k, {}).items() if st == "INFEASIBLE")
            tot["valid_by_relabelling"] += w * pop(em)
            tot["valid_by_swap"] += w * pop(sw & ~em)
            tot["valid_by_exact_model"] += w * pop(ex & ~(sw | em))
            valid = sw | em | ex
        elif status[k] == 0:
            bad = fit
        stab = [0] if w == 24 else stabilizer(reps[k], pmap)
        if len(stab) > 1:
            valid, bad = close(valid, stab), close(bad, stab)
        assert valid & ~fit == 0 and bad & ~fit == 0 and valid & bad == 0, k
        und = fit & ~(valid | bad)
        tot["tables"] += w * pop(fit)
        tot["valid"] += w * pop(valid)
        tot["undecided"] += w * pop(und)
        if status[k] == 0:
            tot["invalid_core"] += w * pop(bad)
        else:
            tot["invalid_pairs"] += w * pop(bad)
        tot["invalid"] += w * pop(bad)
        if len(stab) == 1:
            orb["tables"] += pop(fit)
            orb["valid"] += pop(valid)
            orb["invalid"] += pop(bad)
            orb["undecided"] += pop(und)
        else:
            for key, m in (("tables", fit), ("valid", valid), ("invalid", bad), ("undecided", und)):
                orb[key] += burnside(m, stab)
    lab_all, orb_all, _ = burnside_tables(guyon=False)
    lab_g, orb_g, _ = burnside_tables(guyon=True)
    lab6, orb6, _ = burnside_tables(checked=(6,))          # (G) only for the 6-club association
    lab5, orb5, _ = burnside_tables(checked=(5,))
    failing = {"6-club association only": {"labelled": lab5 - lab_g, "up_to_pot_relabelling": orb5 - orb_g},
               "5-club association only": {"labelled": lab6 - lab_g, "up_to_pot_relabelling": orb6 - orb_g},
               "both": {"labelled": lab_all - lab6 - lab5 + lab_g,
                        "up_to_pot_relabelling": orb_all - orb6 - orb5 + orb_g}}
    assert tot["tables"] == lab_g and orb["tables"] == orb_g, (tot["tables"], lab_g, orb["tables"], orb_g)
    res = {"profile": "6 5 4^2 3 2^3 1^8 (UCL 2025/26)",
           "all_tables": {"labelled": lab_all, "up_to_pot_relabelling": orb_all},
           "tables_passing_single_association_condition": {"labelled": lab_g, "up_to_pot_relabelling": orb_g},
           "valid_fields": {"labelled": tot["valid"], "up_to_pot_relabelling": orb["valid"]},
           "invalid_among_condition_passing": {"labelled": tot["invalid"], "up_to_pot_relabelling": orb["invalid"]},
           "undecided": {"labelled": tot["undecided"], "up_to_pot_relabelling": orb["undecided"]},
           "invalid_overall": {"labelled": lab_all - tot["valid"] - tot["undecided"],
                               "up_to_pot_relabelling": orb_all - orb["valid"] - orb["undecided"]},
           "failing_single_association_condition": failing,
           "cores": cores, "labelled_breakdown": tot, "up_to_pot_relabelling_breakdown": orb}
    (OUT / "count.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- command: others
def sample_table(sizes, rng, how):
    """A random table of a profile passing (G). 'clubs': clubs placed uniformly at random, rejected until (G)
    holds (favours balanced tables). 'rows': each association of more than one club, largest first, takes a pot
    pattern uniformly among those passing (G) that still fit; single clubs fill the rest (favours extreme
    tables). None if no table was found."""
    sizes = sorted(sizes, reverse=True)
    for _ in range(2000):
        if how == "clubs":
            slots = [p for p in range(4) for _ in range(POT)]
            rng.shuffle(slots)
            rows, i = [], 0
            for sz in sizes:
                c = [0] * 4
                for _ in range(sz):
                    c[slots[i]] += 1
                    i += 1
                rows.append(tuple(c))
            if all(guyon_ok(r) for r in rows):
                return rows
        else:
            col, rows = [0] * 4, []
            for sz in sizes:
                if sz == 1:
                    break
                opts = [c for c in comps(sz) if guyon_ok(c) and all(col[p] + c[p] <= POT for p in range(4))]
                if not opts:
                    break
                c = rng.choice(opts)
                rows.append(c)
                col = [col[p] + c[p] for p in range(4)]
            if len(rows) == sum(1 for x in sizes if x > 1):
                rows += [tuple(int(q == p) for q in range(4)) for p in range(4) for _ in range(POT - col[p])]
                return rows
    return None


def others_job(job):
    prof, seed, n = job
    import random
    rng = random.Random(seed)
    sizes = [a for a, b in prof for _ in range(b)]
    out = {"profile": prof, "tables": 0, "infeasible": [], "unknown": 0}
    for t in range(n):
        rows = sample_table(sizes, rng, "clubs" if t % 2 else "rows")
        if rows is None:
            continue
        st, _ = type_solve(rows, time_limit=60)
        out["tables"] += 1
        if st == "INFEASIBLE":
            out["infeasible"].append([list(r) for r in rows])
        out["unknown"] += st == "UNKNOWN"
    return out


def cmd_others(a):
    """Every admissible profile (out/profiles.json): random tables passing (G), half with extreme pot patterns;
    does the type model find any invalid one?"""
    import json
    from multiprocessing import Pool
    P = json.loads((HERE.parent / "out" / "profiles.json").read_text())
    jobs = [(prof, 1000 + i, a.per_profile) for i, prof in enumerate(P)]
    with Pool(a.procs) as pool:
        res = list(pool.imap(others_job, jobs, chunksize=2))
    out = {"profiles": len(res), "tables": sum(r["tables"] for r in res),
           "invalid_tables": sum(len(r["infeasible"]) for r in res),
           "unknown": sum(r["unknown"] for r in res),
           "profiles_with_invalid": [r["profile"] for r in res if r["infeasible"]], "rows": res}
    (OUT / "other_profiles.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cores", "residual", "merge", "summary", "validate", "others"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--part", type=int, default=0, help="cores: this shard (0 .. nparts-1)")
    ap.add_argument("--nparts", type=int, default=None, help="cores: number of shards; writes part{part}.json")
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None, help="cores: only the first LIMIT core orbits (testing)")
    ap.add_argument("--out", default=str(OUT), help="output directory (default out/fields)")
    ap.add_argument("--tables", type=int, default=3000, help="validate: number of random tables")
    ap.add_argument("--time-limit", type=float, default=120.0, help="validate: club-level CP-SAT time limit")
    ap.add_argument("--per-profile", type=int, default=200, help="others: random tables per profile")
    a = ap.parse_args()
    OUT = Path(a.out)
    {"cores": cmd_cores, "residual": cmd_residual, "merge": cmd_merge, "summary": cmd_summary,
     "validate": cmd_validate, "others": cmd_others}[a.cmd](a)


if __name__ == "__main__":
    main()
