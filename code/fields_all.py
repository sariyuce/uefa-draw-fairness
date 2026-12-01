"""Valid fields of every association profile of a 36-team league phase (4 pots of 9, two opponents per pot, rules
(R1)-(R3) of core/rules.py). The profiles are the 4,011 partitions of 36 with parts <= 7 (code/rules_profiles.py).
Definitions, the merge lemma, the methods and the results: Appendix C of the paper.

A table T = (n[a][q]) has one row per association (row sum = its size s_a) and one column per pot (column sum 9).
Equal-size rows are interchangeable (a table is a multiset of rows). Condition (G): s_a + n[a][q] <= 9 for every
a, q; it is necessary for a valid draw (Guyon et al., Prop. C.1; Appendix C of the paper, section 1.5).

  python3 code/fields_all.py <cmd> [--part i --nparts n] [--procs k] [--out DIR]

  counts    Phase A. For every profile: tables passing (G), all tables, (G)-failing tables, and (G)-passing cores
            (the rows of the associations of >= 3 clubs, every column <= 9), with labelled pots and up to
            relabelling the pots (Burnside over the 5 conjugacy classes of S4). Exact integer DP over column
            vectors. Sharded by core composition, balanced by estimated work. -> OUT/counts_part{i}.json
  maximal   Phase B. Enumerate the maximal (G)-passing tables of all profiles at once, up to S4: DFS in a
            canonical row order with column-budget pruning, sharded by the first two rows. Records the counts
            per profile and per number of types, the sub-prefix counts that define the certification shards
            (<= --split tables each), and a uniform sample (--sample-ppm). -> OUT/maximal_part{i}.json
  certify   Type-level integer program (count_fields.type_solve), realisation as an explicit draw
            (count_fields.realize) and check by core/rules.violations. --tables FILE: a list of tables (the B0
            sample); --shards shards.json --part i --nparts n: every table of this part's shards, re-enumerated
            by the DFS, shards assigned to parts by estimated work (B1). -> OUT/certify_TAG.json
  merge     Combine the shards of `counts` (-> counts.json, checked against direct enumeration, the 2025/26 count
            and /tmp/plan/size.json), `maximal` (-> maximal.json, checked against the exact DP count, plus
            shards.json and sample.json) and the B1 `certify` parts (-> certify.json, every shard exactly once).
  lp        The LP relaxation of the type program (scipy/HiGHS) of every invalid table of invalid.json: all are
            infeasible (a Farkas certificate); control on the valid tables of Phase C. -> OUT/lp_invalid.json
  example   The worked example of the paper appendix (Table 1 of the 27 invalid maximal tables) and its splits
            of the closing block. -> OUT/example.json
  pilot     B0 summary: exact number of maximal tables (structured DP, Burnside), DFS cross-check, certification
            rate and timing, projection of the full certification (B1) on N VMs. -> OUT/pilot.json

Library: profile_counts (Phase A for one profile), maximal_dp (exact count of maximal tables), dfs_maximal (the
enumerator), canonical (S4-canonical form of a table), mergeable / is_maximal, certify_table.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

P, S, R, CAP, SMAX = 4, 9, 2, 2, 7        # pots, pot size, opponents per pot, association cap, largest association
OUT = HERE.parent / "out" / "fields_all"
PERMS = list(permutations(range(P)))
# conjugacy classes of S4 acting on the pots: name -> (representative, class size)
CLASSES = {"id": ((0, 1, 2, 3), 1), "transposition": ((1, 0, 2, 3), 6), "double transposition": ((1, 0, 3, 2), 3),
           "3-cycle": ((1, 2, 0, 3), 8), "4-cycle": ((1, 2, 3, 0), 6)}
GNAMES = list(CLASSES)
LIM62 = 1 << 62


def partitions(n=36, k=SMAX):
    """The profiles: partitions of n with parts <= k, largest part first (the order of rules_profiles.py)."""
    def rec(n, k):
        if n == 0:
            yield ()
            return
        for a in range(min(n, k), 0, -1):
            for rest in rec(n - a, a):
                yield (a,) + rest
    return list(rec(n, k))


def comps(x):
    """Compositions of x into P parts (pot patterns of an association of x clubs), lexicographic order."""
    return [c for c in product(range(x + 1), repeat=P) if sum(c) == x]


def g_ok(c):
    """Condition (G) for one row: s + n_q <= 9 for every pot q."""
    return sum(c) + max(c) <= S


def act(g, c):
    """The pot permutation g applied to a row (the convention of count_fields.burnside_tables)."""
    return tuple(c[g[p]] for p in range(P))


# ============================================================================= Phase A: counts per profile
def orbit_items(rows, g):
    """Orbits of <g> on a set of rows closed under g, as (sum of the orbit's rows, orbit length). A multiset of rows
    is fixed by g iff its multiplicities are constant on these orbits."""
    seen, items = set(), []
    for c in rows:
        if c in seen:
            continue
        orb, d = [c], act(g, c)
        while d != c:
            orb.append(d)
            d = act(g, d)
        seen.update(orb)
        items.append((tuple(sum(x[p] for x in orb) for p in range(P)), len(orb)))
    assert len(seen) == len(rows)
    return items


def _shift_add(dst, src, v, coef=1):
    """dst[w + v] += coef * src[w] for every w with w + v <= 9 (4-D arrays indexed by column sums 0..9)."""
    dst[v[0]:, v[1]:, v[2]:, v[3]:] += coef * src[:S + 1 - v[0], :S + 1 - v[1], :S + 1 - v[2], :S + 1 - v[3]]


def class_polys(x, g, kind):
    """H[b][w] = number of g-fixed multisets of b rows of size x (all rows, or only rows passing (G)) whose column
    sums are w (every column <= 9). Unbounded knapsack over the <g>-orbits of the rows."""
    rows = [c for c in comps(x) if kind == "all" or g_ok(c)]
    bmax = 36 // x
    H = np.zeros((bmax + 1,) + (S + 1,) * P, dtype=np.int64)
    H[0][0, 0, 0, 0] = 1
    for v, w in orbit_items(rows, g):
        if max(v) > S:
            continue
        for k in range(w, bmax + 1):                 # increasing k: each orbit may be taken any number of times
            _shift_add(H[k], H[k - w], v)
    assert H.max() < LIM62
    return H


_POLYS = {}


def polys(kind, gname):
    key = (kind, gname)
    if key not in _POLYS:
        _POLYS[key] = {x: class_polys(x, CLASSES[gname][0], kind) for x in range(2, SMAX + 1)}
    return _POLYS[key]


def conv(A, B):
    """Truncated 4-D convolution (column sums <= 9) of two nonnegative integer arrays, exact in int64."""
    assert int(A.sum()) * int(B.sum()) < LIM62, "int64 overflow risk"
    if np.count_nonzero(A) > np.count_nonzero(B):
        A, B = B, A
    out = np.zeros_like(A)
    for idx in zip(*np.nonzero(A)):
        _shift_add(out, B, idx, int(A[idx]))
    return out


def cumsum4(A):
    """C[w] = sum of A[u] over u <= w componentwise."""
    C = A.copy()
    for ax in range(P):
        C = np.cumsum(C, axis=ax)
    return C


DELTA = np.zeros((S + 1,) * P, dtype=np.int64)
DELTA[0, 0, 0, 0] = 1


@lru_cache(maxsize=256)
def core_array(kind, gname, core):
    """Column-sum distribution of the g-fixed labelled cores (associations of >= 3 clubs; core = tuple of
    multiplicities (b7, b6, b5, b4, b3)), every column <= 9. Built from the cached shorter prefix."""
    if not any(core):
        return DELTA
    k = max(i for i, b in enumerate(core) if b)
    parent = core[:k] + (0,) * (len(core) - k)
    x = SMAX - k
    return conv(core_array(kind, gname, parent), polys(kind, gname)[x][core[k]])


@lru_cache(maxsize=64)
def pair_cum(kind, gname, b2):
    """C2[w] = number of g-fixed multisets of b2 two-club rows with column sums <= w, flipped so that index v gives
    the value at 9 - v."""
    return cumsum4(polys(kind, gname)[2][b2])[::-1, ::-1, ::-1, ::-1].copy()


def profile_counts(profile):
    """Phase A for one profile. Labelled tables = fixed points of the identity; tables up to relabelling the pots
    = (1/24) sum over the conjugacy classes of (class size) x (tables fixed by the representative). The single
    clubs fill each pot to 9 and are fixed by g whenever the rest is (the rest's column sums are g-invariant)."""
    cnt = Counter(profile)
    core = tuple(cnt[x] for x in range(SMAX, 2, -1))
    fixed = {}
    for kind in ("G", "all"):
        for gname in GNAMES:
            A = core_array(kind, gname, core)
            C2 = pair_cum(kind, gname, cnt[2])
            assert int(A.sum()) * int(C2.max()) < LIM62
            fixed[kind, gname] = (int((A * C2).sum()), int(A.sum()))
    out = {"profile": list(profile)}
    for kind, name, j in (("G", "g_tables", 0), ("all", "all_tables", 0), ("G", "core", 1)):
        fx = {g: fixed[kind, g][j] for g in GNAMES}
        tot = sum(CLASSES[g][1] * fx[g] for g in GNAMES)
        assert tot % 24 == 0, (profile, kind, fx)
        out[name] = {"labelled": fx["id"], "up_to_S4": tot // 24, "fixed": [fx[g] for g in GNAMES]}
    out["g_failing"] = {k: out["all_tables"][k] - out["g_tables"][k] for k in ("labelled", "up_to_S4")}
    return out


def brute_counts(profile, pred=None):
    """Direct enumeration for small profiles (tests): every labelled (G)-passing table as a multiset of rows per
    size class, then its S4-canonical form. Only tables satisfying pred(rows) are counted (default: all).
    Returns (labelled, up to S4)."""
    cnt = Counter(profile)
    sizes = sorted((x for x in cnt if x > 1), reverse=True)
    cls = {x: [c for c in comps(x) if g_ok(c)] for x in sizes}
    tables = []

    def rec(k, col, acc):
        if k == len(sizes):
            rows = list(acc) + [tuple(int(q == p) for q in range(P)) for p in range(P) for _ in range(S - col[p])]
            tables.append(rows)
            return
        x = sizes[k]

        def pick(i, b, col, acc):
            if b == 0:
                rec(k + 1, col, acc)
                return
            for j in range(i, len(cls[x])):
                c = cls[x][j]
                new = tuple(col[p] + c[p] for p in range(P))
                if max(new) <= S:
                    pick(j, b - 1, new, acc + [c])
        pick(0, cnt[x], col, acc)
    rec(0, (0,) * P, [])
    if pred is not None:
        tables = [t for t in tables if pred(t)]
    canon = {min(tuple(sorted(act(g, c) for c in rows)) for g in PERMS) for rows in tables}
    return len(tables), len(canon)


# ============================================================================= Phase B: maximal tables
ROWS = sorted((c for x in range(1, SMAX + 1) for c in comps(x) if g_ok(c)), key=lambda c: (-sum(c), tuple(-v for v in c)))
N = len(ROWS)                                       # 169 rows: sizes 1..7 passing (G)
IDX = {c: i for i, c in enumerate(ROWS)}
SIZE = [sum(c) for c in ROWS]
PIDX = [[IDX[act(g, c)] for c in ROWS] for g in PERMS]           # PIDX[g][j]: index of row j with pots permuted by g
ORBMIN = [min(PIDX[g][j] for g in range(len(PERMS))) for j in range(N)]   # = index of the sorted (descending) row


def mergeable(c, d):
    """Rows c, d of two associations can be merged: merged size <= 7 and the merged row passes (G)."""
    s = sum(c) + sum(d)
    return s <= SMAX and all(c[q] + d[q] + s <= S for q in range(P))


COMPAT = [[not mergeable(ROWS[i], ROWS[j]) for j in range(N)] for i in range(N)]
CMASK = [sum(1 << j for j in range(N) if COMPAT[i][j]) for i in range(N)]


def is_maximal(rows):
    """A table (list of rows, any order, every column 9, passing (G)) is maximal if no two of its rows can be
    merged. Equal rows are two different associations, so a repeated row is tested against itself."""
    return all(not mergeable(rows[i], rows[j]) for i in range(len(rows)) for j in range(i + 1, len(rows)))


def canonical(t):
    """S4-canonical form of a table given as row indices: the smallest sorted index tuple over the 24 pot
    permutations. Returns (canonical tuple, size of the stabiliser)."""
    imgs = [tuple(sorted(PIDX[g][j] for j in t)) for g in range(len(PERMS))]
    m = min(imgs)
    return m, sum(1 for x in imgs if x == m)


ENC = [sum(c[q] * (S + 1) ** q for q in range(P)) for c in ROWS]      # a row as a base-10 number (pot q = digit q)
W4 = (S + 1) ** P
_FMASK = None


def fit_masks():
    """FMASK[w] (w = the columns still to fill, encoded like ENC): bit mask of the rows j that fit into w and leave
    a rest w - row_j that some multiset of rows of index >= j fills exactly. A relaxation (it ignores
    mergeability) that prunes the DFS; it never removes a completable branch."""
    global _FMASK
    if _FMASK is None:
        digits = np.array([[w // (S + 1) ** q % (S + 1) for q in range(P)] for w in range(W4)])
        reach = np.zeros((N + 1, W4), dtype=bool)
        reach[N, 0] = True
        cur = reach[N].copy()
        for j in range(N - 1, -1, -1):                # unbounded knapsack, rows of index >= j
            c = np.array(ROWS[j])
            ok = (digits >= c).all(axis=1)
            for w in np.nonzero(ok)[0]:              # increasing w: row j may be used several times
                if not cur[w] and cur[w - ENC[j]]:
                    cur[w] = True
            reach[j] = cur
        fm = [0] * W4
        for j in range(N):
            c = np.array(ROWS[j])
            ok = (digits >= c).all(axis=1)
            ws = np.nonzero(ok)[0]
            good = ws[reach[j][ws - ENC[j]]]
            bit = 1 << j
            for w in good.tolist():
                fm[w] |= bit
        _FMASK = fm
    return _FMASK


def first_rows():
    """Admissible first rows of a canonical table: S4-minimal rows (sorted descending), in index order."""
    return [j for j in range(N) if ORBMIN[j] == j]


# TO_FIRST[j]: the pot permutations (indices into PERMS) that map row j to its S4-minimal row ORBMIN[j]
TO_FIRST = [[g for g in range(len(PERMS)) if PIDX[g][j] == ORBMIN[j]] for j in range(N)]


def prefix_state(prefix):
    """(columns still to fill, mask of rows still allowed) after the rows of `prefix`, or None if the prefix can
    start no canonical maximal table."""
    first = prefix[0]
    if ORBMIN[first] != first or list(prefix) != sorted(prefix):
        return None
    s1 = SIZE[first]
    col = [0] * P
    mask = (1 << N) - 1
    mask &= sum(1 << j for j in range(N) if SIZE[j] != s1 or ORBMIN[j] >= first)
    for j in prefix:
        if not mask >> j & 1:
            return None
        mask &= CMASK[j]
        for q in range(P):
            col[q] += ROWS[j][q]
    if max(col) > S:
        return None
    w = sum((S - col[q]) * (S + 1) ** q for q in range(P))
    if w and not fit_masks()[w] >> prefix[-1] << prefix[-1] & mask:
        return None
    return w, mask


def dfs_maximal(prefix, emit=None):
    """All S4-canonical maximal tables whose sorted row-index tuple starts with `prefix`.

    Rows are taken in non-decreasing index order (a table is a multiset of rows), each must fit into the columns
    still to fill and leave a completable rest (fit_masks), and each must be non-mergeable with every row taken
    so far, itself included if repeated (CMASK). Rows of the first size class must not be S4-equivalent to a row
    of smaller index than the first row (else the table is not canonical). At a leaf (36 clubs placed) the table
    is kept iff it is the smallest of its 24 images; only the permutations that map one of its first-class rows
    onto the first row can give a smaller or equal image (all other images start with a larger index).
    emit(t, |stabiliser|) is called for every canonical table t. Returns (canonical tables, labelled tables = sum of
    24/|stabiliser|, leaves visited)."""
    st = prefix_state(prefix)
    if st is None:
        return 0, 0, 0
    w0, mask0 = st
    fm = fit_masks()
    first = prefix[0]
    stats = [0, 0, 0]
    t = list(prefix)
    orb = {j for j in range(N) if ORBMIN[j] == first}

    def leaf():
        stats[2] += 1
        tt = tuple(t)
        gs = {g for j in tt if j in orb for g in TO_FIRST[j]}
        stab = 0
        for g in gs:
            pg = PIDX[g]
            img = tuple(sorted(pg[j] for j in tt))
            if img < tt:
                return
            stab += img == tt
        stats[0] += 1
        stats[1] += 24 // stab
        if emit is not None:
            emit(tt, stab)

    def rec(start, w, mask):
        if w == 0:
            leaf()
            return
        m = (mask & fm[w]) >> start << start
        while m:
            low = m & -m
            j = low.bit_length() - 1
            m ^= low
            t.append(j)
            rec(j, w - ENC[j], mask & CMASK[j])
            t.pop()
    rec(prefix[-1], w0, mask0)
    return tuple(stats)


def prefixes2():
    """Shards of the enumeration: admissible (first row, second row) prefixes, plus one-row prefixes that are
    complete tables by themselves (none exist: a row has at most 7 clubs)."""
    out = []
    for f in first_rows():
        st = prefix_state((f,))
        if st is None:
            continue
        for s in range(f, N):
            if prefix_state((f, s)) is not None:
                out.append((f, s))
    return out


def small_multisets():
    """All multisets of small rows (associations of <= 3 clubs) that are pairwise non-mergeable (a repeated row
    against itself too) with every column <= 9: the small part of a maximal table. Returns [(indices, columns)]."""
    small = [j for j in range(N) if SIZE[j] <= 3]
    out = []

    def rec(i, chosen, col):
        out.append((tuple(chosen), tuple(col)))
        for k in range(i, len(small)):
            j = small[k]
            new = [col[q] + ROWS[j][q] for q in range(P)]
            if max(new) <= S and all(COMPAT[j][m] for m in chosen):
                rec(k, chosen + [j], new)
    rec(0, [], [0] * P)
    return out


def maximal_dp():
    """Exact number of maximal (G)-passing tables, per profile, labelled and up to S4 (Burnside), without
    enumerating them. Rows of >= 4 clubs are pairwise non-mergeable (merged size >= 8; asserted), so a maximal
    table is a small part M (small_multisets) plus any multiset of big rows that are non-mergeable with every row
    of M. For a g-fixed M, the allowed big rows form a g-invariant set and the g-fixed big multisets are counted
    by class polynomials over its <g>-orbits, per big size multiset (b7, b6, b5, b4).
    Returns {profile: {"labelled": .., "up_to_S4": .., "fixed": [...]}}."""
    big = [j for j in range(N) if SIZE[j] >= 4]
    assert all(COMPAT[i][j] for i in big for j in big)
    gidx = {gname: PERMS.index(CLASSES[gname][0]) for gname in GNAMES}
    polys_c, conv_c = {}, {}

    def bpolys(allowed, gname):
        key = (allowed, gname)
        if key not in polys_c:
            g = CLASSES[gname][0]
            d = {}
            for x in range(4, SMAX + 1):
                rows = [ROWS[j] for j in allowed if SIZE[j] == x]
                bmax = 36 // x
                H = np.zeros((bmax + 1,) + (S + 1,) * P, dtype=np.int64)
                H[0][0, 0, 0, 0] = 1
                for v, w in orbit_items(rows, g):
                    if max(v) <= S:
                        for k in range(w, bmax + 1):
                            _shift_add(H[k], H[k - w], v)
                d[x] = H
            polys_c[key] = d
        return polys_c[key]

    def prod765(allowed, gname, b7, b6, b5):
        key = (allowed, gname, b7, b6, b5)
        if key not in conv_c:
            H = bpolys(allowed, gname)
            conv_c[key] = conv(conv(H[7][b7], H[6][b6]), H[5][b5])
        return conv_c[key]

    fixed = {}
    for M, col in small_multisets():
        w = tuple(S - c for c in col)
        nbig = sum(w)
        allowed = tuple(b for b in big if all(COMPAT[b][m] for m in M))
        small_sizes = tuple(sorted((SIZE[m] for m in M), reverse=True))
        for gname in GNAMES:
            gi = gidx[gname]
            if sorted(PIDX[gi][m] for m in M) != sorted(M):
                continue
            H = bpolys(allowed, gname)
            for b7 in range(nbig // 7 + 1):
                for b6 in range((nbig - 7 * b7) // 6 + 1):
                    for b5 in range((nbig - 7 * b7 - 6 * b6) // 5 + 1):
                        rest = nbig - 7 * b7 - 6 * b6 - 5 * b5
                        if rest % 4:
                            continue
                        b4 = rest // 4
                        R765 = prod765(allowed, gname, b7, b6, b5)
                        H4 = H[4][b4]
                        # value at w of R765 * H4: sum over v <= w of R765[v] H4[w - v]
                        sub = R765[:w[0] + 1, :w[1] + 1, :w[2] + 1, :w[3] + 1]
                        h = H4[w[0]::-1, w[1]::-1, w[2]::-1, w[3]::-1] if min(w) > 0 else \
                            H4[tuple(slice(w[q], None, -1) if w[q] > 0 else slice(0, 1) for q in range(P))]
                        val = int((sub * h).sum())
                        if val:
                            prof = (7,) * b7 + (6,) * b6 + (5,) * b5 + (4,) * b4 + small_sizes
                            fixed.setdefault(prof, dict.fromkeys(GNAMES, 0))[gname] += val
    out = {}
    for prof, fx in fixed.items():
        tot = sum(CLASSES[g][1] * fx[g] for g in GNAMES)
        assert tot % 24 == 0, (prof, fx)
        out[prof] = {"labelled": fx["id"], "up_to_S4": tot // 24, "fixed": [fx[g] for g in GNAMES]}
    return out


# ============================================================================= certification of one table
def certify_table(t, time_limit=60.0):
    """Certificate for one table (row indices): the exact type-level program (count_fields.type_solve, Theorem 1
    of fields_2526.md), its solution realised as an explicit club-level draw (count_fields.realize: the greedy
    equitable split, then the exact CP-SAT split if the greedy fails) and the draw checked by core/rules.violations.
    Status: VALID (explicit draw passes the rules), INFEASIBLE (the type program has no solution: the table has no
    draw, a counterexample to the sufficiency of (G)), UNKNOWN (solver timeout), REALISE_FAILED (never expected).
    Returns (status, seconds in the solver, seconds in realisation and check, number of types)."""
    import count_fields as cf
    from core import rules
    rows = [ROWS[j] for j in t]
    t0 = time.perf_counter()
    st, sol = cf.type_solve(rows, time_limit=time_limit)
    t1 = time.perf_counter()
    ntypes = len(cf.types_of(rows))
    if st != "FEASIBLE":
        return st, t1 - t0, 0.0, ntypes
    status = "REALISE_FAILED"
    for fast in (True, False):
        try:
            f, e = cf.realize(rows, sol, fast=fast)
        except AssertionError:
            continue
        if len(e) == 4 * P * R * S // 2 and rules.violations(f, e) == []:
            status = "VALID"
            break
    return status, t1 - t0, time.perf_counter() - t1, ntypes


# ============================================================================= Phase C: the invalid G-passing tables
def splits(t):
    """One-step splits of a table t (sorted row indices): one association of s >= 2 clubs, row r, becomes two
    associations with non-zero rows r1 + r2 = r. Splits of a G-passing table pass (G). Returns S4-canonical
    tables."""
    out = set()
    for pos, j in enumerate(t):
        if SIZE[j] < 2 or (pos and t[pos - 1] == j):
            continue
        r = ROWS[j]
        rest = t[:pos] + t[pos + 1:]
        for r1 in product(*(range(x + 1) for x in r)):
            r2 = tuple(r[q] - r1[q] for q in range(P))
            if sum(r1) == 0 or sum(r2) == 0 or r1 > r2:
                continue
            out.add(canonical(tuple(sorted(rest + (IDX[r1], IDX[r2]))))[0])
    return out


def merges(t):
    """The G-passing one-step merges of a table t (pairs of mergeable rows, a repeated row with itself too), as
    S4-canonical tables."""
    out = set()
    for i in range(len(t)):
        for k in range(i + 1, len(t)):
            a, b = ROWS[t[i]], ROWS[t[k]]
            if mergeable(a, b):
                m = IDX[tuple(x + y for x, y in zip(a, b))]
                out.add(canonical(tuple(sorted(t[:i] + t[i + 1:k] + t[k + 1:] + (m,))))[0])
    return out


def decide_table(t, time_limit=60.0):
    """Exact decision of one table. VALID: the type program's solution realised as a draw that passes the rules.
    INFEASIBLE: the merged and the unmerged type programs and the club-level CP-SAT model (core/model.py) are all
    infeasible. Anything else (a timeout or a disagreement) is returned as such."""
    import count_fields as cf
    from core import model, rules
    rows = [ROWS[j] for j in t]
    st, sol = cf.type_solve(rows, time_limit=time_limit)
    if st == "FEASIBLE":
        for fast in (True, False):
            try:
                f, e = cf.realize(rows, sol, fast=fast)
            except AssertionError:
                continue
            if len(e) == 144 and rules.violations(f, e) == []:
                return "VALID"
        return "REALISE_FAILED"
    if st != "INFEASIBLE":
        return st
    st2 = cf.type_solve(rows, merge_singletons=False, time_limit=time_limit)[0]
    st3 = model.solve(cf.table_field(rows), workers=1, time_limit=time_limit)[0]
    return "INFEASIBLE" if st2 == st3 == "INFEASIBLE" else f"DISAGREE({st2},{st3})"


def invalid_closure(seeds, time_limit=60.0, log=print):
    """All invalid (G)-passing tables, given the invalid maximal ones (seeds, S4-canonical). Level by level in the
    number of rows: an invalid table with k+1 rows is maximal (a seed) or has a G-passing merge, which is invalid
    (merge lemma), so it is a split of an invalid k-row table. A split is a candidate only if all its G-passing
    merges are invalid (a valid merge makes it valid); each candidate is decided exactly (decide_table).
    Returns ({table: status}, per-level statistics); status is INFEASIBLE for every invalid table."""
    inv = {k: set() for k in range(1, 37)}
    for t in seeds:
        inv[len(t)].add(t)
    decided, levels = {}, []
    k = min(len(t) for t in seeds)
    top = max(len(t) for t in seeds)
    while k < 36 and (inv[k] or k < top):
        t0 = time.time()
        cands = set()
        for t in inv[k]:
            cands |= splits(t)
        kept = [c for c in sorted(cands) if merges(c) <= inv[k]]
        st = Counter()
        for c in kept:
            d = decide_table(c, time_limit)
            decided[c] = d
            st[d] += 1
            if d == "INFEASIBLE":
                inv[k + 1].add(c)
        bad = {x: v for x, v in st.items() if x not in ("VALID", "INFEASIBLE")}
        levels.append({"rows": k + 1, "invalid_k_rows": len(inv[k]), "splits": len(cands), "all_merges_invalid": len(kept),
                       "decided": dict(st), "seeds": sum(1 for t in seeds if len(t) == k + 1),
                       "invalid": len(inv[k + 1]), "seconds": round(time.time() - t0, 1)})
        log(json.dumps(levels[-1]))
        assert not bad, f"undecided candidates at {k + 1} rows: {bad}"
        k += 1
    allinv = {t: "INFEASIBLE" for k in inv for t in inv[k]}
    return allinv, decided, levels


def core_closing_witness(rows):
    """Lemmas 5-6 of fields_all.md section 9.4. After some relabelling of the pots:
    - X = (3,3,0,0) and A = (4,1,0,0) are rows;
    - pot 1 is X's 3 clubs, A's fifth club, 4 clubs of a 5-club association C and one club d of an association D;
    - C's fifth club sits in pot p, where D (5 clubs: d and 4 in pot p) is tight;
    - the other 4 clubs of pot p belong to one association F.
    Such a table has no draw. Returns (permutation, C, D, F, p) or None."""
    for g in PERMS:
        R = [tuple(r[g[q]] for q in range(P)) for r in rows]
        if (3, 3, 0, 0) not in R or (4, 1, 0, 0) not in R:
            continue
        rest = list(R)
        rest.remove((3, 3, 0, 0))
        rest.remove((4, 1, 0, 0))
        for C in [r for r in rest if sum(r) == 5 and r[1] == 4]:
            r2 = list(rest)
            r2.remove(C)
            if sum(r[1] for r in r2) != 1:
                continue
            D = next(r for r in r2 if r[1] == 1)
            for p in (2, 3):
                if C[p] == 1 and D[p] == 4 and sum(D) == 5:
                    r3 = list(r2)
                    r3.remove(D)
                    F = [r for r in r3 if r[p]]
                    if len(F) == 1 and F[0][p] == 4:
                        return g, C, D, F[0], p
    return None


def sixes_witness(rows):
    """The second family (section 9.4): after some relabelling of the pots the rows include X = (3,3,0,0),
    Y = (3,2,1,0), Z = (0,0,3,3), A = (1,4,0,0), B = (1,0,4,0) and C = (0,0,1,4); the other 3 clubs are one in
    pot 0 and two in pot 3, in any associations. Such a table has no draw. Returns the permutation or None."""
    need = [(3, 3, 0, 0), (3, 2, 1, 0), (0, 0, 3, 3), (1, 4, 0, 0), (1, 0, 4, 0), (0, 0, 1, 4)]
    for g in PERMS:
        R = [tuple(r[g[q]] for q in range(P)) for r in rows]
        rest = list(R)
        if all(x in rest and not rest.remove(x) for x in need):
            if [sum(r[q] for r in rest) for q in range(P)] == [1, 0, 0, 2]:
                return g
    return None


def explain_invalid(rows):
    """Which lemma of section 9.4 shows that a table has no draw: 'core-closing' (Lemmas 5-6), 'sixes'
    (Lemma 8), or None."""
    if core_closing_witness(rows):
        return "core-closing"
    if sixes_witness(rows):
        return "sixes"
    return None


def load_seeds(path):
    """The invalid maximal tables found by B1 (nonvalid.json: rows per table) as S4-canonical row-index tuples."""
    seeds = set()
    for x in json.loads(Path(path).read_text()):
        t = tuple(sorted(IDX[tuple(r)] for r in x["rows"]))
        assert canonical(t)[0] == t and is_maximal([ROWS[j] for j in t]), x
        seeds.add(t)
    return sorted(seeds)


def candidate_sets(seeds, slice_rows, log=print):
    """Candidates for the exact invalid set, without any solver call.

    C (the exact candidate set): C_k = seeds with k rows, plus the one-step splits of C_{k-1} all of whose
    G-passing one-step merges lie in C_{k-1}. Every invalid table is in C: by the merge lemma all its G-passing
    merges are invalid, so by induction on the number of rows they lie in C, and it is a split of one of them
    (or a seed if it has none). Deciding every table of C therefore yields the invalid set exactly.
    D (validation slice): the full down-closure of the seeds (all repeated one-step splits) up to slice_rows rows.
    By the merge lemma every table of D outside the invalid set is valid; deciding the slice checks this.
    Returns ({table: rows}, C, D) with C and D as sets of S4-canonical tables."""
    lo, hi = min(map(len, seeds)), max(map(len, seeds))
    C = {k: {t for t in seeds if len(t) == k} for k in range(lo, 37)}
    k = lo
    while k < 36 and (C[k] or k < hi):
        sp = set()
        for t in C[k]:
            sp |= splits(t)
        C[k + 1] |= {c for c in sp if merges(c) <= C[k]}
        log(f"C: {len(C[k])} tables with {k} rows")
        k += 1
    D = {k: {t for t in seeds if len(t) == k} for k in range(lo, 37)}
    for k in range(lo, slice_rows):
        for t in D[k]:
            D[k + 1] |= splits(t)
        log(f"D: {len(D[k + 1])} tables with {k + 1} rows")
    Cs = set().union(*C.values())
    Ds = set().union(*(D[k] for k in range(lo, slice_rows + 1)))
    return Cs, Ds


def ntypes(t):
    """Types of the merged type program of a table (single clubs of one pot form one type)."""
    return sum(NNZ[j] for j in t if SIZE[j] > 1) + len({ROWS[j].index(1) for j in t if SIZE[j] == 1})


def shard_hash(tabs):
    import hashlib
    return hashlib.sha256(json.dumps([list(t) for t in tabs]).encode()).hexdigest()[:16]


def cmd_candidates(a):
    """Phase C, step 1: the candidate list (C plus the validation slice of the down-closure), sorted, in shards of
    nearly equal work (candidate i goes to shard i mod nshards after sorting by cost, so every shard gets the
    same mix). -> OUT/phase_c/candidates.json.gz"""
    import gzip
    t0 = time.time()
    seeds = load_seeds(a.seeds)
    fit_masks()
    Cs, Ds = candidate_sets(seeds, a.slice_rows)
    cand = sorted(Cs | Ds, key=lambda t: (-ntypes(t), t))
    nsh = max(1, -(-len(cand) // a.shard_size))
    shards = [[] for _ in range(nsh)]
    for i, t in enumerate(cand):
        shards[i % nsh].append(t)
    for sh in shards:
        sh.sort()
    meta = [{"shard": i, "tables": len(sh), "work": sum(ntypes(t) for t in sh), "hash": shard_hash(sh)}
            for i, sh in enumerate(shards)]
    lv = Counter(len(t) for t in Cs)
    lvd = Counter(len(t) for t in Ds)
    out = {"seeds": [list(t) for t in seeds], "slice_rows": a.slice_rows,
           "C": {"tables": len(Cs), "by_rows": dict(sorted(lv.items()))},
           "D_slice": {"tables": len(Ds), "by_rows": dict(sorted(lvd.items()))},
           "candidates": len(cand), "C_outside_slice": len(Cs - Ds),
           "in_C": sorted([list(t) for t in Cs]),
           "shards": meta, "tables": [[list(t) for t in sh] for sh in shards],
           "seconds": round(time.time() - t0, 1)}
    d = a.out / "phase_c"
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / "candidates.json.gz", "wt") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(json.dumps({k: v for k, v in out.items() if k not in ("seeds", "in_C", "shards", "tables")}, indent=1))
    print(f"{nsh} shards, work per shard {min(m['work'] for m in meta)}..{max(m['work'] for m in meta)}, "
          f"-> {d / 'candidates.json.gz'}", flush=True)


def decide_job(job):
    """Decide every table of one candidate shard exactly (decide_table; an UNKNOWN is retried with the longer time
    limit). Non-VALID tables are returned in full with their profile and rows."""
    sid, tabs, tl, tl2 = job
    t0 = time.time()
    st, by_types, nonvalid = Counter(), {}, []
    for t in tabs:
        t = tuple(t)
        t1 = time.perf_counter()
        d = decide_table(t, tl)
        if d == "UNKNOWN":
            d = decide_table(t, tl2)
            st["retried"] += 1
        dt = time.perf_counter() - t1
        st[d] += 1
        x = by_types.setdefault(ntypes(t), [0, 0.0, 0.0])
        x[0] += 1
        x[1] += dt
        x[2] = max(x[2], dt)
        if d != "VALID":
            nonvalid.append([list(t), d, pstr([SIZE[j] for j in t]), [list(ROWS[j]) for j in t], round(dt, 3)])
    return {"shard": sid, "tables": len(tabs), "hash": shard_hash([tuple(t) for t in tabs]), "status": dict(st),
            "by_types": by_types, "nonvalid": nonvalid, "seconds": round(time.time() - t0, 2)}


def cmd_decide(a):
    """Phase C, step 2: decide the candidate shards of one part (LPT over shard work), with a JSONL checkpoint
    (one finished shard per line; a restart resumes). -> OUT/phase_c/decide_part{i}of{n}.json[l]"""
    import gzip
    t0 = time.time()
    d = a.out / "phase_c"
    with gzip.open(Path(a.candidates) if a.candidates else d / "candidates.json.gz", "rt") as fh:
        cand = json.load(fh)
    meta, tables = cand["shards"], cand["tables"]
    parts, loads = lpt([m["shard"] for m in meta], [m["work"] for m in meta], a.nparts)
    mine = sorted(parts[a.part], key=lambda s: -meta[s]["work"])
    if a.limit:
        mine = mine[:a.limit]
    tag = f"part{a.part}of{a.nparts}"
    ck = d / f"decide_{tag}.jsonl"
    records = []
    if ck.exists():
        seen = set()
        for line in ck.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["shard"] in seen or r["shard"] not in mine:
                continue
            seen.add(r["shard"])
            records.append(r)
        ck.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))
    done = {r["shard"] for r in records}
    jobs = [(s, tables[s], a.time_limit, a.retry_limit) for s in mine if s not in done]
    print(f"decide {tag}: {len(mine)} shards ({sum(meta[s]['tables'] for s in mine):,} tables), "
          f"{len(done)} done before, {len(jobs)} to go", flush=True)
    st = Counter()
    for r in records:
        st.update(r["status"])
    with open(ck, "a") as fh:
        for k, r in enumerate(pool_map(decide_job, jobs, a.procs, _init_certify)):
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            records.append(r)
            st.update(r["status"])
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs) - 1:
                print(f"{k + 1}/{len(jobs)} shards, {dict(st)}, {time.time() - t0:.0f}s", flush=True)
    got = {r["shard"]: r for r in records}
    assert set(got) == set(mine), "shard coverage"
    assert all(got[s]["tables"] == meta[s]["tables"] and got[s]["hash"] == meta[s]["hash"] for s in mine)
    out = {"part": a.part, "nparts": a.nparts, **host_info(a.procs), "time_limit": a.time_limit,
           "retry_limit": a.retry_limit, "wall_seconds": round(time.time() - t0, 1), "shards": sorted(mine),
           "status": dict(st), "records": sorted(records, key=lambda r: r["shard"])}
    write_json(d / f"decide_{tag}.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("records", "shards")}, indent=1))


def _profile_list(path):
    """Access-list profiles (pairs (size, number of associations)) as partitions."""
    return {tuple(x for a_, b_ in p for x in [a_] * b_) for p in json.loads(Path(path).read_text())}


def merge_invalid(a):
    """Phase C, step 3: check that every candidate shard was decided exactly once (table counts and hashes), that
    every INFEASIBLE was confirmed by all three models, and the logic of the candidate set (the invalid tables lie
    in C; every slice table outside the invalid set is VALID; the invalid set is closed under G-passing merges);
    then the invalid tables per profile, the corrected valid-field counts, the access-list profiles and 2025/26.
    -> OUT/invalid.json"""
    import gzip
    d = a.out / "phase_c"
    with gzip.open(d / "candidates.json.gz", "rt") as fh:
        cand = json.load(fh)
    meta = cand["shards"]
    files = sorted(d.glob("decide_part*of*.json"))
    parts = [json.loads(f.read_text()) for f in files]
    n = parts[0]["nparts"]
    assert all(x["nparts"] == n for x in parts) and sorted(x["part"] for x in parts) == list(range(n)), \
        "missing or mixed parts"
    recs = {}
    for x in parts:
        for r in x["records"]:
            assert r["shard"] not in recs, f"shard {r['shard']} decided twice"
            recs[r["shard"]] = r
    assert set(recs) == {m["shard"] for m in meta}, "shards missing"
    assert all(recs[m["shard"]]["tables"] == m["tables"] and recs[m["shard"]]["hash"] == m["hash"] for m in meta)
    status = Counter()
    for r in recs.values():
        status.update(r["status"])
    nonvalid = [x for r in recs.values() for x in r["nonvalid"]]
    other = [x for x in nonvalid if x[1] != "INFEASIBLE"]
    assert not other, f"undecided or disagreeing tables: {other[:5]}"
    inv = {tuple(x[0]) for x in nonvalid}
    Cs = {tuple(t) for t in cand["in_C"]}
    seeds = {tuple(t) for t in cand["seeds"]}
    assert seeds <= inv, "a seed was not confirmed infeasible"
    assert inv <= Cs, "an invalid table outside C: the candidate logic is wrong"
    not_closed = [t for t in inv if not merges(t) <= inv]
    assert not not_closed, "a G-passing merge of an invalid table is valid: contradicts the merge lemma"
    # per profile
    counts = {tuple(r["profile"]): r for r in json.loads((a.out / "counts.json").read_text())["rows"]}
    per = {}
    for t in inv:
        prof = tuple(SIZE[j] for j in t)
        x = per.setdefault(prof, {"labelled": 0, "up_to_S4": 0, "tables": []})
        x["up_to_S4"] += 1
        x["labelled"] += 24 // canonical(t)[1]
        x["tables"].append([list(ROWS[j]) for j in t])
    explained = Counter(str(explain_invalid([ROWS[j] for j in t])) for t in inv)
    rows_out = []
    for prof in sorted(per, key=lambda p: (len(p), p)):
        g = counts[prof]["g_tables"]
        x = per[prof]
        rows_out.append({"profile": pstr(prof), "partition": list(prof), "invalid": {k: x[k] for k in ("labelled", "up_to_S4")},
                         "g_tables": {k: g[k] for k in ("labelled", "up_to_S4")},
                         "valid_fields": {k: g[k] - x[k] for k in ("labelled", "up_to_S4")},
                         "invalid_tables": sorted(x["tables"])})
    tot_g = {k: sum(r["g_tables"][k] for r in counts.values()) for k in ("labelled", "up_to_S4")}
    tot_i = {k: sum(x[k] for x in per.values()) for k in ("labelled", "up_to_S4")}
    root = a.out.parent
    ucl = _profile_list(root / "profiles.json")
    uel = _profile_list(root / "profiles_v2" / "uel.json")
    hit_ucl = sorted(pstr(p) for p in per if p in ucl)
    hit_uel = sorted(pstr(p) for p in per if p in uel)
    r26 = counts[PROFILE_2526]["g_tables"]
    out = {"invalid_tables": {"up_to_S4": len(inv), **{"labelled": tot_i["labelled"]}},
           "explained_by": dict(explained),
           "invalid_maximal_tables": len(seeds), "profiles_with_invalid_tables": len(per),
           "valid_fields_total": {k: tot_g[k] - tot_i[k] for k in ("labelled", "up_to_S4")},
           "g_tables_total": tot_g,
           "condition_G_sufficient_for": f"{4011 - len(per)} of 4011 profiles",
           "access_lists": {"UCL (187 profiles)": hit_ucl or "none", "UEL (405 profiles)": hit_uel or "none",
                            "ucl_profiles": len(ucl), "uel_profiles": len(uel)},
           "ucl_2025_26": {"valid_fields": {k: r26[k] - per.get(PROFILE_2526, {}).get(k, 0) for k in ("labelled", "up_to_S4")},
                           "unchanged": PROFILE_2526 not in per},
           "candidates": {"total": cand["candidates"], "C": cand["C"], "D_slice": cand["D_slice"],
                          "decided": dict(status)},
           "checks": {"every shard once": True, "infeasible confirmed by merged and unmerged type programs and club model": True,
                      "invalid within C": True, "slice outside the invalid set all VALID": True,
                      "invalid set closed under G-passing merges": True, "seeds infeasible": True},
           "runs": [{k: x[k] for k in x if k not in ("records", "shards")} for x in parts],
           "by_profile": rows_out}
    assert status["VALID"] + status["INFEASIBLE"] == cand["candidates"]
    write_json(a.out / "invalid.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_profile", "runs")}, indent=1))


# ============================================================================= commands: helpers
NNZ = [sum(1 for v in c if v) for c in ROWS]          # types of a row (a maximal table has <= 1 single-club row)
PROFILE_2526 = (6, 5, 4, 4, 3, 2, 2, 2) + (1,) * 8
REF_2526 = {"labelled": 2152182456, "up_to_S4": 89736093}     # Appendix C of the paper, out/fields/count.json
NAMED = {"1^36": (1,) * 36, "2^18": (2,) * 18, "3^12": (3,) * 12, "4^9": (4,) * 9, "5^7 1": (5,) * 7 + (1,),
         "6^6": (6,) * 6, "7^5 1": (7,) * 5 + (1,), "UCL 2025/26: 6 5 4^2 3 2^3 1^8": PROFILE_2526}
SPOT_USD_PER_HOUR = 1.40          # c3-highcpu-88 spot, us-central1, Nov 2026 (third-party trackers: $1.33-1.40)
ONDEMAND_USD_PER_HOUR = 3.7423


def pstr(profile):
    """6 5 4^2 3 2^3 1^8 notation."""
    c = Counter(profile)
    return " ".join(f"{x}^{c[x]}" if c[x] > 1 else f"{x}" for x in sorted(c, reverse=True))


def host_info(procs):
    import os
    import platform
    return {"host": platform.node(), "machine": platform.machine(), "cpus": os.cpu_count(), "procs": procs,
            "python": platform.python_version(), "numpy": np.__version__}


def pool_map(func, jobs, procs, init=None):
    """func over jobs, results in completion order; procs <= 1 runs in this process."""
    from multiprocessing import Pool
    if procs <= 1:
        if init:
            init()
        for j in jobs:
            yield func(j)
        return
    with Pool(procs, initializer=init) as pool:
        yield from pool.imap_unordered(func, jobs, chunksize=1)


def lpt(items, weights, nparts):
    """Longest-processing-time-first assignment of weighted items to nparts parts. Returns (parts, loads)."""
    import heapq
    heap = [(0.0, k) for k in range(nparts)]
    parts = [[] for _ in range(nparts)]
    loads = [0.0] * nparts
    for i in sorted(range(len(items)), key=lambda i: (-weights[i], i)):
        load, k = heapq.heappop(heap)
        parts[k].append(items[i])
        loads[k] = load + weights[i]
        heapq.heappush(heap, (loads[k], k))
    return parts, loads


def sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))


# ============================================================================= command: counts (Phase A)
def core_key(profile):
    cnt = Counter(profile)
    return tuple(cnt[x] for x in range(SMAX, 2, -1))


def counts_job(profs):
    return [profile_counts(p) for p in profs]


def brute_job(p):
    t0 = time.time()
    lab, orb = brute_counts(p)
    return {"profile": list(p), "labelled": lab, "up_to_S4": orb, "seconds": round(time.time() - t0, 2)}


def counts_shards(nparts):
    """Core compositions (b7, b6, b5, b4, b3) with their profiles, assigned to parts by estimated work: one
    convolution per core class (x 10 kinds of fixed-point count) plus one inner product per profile."""
    groups = {}
    for p in partitions():
        groups.setdefault(core_key(p), []).append(p)
    keys = sorted(groups)
    w = [10.0 * sum(1 for b in k if b) + len(groups[k]) for k in keys]
    parts, loads = lpt(keys, w, nparts)
    return groups, parts, loads


def cmd_counts(a):
    t0 = time.time()
    groups, parts, loads = counts_shards(a.nparts)
    mine = parts[a.part]
    jobs = [groups[k] for k in mine]
    rows = []
    for res in pool_map(counts_job, jobs, a.procs):
        rows += res
    t1 = time.time()
    # direct enumeration + canonicalisation for the small profiles of this part (labelled (G)-tables <= --brute)
    small = [tuple(r["profile"]) for r in rows if r["g_tables"]["labelled"] <= a.brute]
    small.sort(key=lambda p: -[r for r in rows if tuple(r["profile"]) == p][0]["g_tables"]["labelled"])
    brute = list(pool_map(brute_job, small, a.procs))
    out = {"part": a.part, "nparts": a.nparts, "estimated_load": loads[a.part], **host_info(a.procs),
           "seconds_counts": round(t1 - t0, 1), "seconds_brute": round(time.time() - t1, 1),
           "rows": rows, "brute": brute}
    write_json(a.out / f"counts_part{a.part}.json", out)
    print(f"counts part {a.part}/{a.nparts}: {len(rows)} profiles in {t1 - t0:.1f}s, brute-force check of "
          f"{len(brute)} profiles in {time.time() - t1:.1f}s -> {a.out}/counts_part{a.part}.json", flush=True)


def merge_counts(a):
    files = sorted(a.out.glob("counts_part*.json"))
    parts = [json.loads(f.read_text()) for f in files]
    n = parts[0]["nparts"]
    assert sorted(x["part"] for x in parts) == list(range(n)) and all(x["nparts"] == n for x in parts), \
        "missing or mixed parts"
    rows = [r for x in parts for r in x["rows"]]
    order = {p: i for i, p in enumerate(partitions())}
    assert sorted(order[tuple(r["profile"])] for r in rows) == list(range(len(order))), "a profile is missing or twice"
    import rules_profiles
    assert [tuple(p) for p in rules_profiles.partitions()] == list(order), "profile list differs from rules_profiles"
    rows.sort(key=lambda r: order[tuple(r["profile"])])
    by = {tuple(r["profile"]): r for r in rows}
    # checks: 2025/26 reference, direct enumeration of small profiles, /tmp/plan/size.json
    r26 = by[PROFILE_2526]
    assert {k: r26["g_tables"][k] for k in REF_2526} == REF_2526, r26
    brute = [b for x in parts for b in x["brute"]]
    bad = [b for b in brute if (b["labelled"], b["up_to_S4"]) !=
           (by[tuple(b["profile"])]["g_tables"]["labelled"], by[tuple(b["profile"])]["g_tables"]["up_to_S4"])]
    assert not bad, bad[:5]
    size_check = None
    if a.size_json and Path(a.size_json).exists():
        sz = json.loads(Path(a.size_json).read_text())
        mism = [s["p"] for s in sz if (by[tuple(s["p"])]["g_tables"]["labelled"], by[tuple(s["p"])]["core"]["labelled"])
                != (s["g_tables"], s["core_labelled"])]
        size_check = {"file": str(a.size_json), "profiles_compared": len(sz), "mismatches": len(mism)}
        assert not mism, mism[:5]
    tot = {}
    for key in ("g_tables", "all_tables", "core"):
        tot[key] = {k: sum(r[key][k] for r in rows) for k in ("labelled", "up_to_S4")}
    tot["g_failing"] = {k: sum(r["g_failing"][k] for r in rows) for k in ("labelled", "up_to_S4")}

    def brief(r):
        return {"profile": pstr(r["profile"]), "g_tables": {k: r["g_tables"][k] for k in ("labelled", "up_to_S4")},
                "all_tables": {k: r["all_tables"][k] for k in ("labelled", "up_to_S4")},
                "core": {k: r["core"][k] for k in ("labelled", "up_to_S4")}}
    ext = {"most G-passing tables (labelled)": brief(max(rows, key=lambda r: r["g_tables"]["labelled"])),
           "most G-passing tables (up to S4)": brief(max(rows, key=lambda r: r["g_tables"]["up_to_S4"])),
           "fewest G-passing tables": brief(min(rows, key=lambda r: (r["g_tables"]["labelled"], order[tuple(r["profile"])]))),
           "most cores (labelled)": brief(max(rows, key=lambda r: r["core"]["labelled"])),
           "largest G-failing share": brief(max(rows, key=lambda r: r["g_failing"]["labelled"] / r["all_tables"]["labelled"]))}
    named = {name: brief(by[p]) for name, p in NAMED.items()}
    hist = Counter(len(str(r["g_tables"]["labelled"])) for r in rows)
    out = {"profiles": len(rows), "totals": tot, "extremes": ext, "named": named,
           "profiles_by_digits_of_labelled_G_count": dict(sorted(hist.items())),
           "profiles_with_a_single_G_table": [pstr(r["profile"]) for r in rows if r["g_tables"]["labelled"] == 1],
           "checks": {"ucl_2025_26": REF_2526, "brute_force_profiles": len(brute),
                      "brute_force_max_labelled": max((b["labelled"] for b in brute), default=0),
                      "size_json": size_check},
           "runs": [{k: x[k] for k in x if k not in ("rows", "brute")} for x in parts],
           "rows": rows}
    write_json(a.out / "counts.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "runs")}, indent=1))


# ============================================================================= command: maximal (Phase B)
def maximal_job(job):
    """Enumerate one shard (a two-row prefix): counts per profile and per number of types, the counts of the longer
    prefixes that splitting a large shard needs, and a deterministic uniform sample (crc32 of the row indices).
    The DFS emits tables in lexicographic order, so the tables with one three-row prefix form a contiguous block;
    four- and five-row prefix counts are kept per block, and only below prefixes with more than thr tables."""
    import zlib
    prefix, rate, thr = job
    t0 = time.time()
    prof, types, c3, sample, keep = Counter(), Counter(), Counter(), [], []
    labl = Counter()
    blk = {"p": None, "c4": Counter(), "c5": Counter()}

    def flush():
        if blk["p"] is not None and c3[blk["p"]] > thr:
            for q, v in sorted(blk["c4"].items()):
                keep.append([list(q), v])
                if v > thr:
                    keep.extend([list(r), w] for r, w in sorted(blk["c5"].items()) if r[:4] == q)
        blk["c4"].clear()
        blk["c5"].clear()

    def emit(t, stab):
        key = tuple(SIZE[j] for j in t)                  # rows are sorted by size: this is the profile
        prof[key] += 1
        labl[key] += 24 // stab
        types[sum(NNZ[j] for j in t)] += 1
        p3 = t[:3]
        if p3 != blk["p"]:
            flush()
            blk["p"] = p3
        c3[p3] += 1
        blk["c4"][t[:4]] += 1
        blk["c5"][t[:5]] += 1
        if rate and zlib.crc32(bytes(t)) % 1_000_000 < rate:
            sample.append(list(t))
    st = dfs_maximal(prefix, emit)
    flush()
    keep = ([[list(q), v] for q, v in sorted(c3.items())] + keep) if st[0] > thr else []
    return {"prefix": list(prefix), "canonical": st[0], "labelled": st[1], "leaves": st[2],
            "seconds": round(time.time() - t0, 3),
            "profiles": {pstr(k): [v, labl[k]] for k, v in prof.items()}, "types": dict(types), "sub": keep,
            "sample": sample}


def _init_dfs():
    fit_masks()


def cmd_maximal(a):
    t0 = time.time()
    fit_masks()
    pre = prefixes2()
    mine = [p for k, p in enumerate(pre) if k % a.nparts == a.part]
    jobs = [(p, a.sample_ppm, a.split) for p in mine]
    res = []
    for k, r in enumerate(pool_map(maximal_job, jobs, a.procs, _init_dfs)):
        res.append(r)
        if k % 100 == 0 or k == len(jobs) - 1:
            print(f"{k + 1}/{len(jobs)} prefixes, {sum(x['canonical'] for x in res):,} tables, "
                  f"{time.time() - t0:.0f}s", flush=True)
    out = {"part": a.part, "nparts": a.nparts, **host_info(a.procs), "seconds": round(time.time() - t0, 1),
           "sample_ppm": a.sample_ppm, "split": a.split, "prefixes": res}
    write_json(a.out / f"maximal_part{a.part}.json", out)
    print(f"maximal part {a.part}: {len(res)} prefixes, {sum(x['canonical'] for x in res):,} canonical tables, "
          f"{time.time() - t0:.0f}s", flush=True)


def make_shards(prefix_results, thr):
    """Shards for the full certification: a two-row prefix with at most thr tables, else its three-row children,
    and so on down to five rows (larger five-row prefixes are kept whole). Every canonical table has at least
    six rows, so the children of a prefix partition its tables."""
    shards = []
    for r in prefix_results:
        sub = {tuple(p): v for p, v in r["sub"]}
        mean_types = sum(int(k) * v for k, v in r["types"].items()) / max(1, r["canonical"])

        def split(p, n):
            if n <= thr or len(p) == 5:
                shards.append([list(p), n, round(mean_types, 2)])
                return
            kids = [(q, v) for q, v in sub.items() if len(q) == len(p) + 1 and q[:len(p)] == p]
            assert sum(v for _, v in kids) == n, (p, n)
            for q, v in sorted(kids):
                split(q, v)
        if r["canonical"]:
            split(tuple(r["prefix"]), r["canonical"])
    return shards


def merge_maximal(a):
    files = sorted(a.out.glob("maximal_part*.json"))
    parts = [json.loads(f.read_text()) for f in files]
    n = parts[0]["nparts"]
    assert sorted(x["part"] for x in parts) == list(range(n)), "missing parts"
    res = [r for x in parts for r in x["prefixes"]]
    pre = prefixes2()
    assert sorted(tuple(r["prefix"]) for r in res) == sorted(pre), "a prefix is missing or twice"
    canon = sum(r["canonical"] for r in res)
    lab = sum(r["labelled"] for r in res)
    prof = {}
    for r in res:
        for k, (c, l) in r["profiles"].items():
            d = prof.setdefault(k, [0, 0])
            d[0] += c
            d[1] += l
    t0 = time.time()
    dp = maximal_dp()
    dp_s = {pstr(p): v for p, v in dp.items()}
    mism = sorted(set(dp_s) ^ set(prof)) + [k for k in dp_s if k in prof and
                                            prof[k] != [dp_s[k]["up_to_S4"], dp_s[k]["labelled"]]]
    assert not mism, mism[:10]
    types = Counter()
    for r in res:
        for k, v in r["types"].items():
            types[int(k)] += v
    shards = make_shards(res, a.split)
    assert sum(s[1] for s in shards) == canon
    sample = sorted(t for r in res for t in r["sample"])
    write_json(a.out / "shards.json", {"split": a.split, "tables": canon, "shards": shards})
    write_json(a.out / "sample.json", {"sample_ppm": parts[0]["sample_ppm"], "tables": sample})
    secs = [r["seconds"] for r in res]
    out = {"maximal_tables": {"up_to_S4": canon, "labelled": lab},
           "dp_check": {"profiles": len(dp_s), "mismatches": 0, "dp_seconds": round(time.time() - t0, 1),
                        "dp_up_to_S4": sum(v["up_to_S4"] for v in dp.values()),
                        "dp_labelled": sum(v["labelled"] for v in dp.values())},
           "leaves_visited": sum(r["leaves"] for r in res),
           "prefixes": len(res), "prefix_seconds": {"sum": round(sum(secs), 1), "max": max(secs)},
           "shards": {"count": len(shards), "max_tables": max(s[1] for s in shards), "split": a.split},
           "sample": {"ppm": parts[0]["sample_ppm"], "tables": len(sample)},
           "types_histogram": dict(sorted(types.items())),
           "profiles": {k: {"up_to_S4": v[0], "labelled": v[1]} for k, v in
                        sorted(prof.items(), key=lambda kv: -kv[1][0])},
           "runs": [{k: x[k] for k in x if k != "prefixes"} for x in parts]}
    assert canon == out["dp_check"]["dp_up_to_S4"] and lab == out["dp_check"]["dp_labelled"]
    write_json(a.out / "maximal.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("profiles", "runs")}, indent=1))


# ============================================================================= command: certify
_CF = {}


def _init_certify():
    import count_fields  # noqa: F401  (load ortools once per process)
    fit_masks()


def certify_job(job):
    """Certify a list of tables ("tables"), or every table of a batch of shards ("shards": each shard re-enumerated
    by the DFS). Aggregated timings per number of types; per-shard table counts and statuses (for the coverage
    check); every table whose status is not VALID is returned in full with its profile."""
    kind, payload, tl = job
    t0 = time.time()
    groups = []
    if kind == "tables":
        groups.append((None, [tuple(t) for t in payload]))
    else:
        for pre in payload:
            tabs = []
            dfs_maximal(tuple(pre), lambda t, s: tabs.append(t))
            groups.append((list(pre), tabs))
    st = Counter()
    by_types = {}
    hist = Counter()
    bad, slow, shards = [], [], []
    for pre, tabs in groups:
        sst = Counter()
        for t in tabs:
            s, ts, tr, nt = certify_table(t, tl)
            st[s] += 1
            sst[s] += 1
            d = by_types.setdefault(nt, [0, 0.0, 0.0, 0.0])
            d[0] += 1
            d[1] += ts
            d[2] += tr
            d[3] = max(d[3], ts + tr)
            hist[min(int((ts + tr) * 1000), 10_000)] += 1      # 1 ms bins (10 s and more in the last bin)
            if s != "VALID":
                bad.append([list(t), s, round(ts, 3), pstr([SIZE[j] for j in t]), [list(ROWS[j]) for j in t]])
            slow.append((ts + tr, list(t)))
            if len(slow) > 40:
                slow = sorted(slow, reverse=True)[:20]
        if pre is not None:
            shards.append([pre, len(tabs), dict(sst)])
    return {"shards": shards, "tables": sum(len(t) for _, t in groups), "status": dict(st), "by_types": by_types,
            "hist_ms": dict(hist), "bad": bad, "slowest": [[round(x, 3), t] for x, t in sorted(slow, reverse=True)[:20]],
            "seconds": round(time.time() - t0, 3)}


def _sum_cert(results):
    st, by_types, hist, bad, slow = Counter(), {}, Counter(), [], []
    for r in results:
        st.update(r["status"])
        for k, v in r["by_types"].items():
            d = by_types.setdefault(int(k), [0, 0.0, 0.0, 0.0])
            d[0] += v[0]
            d[1] += v[1]
            d[2] += v[2]
            d[3] = max(d[3], v[3])
        hist.update({int(k): v for k, v in r["hist_ms"].items()})
        bad += r["bad"]
        slow += r["slowest"]
    return st, by_types, hist, bad, sorted(slow, reverse=True)[:20]


def quantile(hist, q):
    n = sum(hist.values())
    acc = 0
    for k in sorted(hist):
        acc += hist[k]
        if acc >= q * n:
            return k / 1000
    return None


def shard_part(shards, part, nparts):
    """Indices of the shards of one part: longest-processing-time-first over all shards, weight = tables x (a cost
    that grows with the mean number of types), largest first."""
    weights = [x[1] * (1.0 + x[2] / 20.0) for x in shards]
    parts, loads = lpt(list(range(len(shards))), weights, nparts)
    return sorted(parts[part], key=lambda i: (-weights[i], i)), loads[part]


def cmd_certify(a):
    t0 = time.time()
    records, resumed = [], 0
    if a.tables:
        tabs = json.loads(Path(a.tables).read_text())["tables"]
        if a.limit:
            tabs = tabs[:a.limit]
        mine = [t for k, t in enumerate(tabs) if k % a.nparts == a.part]
        jobs = [("tables", mine[i:i + a.chunk], a.time_limit) for i in range(0, len(mine), a.chunk)]
        tag = a.tag or "sample"
        ck = None
    else:
        sh = json.loads(Path(a.shards).read_text())["shards"]
        mine, load = shard_part(sh, a.part, a.nparts)
        tag = a.tag or f"part{a.part}of{a.nparts}"
        ck = a.out / f"certify_{tag}.jsonl"             # checkpoint: one finished batch per line (resume)
        done = set()
        if ck.exists():
            for line in ck.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue                               # a line cut off by an interruption: redone
                if any(tuple(x[0]) in done for x in r["shards"]):
                    continue
                records.append(r)
                done.update(tuple(x[0]) for x in r["shards"])
            resumed = len(records)
            ck.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))
        todo = [i for i in mine if tuple(sh[i][0]) not in done]
        batches, cur, n = [], [], 0                         # batches of >= a.batch tables, largest shards first
        for i in todo:
            cur.append(sh[i][0])
            n += sh[i][1]
            if n >= a.batch:
                batches.append(cur)
                cur, n = [], 0
        if cur:
            batches.append(cur)
        jobs = [("shards", b, a.time_limit) for b in batches]
        print(f"part {a.part}/{a.nparts}: {len(mine)} shards, {sum(sh[i][1] for i in mine):,} tables, "
              f"{len(done)} shards done before ({resumed} batches), {len(jobs)} batches to go", flush=True)
    fh = open(ck, "a") if ck else None
    st = Counter()
    for x in records:
        st.update(x["status"])
    ndone = sum(x["tables"] for x in records)
    for k, r in enumerate(pool_map(certify_job, jobs, a.procs, _init_certify)):
        records.append(r)
        st.update(r["status"])
        ndone += r["tables"]
        if fh:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
        if k % max(1, len(jobs) // 50) == 0 or k == len(jobs) - 1:
            print(f"{k + 1}/{len(jobs)} jobs, {ndone:,} tables, {dict(st)}, {time.time() - t0:.0f}s", flush=True)
    if fh:
        fh.close()
    wall = time.time() - t0
    st, by_types, hist, bad, slow = _sum_cert(records)
    n = sum(st.values())
    busy = sum(v[1] + v[2] for v in by_types.values())
    shards_done = [x for r in records for x in r.get("shards", [])]
    if not a.tables:
        got = {tuple(x[0]): x[1] for x in shards_done}
        assert len(got) == len(shards_done), "a shard was certified twice"
        assert got == {tuple(sh[i][0]): sh[i][1] for i in mine}, "shard coverage or table counts differ"
    out = {"tag": tag, "part": a.part, "nparts": a.nparts, **host_info(a.procs), "time_limit": a.time_limit,
           "wall_seconds": round(wall, 1), "resumed_batches": resumed, "tables": n, "status": dict(st),
           "tables_per_second": round(n / wall, 2) if wall and not resumed else None,
           "mean_seconds_per_table_in_worker": round(busy / max(1, n), 5),
           "quantiles_seconds": {q: quantile(hist, q) for q in (0.5, 0.9, 0.99, 0.999, 1.0)},
           "by_types": {k: {"tables": v[0], "mean_solve": round(v[1] / v[0], 5), "mean_realise": round(v[2] / v[0], 5),
                            "max_total": round(v[3], 3)} for k, v in sorted(by_types.items())},
           "hist_ms": dict(sorted(hist.items())), "bad": bad, "slowest": slow, "shards": shards_done}
    write_json(a.out / f"certify_{tag}.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_types", "hist_ms", "shards", "slowest")}, indent=1))


# ============================================================================= command: pilot (B0 summary)
def cmd_pilot(a):
    mx = json.loads((a.out / "maximal.json").read_text())
    sh = json.loads((a.out / "shards.json").read_text())
    certs = {f.stem[len("certify_"):]: json.loads(f.read_text()) for f in sorted(a.out.glob("certify_*.json"))}
    N_tab = mx["maximal_tables"]["up_to_S4"]
    samp = certs.get("sample")
    assert samp, "run certify on the sample first"
    vcpu = samp["procs"]
    out = {"maximal_tables": mx["maximal_tables"], "certification": {}, "projection": {}}
    for tag, c in certs.items():
        out["certification"][tag] = {k: c[k] for k in ("tables", "status", "wall_seconds", "tables_per_second",
                                                        "mean_seconds_per_table_in_worker", "quantiles_seconds",
                                                        "procs", "host", "time_limit")}
        out["certification"][tag]["non_valid"] = c["bad"]
    # projection from the uniform sample: mean busy time per table under full load, and the measured throughput
    mean_t = samp["mean_seconds_per_table_in_worker"]
    thr_meas = samp["tables_per_second"]
    thr_busy = vcpu / mean_t
    proj = {}
    for nvm in (1, 2, 5, 10, 20):
        for name, thr in (("measured throughput", thr_meas), ("busy time", thr_busy)):
            hours = N_tab / (nvm * thr) / 3600 + 0.15        # + about 9 min to start, install and copy back
            proj.setdefault(str(nvm), {})[name] = {"wall_hours": round(hours, 2),
                                                   "vm_hours": round(nvm * hours, 2),
                                                   "spot_usd": round(nvm * hours * SPOT_USD_PER_HOUR, 2),
                                                   "on_demand_usd": round(nvm * hours * ONDEMAND_USD_PER_HOUR, 2)}
    out["projection"] = {"tables": N_tab, "vcpus_per_vm": vcpu, "mean_seconds_per_table": mean_t,
                         "tables_per_second_per_vm": {"measured": thr_meas, "from_busy_time": round(thr_busy, 1)},
                         "cpu_hours": round(N_tab * mean_t / 3600, 1), "spot_usd_per_vm_hour": SPOT_USD_PER_HOUR,
                         "by_vms": proj, "shards": len(sh["shards"])}
    write_json(a.out / "pilot.json", out)
    print(json.dumps(out, indent=1))


def merge_certify(a):
    """Combine the B1 shards certify_part{i}of{n}.json: every shard of shards.json certified exactly once with its
    full number of tables; statuses summed. All VALID means: every maximal (G)-passing table has an explicit valid
    draw, so (G) is sufficient for every profile (merge lemma, fields_all.md)."""
    files = sorted(a.out.glob("certify_part*of*.json"))
    assert files, f"no certify_part*of*.json in {a.out}"
    parts = [json.loads(f.read_text()) for f in files]
    n = parts[0]["nparts"]
    assert all(x["nparts"] == n for x in parts), "parts of different runs"
    missing = sorted(set(range(n)) - {x["part"] for x in parts})
    assert not missing and len(parts) == n, f"missing parts: {missing[:20]}"
    want = {tuple(s[0]): s[1] for s in json.loads((a.out / "shards.json").read_text())["shards"]}
    got = {}
    for x in parts:
        for pre, ntab, st in x["shards"]:
            assert tuple(pre) not in got, f"shard {pre} certified twice"
            got[tuple(pre)] = (ntab, st)
    assert set(got) == set(want), "shards missing or unknown"
    short = [p for p in want if got[p][0] != want[p]]
    assert not short, f"shards with a different number of tables: {short[:5]}"
    status = Counter()
    for ntab, st in got.values():
        status.update(st)
    total = sum(status.values())
    bad = [b for x in parts for b in x["bad"]]
    out = {"tables": total, "status": dict(status), "all_valid": status.get("VALID", 0) == total,
           "non_valid": bad, "parts": n,
           "wall_seconds": {"max": max(x["wall_seconds"] for x in parts), "sum": sum(x["wall_seconds"] for x in parts)},
           "runs": [{k: x[k] for k in ("part", "host", "machine", "cpus", "procs", "wall_seconds", "tables")}
                    for x in parts],
           "mean_seconds_per_table_in_worker":
               sum(x["mean_seconds_per_table_in_worker"] * x["tables"] for x in parts) / max(1, total),
           "slowest": sorted((s for x in parts for s in x["slowest"]), reverse=True)[:20]}
    write_json(a.out / "certify.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "slowest"}, indent=1))


# ============================================================================= worked example and LP check (paper appendix)
def lp_feasible(rows, r=R, cap=CAP):
    """Is the continuous relaxation of the merged type program (T0, T1, T3 of fields_2526.md section 2) feasible?
    scipy/HiGHS. An infeasible LP is a Farkas certificate: a nonnegative combination of pot equations and cap
    inequalities that sums to 0 <= -1."""
    import numpy as np
    from itertools import combinations
    from scipy.optimize import linprog
    import count_fields as cf
    ty = cf.types_of(rows)
    size = {a: sum(row) for a, row in enumerate(rows)}
    npot = len(rows[0])
    var = {}
    ub = []
    for i, j in combinations(range(len(ty)), 2):
        (ai, _, ni), (aj, _, nj) = ty[i], ty[j]
        if ai != aj:
            var[i, j] = len(ub)
            ub.append(min(ni * nj, r * ni, r * nj))
    zv = {}
    for i, (a, p, n) in enumerate(ty):
        if a < 0 and n >= 2:
            zv[i] = len(ub)
            ub.append(min(n * (n - 1) // 2, n * r // 2))
    nv = len(ub)
    Aeq, beq, Aub, bub = [], [], [], []
    for i, (a, p, n) in enumerate(ty):
        for q in range(npot):
            row = np.zeros(nv)
            for j in range(len(ty)):
                if j != i and ty[j][1] == q and (min(i, j), max(i, j)) in var:
                    row[var[min(i, j), max(i, j)]] = 1
            if q == p and i in zv:
                row[zv[i]] = 2
            Aeq.append(row)
            beq.append(r * n)
        for b, sb in size.items():
            if b != a and sb > cap:
                row = np.zeros(nv)
                for j in range(len(ty)):
                    if ty[j][0] == b and (min(i, j), max(i, j)) in var:
                        row[var[min(i, j), max(i, j)]] = 1
                Aub.append(row)
                bub.append(cap * n)
    res = linprog(np.zeros(nv), A_ub=np.array(Aub) if Aub else None, b_ub=bub if Aub else None,
                  A_eq=np.array(Aeq), b_eq=beq, bounds=[(0, u) for u in ub], method="highs")
    assert res.status in (0, 2), res.message
    return res.status == 0


def cmd_lp(a):
    """Every invalid table of out/fields_all/invalid.json is infeasible already as a linear program; as a control,
    the VALID tables of the Phase C candidate set C (the invalid tables' neighbours) are reported too.
    -> OUT/lp_invalid.json"""
    import gzip
    inv = json.loads((a.out / "invalid.json").read_text())
    tabs = [t for r in inv["by_profile"] for t in r["invalid_tables"]]
    assert len(tabs) == inv["invalid_tables"]["up_to_S4"]
    feasible = [t for t in tabs if lp_feasible(t)]
    with gzip.open(a.out / "phase_c" / "candidates.json.gz", "rt") as fh:
        cand = json.load(fh)
    invset = {tuple(sorted(map(tuple, t))) for t in tabs}
    ctabs = [[list(ROWS[j]) for j in t] for t in cand["in_C"]]
    valid_c = [t for t in ctabs if tuple(sorted(map(tuple, t))) not in invset]
    out = {"invalid_tables": len(tabs), "lp_infeasible": len(tabs) - len(feasible), "lp_feasible": len(feasible),
           "control_valid_tables_of_C": len(valid_c),
           "control_lp_feasible": sum(lp_feasible(t) for t in valid_c)}
    write_json(a.out / "lp_invalid.json", out)
    print(json.dumps(out, indent=1))


def decide_rows(rows, time_limit=60.0):
    """decide_table for a table given as rows (every row must pass G)."""
    t = tuple(sorted(IDX[tuple(r)] for r in rows))
    return decide_table(canonical(t)[0], time_limit)


def cmd_example(a):
    """The worked example of the paper (Table 1 of the 27 invalid maximal tables, b1/nonvalid.json): the table is
    infeasible, as a type program and as a linear program, the tight associations are the ones used in Lemmas 5-6, and
    splitting the closing block (the four clubs of one association in the closing pot) into two associations of
    2+2 or 3+1 clubs, in every way that keeps the other clubs, gives a valid table. -> OUT/example.json"""
    nv = json.loads((a.out / "b1" / "nonvalid.json").read_text())
    tab = nv[0]["rows"]
    names = "XABCDEFG"
    assert [sum(r) for r in tab] == [6, 5, 5, 5, 5, 4, 4, 2]
    tight = [[names[i], q + 1] for i, r in enumerate(tab) for q in range(P) if r[q] and sum(r) + r[q] == 9]
    g, C, D, F, p = core_closing_witness(tab)
    assert (C, D, F, p) == (tuple(tab[3]), tuple(tab[4]), tuple(tab[2]), 2)
    base = {"table": tab, "pots": [sum(r[q] for r in tab) for q in range(P)], "tight": tight,
            "type_program": certify_table(tuple(sorted(IDX[tuple(r)] for r in tab)))[0],
            "decide": decide_rows(tab), "lp_feasible": lp_feasible(tab)}
    splits_out = []
    rest = [r for i, r in enumerate(tab) if i != 2]       # tab[2] = (1, 0, 4, 0): the closing block, one club in pot 1
    for k in (1, 2):                              # the closing pot's four clubs: k + (4 - k); the outside club goes along
        for outside in (0, 1):
            r1 = [outside, 0, k, 0]
            r2 = [1 - outside, 0, 4 - k, 0]
            new = rest + [r1, r2]
            splits_out.append({"split": [r1, r2], "status": decide_rows(new)})
    out = {**base, "splits": splits_out}
    write_json(a.out / "example.json", out)
    print(json.dumps(out, indent=1))


def cmd_merge(a):
    did = False
    if a.what == "invalid":
        merge_invalid(a)
        return
    if list(a.out.glob("certify_part*of*.json")) and a.what in ("all", "certify"):
        merge_certify(a)
        did = True
    if list(a.out.glob("counts_part*.json")) and a.what in ("all", "counts"):
        merge_counts(a)
        did = True
    if list(a.out.glob("maximal_part*.json")) and a.what in ("all", "maximal"):
        merge_maximal(a)
        did = True
    assert did, f"nothing to merge in {a.out}"


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["counts", "maximal", "certify", "merge", "pilot", "candidates", "decide", "lp", "example"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=str(OUT), help="output directory (default out/fields_all)")
    ap.add_argument("--brute", type=int, default=20000,
                    help="counts: direct enumeration for profiles with at most this many labelled (G)-tables")
    ap.add_argument("--size-json", default="/tmp/plan/size.json", help="merge: per-profile counts to compare with")
    ap.add_argument("--sample-ppm", type=int, default=10000, help="maximal: uniform sample, tables per million")
    ap.add_argument("--split", type=int, default=4000, help="maximal/merge: largest shard (tables) before splitting")
    ap.add_argument("--tables", default=None, help="certify: JSON file with a 'tables' list (row-index tuples)")
    ap.add_argument("--shards", default=None, help="certify: shards.json (full certification of this part)")
    ap.add_argument("--chunk", type=int, default=200, help="certify --tables: tables per job")
    ap.add_argument("--batch", type=int, default=2000, help="certify --shards: tables per job (whole shards)")
    ap.add_argument("--limit", type=int, default=None, help="certify --tables: only the first LIMIT tables")
    ap.add_argument("--time-limit", type=float, default=60.0, help="certify: CP-SAT time limit per table")
    ap.add_argument("--tag", default=None, help="certify: output name certify_TAG.json")
    ap.add_argument("--what", default="all", choices=["all", "counts", "maximal", "certify", "invalid"],
                    help="merge: which results")
    ap.add_argument("--seeds", default=str(OUT / "b1" / "nonvalid.json"), help="candidates: invalid maximal tables")
    ap.add_argument("--slice-rows", type=int, default=12,
                    help="candidates: validation slice = the full down-closure up to this many rows")
    ap.add_argument("--shard-size", type=int, default=1000, help="candidates: tables per shard")
    ap.add_argument("--candidates", default=None, help="decide: candidates.json.gz (default OUT/phase_c/)")
    ap.add_argument("--retry-limit", type=float, default=900.0, help="decide: time limit for an UNKNOWN's retry")
    a = ap.parse_args()
    a.out = Path(a.out)
    OUT = a.out
    {"counts": cmd_counts, "maximal": cmd_maximal, "certify": cmd_certify, "merge": cmd_merge,
     "pilot": cmd_pilot, "candidates": cmd_candidates, "decide": cmd_decide, "lp": cmd_lp,
     "example": cmd_example}[a.cmd](a)


if __name__ == "__main__":
    main()
