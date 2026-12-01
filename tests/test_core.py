"""Run with:  python3 tests/test_core.py   (plain asserts; pytest also collects these)."""
import random
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from core import clusters, fields, rules, sampler  # noqa: E402

# max internal matches (5-tuple, 6-tuple) per draw, from the existing draft's Appendix C table
PUBLISHED = {"ucl-24-25": (9, 12), "ucl-25-26": (9, 11), "ucl-26-27": (8, 11),
             "uel-24-25": (9, 12), "uel-25-26": (8, 11), "uel-26-27": (8, 11),
             "uecl-25-26": (7, 10), "uecl-26-27": (8, 11)}


def test_counter_matches_brute_force():
    rng = np.random.default_rng(0)
    a = np.triu((rng.random((14, 14)) < 0.3).astype(np.uint8), 1)
    a = a + a.T
    for k in (3, 4, 5):
        brute = [sum(a[i, j] for i, j in combinations(s, 2)) for s in combinations(range(14), k)]
        assert list(clusters.internal_edges(a, k)) == brute
        m = 3
        want = [sum(1 for s, e in zip(combinations(range(14), k), brute) if e >= m and v in s)
                for v in range(14)]
        assert list(clusters.per_team(a, k, m)) == want
    assert clusters.triangles(a) == sum(1 for e in clusters.internal_edges(a, 3) if e == 3)


def test_real_draws():
    for name, (m5, m6) in PUBLISHED.items():
        f, edges = fields.load_real(name)
        adj = clusters.adjacency(f.n, edges)
        assert clusters.max_density(adj, 5) == m5, name
        assert clusters.max_density(adj, 6) == m6, name
        if name.startswith("uecl"):
            assert rules.violations(f, edges, r=1) == [], name
        else:
            assert rules.violations(f, edges) == [], name


def test_sampler_valid():
    f, _ = fields.load_real("ucl-25-26")
    rng = random.Random(1)
    for _ in range(20):
        e = sampler.heuristic_draw(f, rng)
        assert e is not None and len(e) == 144 and rules.violations(f, e) == []


def test_synthetic_profiles():
    for placement in ("spread", "top"):
        f = fields.synthetic(4, 3, placement)
        sizes = sorted(f.assoc_sizes().values(), reverse=True)
        assert sizes[:3] == [4, 4, 4] and sizes[3] == 1 and f.n == 36
        assert [f.pot.count(p) for p in range(4)] == [9] * 4
    f = fields.synthetic(4, 1, "spread")
    assert sorted(f.pot[v] for v in range(36) if f.assoc[v] == 0) == [0, 1, 2, 3]
    f = fields.synthetic(4, 1, "top")
    assert [f.pot[v] for v in range(36) if f.assoc[v] == 0] == [0] * 4


def test_circulant_metrics():
    """C(36;+-{1,4,10,17}) reproduces the local-sparsity values reported in the paper."""
    from core import metrics
    e = sorted({(min(i, (i + s) % 36), max(i, (i + s) % 36)) for i in range(36) for s in (1, 4, 10, 17)})
    m = metrics.all_metrics(36, e)
    assert (m["triangles"], m["max5"], m["max6"], m["at_cap5"]) == (0, 6, 8, 252)
    assert (m["cycles"][4], m["cyc_uniform"], m["cyc_weighted"]) == (42, 5290, 17981)
    assert (round(m["mutual_sd"], 2), m["mutual_max"], m["biclique_total"]) == (0.94, 4, 684)


def test_floor_on_sampled_draws():
    """Theorem (floor): every valid draw has a five-set with at least six internal matches."""
    f, _ = fields.load_real("ucl-25-26")
    rng = random.Random(1)
    for _ in range(5):
        a = clusters.adjacency(36, sampler.heuristic_draw(f, rng))
        assert clusters.max_density(a, 5) >= 6


def test_capped_draw():
    """Design 2: UEFA's procedure with the triangle ban gives a valid, triangle-free draw at the floor."""
    from core import uefa
    f, _ = fields.load_real("ucl-25-26")
    st = {}
    e = uefa.uefa_draw(f, random.Random(3), no_triangle=True, stats=st)
    a = clusters.adjacency(36, e)
    assert rules.violations(f, e) == [] and clusters.triangles(a) == 0
    assert clusters.max_density(a, 5) == 6 and clusters.max_density(a, 6) <= 9
    assert st["solver_calls"] > 0 and st["max_check_s"] > 0          # timing hook


def test_averaging_lemma():
    """Lemma (averaging): D_k <= floor(k D_{k-1} / (k-2)); in particular D5 <= 6 implies D6 <= 9. Checked on
    (i) random graphs grown edge by edge in random order while every five-set keeps at most six internal matches, so
    that they sit at D5 = 6 with triangles; (ii) the stored capped draws (out/exposure/*-uefa-cap2-trifree-s0.npz,
    5,000 per real UCL/UEL field), D5 = 6 and D6 <= 9; (iii) the stored draws under UEFA's procedure (20,000 per field,
    with triangles), D6 <= floor(6 D5 / 4)."""
    root = Path(__file__).resolve().parents[1]
    rng = random.Random(0)
    n_tri = 0
    for n in (11, 12, 13):
        for _ in range(4):
            a = np.zeros((n, n), dtype=np.uint8)
            pairs = list(combinations(range(n), 2))
            rng.shuffle(pairs)
            for u, v in pairs:
                a[u, v] = a[v, u] = 1
                if clusters.max_density(a, 5) > 6:
                    a[u, v] = a[v, u] = 0
            d5, d6 = clusters.max_density(a, 5), clusters.max_density(a, 6)
            assert d5 == 6 and d6 <= 9 and d6 <= 6 * d5 // 4
            assert clusters.max_density(a, 7) <= 7 * d6 // 5
            n_tri += clusters.triangles(a) > 0
    assert n_tri > 0                                   # the lemma is exercised beyond Mantel (graphs with triangles)

    def dmax(h):                                       # densest k-set per draw from the per-draw histograms
        return np.array([np.flatnonzero(row).max() for row in h])

    for f in ("ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27"):
        z = np.load(root / "out" / "exposure" / f"{f}-uefa-cap2-trifree-s0.npz")
        d5, d6 = dmax(z["hist5"]), dmax(z["hist6"])
        assert len(d5) == 5000 and (d5 == 6).all() and (d6 <= 9).all(), f
        z = np.load(root / "out" / "exposure" / f"{f}-uefa-cap2-s0.npz")
        d5, d6 = dmax(z["hist5"]), dmax(z["hist6"])
        assert (z["tri"] > 0).all() and (d6 <= 6 * d5 // 4).all(), f


def test_design1_example():
    """C(36;+-{1,4,10,17}) with residue pots obeys the pot rule; position 0 meets 4, 32 | 1, 17 | 10, 26 | 19, 35."""
    e = sorted({(min(i, (i + s) % 36), max(i, (i + s) % 36)) for i in range(36) for s in (1, 4, 10, 17)})
    f = fields.Field([f"p{v}" for v in range(36)], [v % 4 for v in range(36)], list(range(36)),
                     [f"a{v}" for v in range(36)])
    assert rules.violations(f, e) == []
    nb0 = sorted(v if u == 0 else u for u, v in e if 0 in (u, v))
    assert [sorted(x for x in nb0 if x % 4 == q) for q in range(4)] == [[4, 32], [1, 17], [10, 26], [19, 35]]


def test_uecl_design():
    """UECL Cayley design on Z18 x Z2: one opponent per coset pot, triangle-free, densest five-set 5 (the floor for
    6-regular graphs on 36 vertices)."""
    import uecl
    e = uecl.cayley_edges(uecl.OLD_DRAFT_S)
    f = fields.Field([f"p{v}" for v in range(36)], [uecl.pot_of(g) for g in uecl.ELEMS], list(range(36)),
                     [f"a{v}" for v in range(36)])
    assert len(e) == 108 and rules.violations(f, e, r=1) == []
    a = clusters.adjacency(36, e)
    assert clusters.triangles(a) == 0 and clusters.max_density(a, 5) == 5


def test_design_orientation():
    """Match days of the fixed designs (deploy.py schedule): the natural orientation gives every team four home and
    four away matches in C36(1,4,10,17), and three and three in the Conference League design, where of the matches
    along the involutions (9,0) and (9,1) the team (a,b) with a < 9 hosts the first and the team with a >= 9 the
    second."""
    from collections import Counter
    import deploy
    import uecl
    arcs = deploy.design_arcs()
    assert sorted({tuple(sorted(e)) for e in arcs}) == deploy.design_edges() and len(arcs) == 144
    assert Counter(h for h, _ in arcs) == Counter(a for _, a in arcs) == Counter({v: 4 for v in range(36)})
    ua = [(uecl.IDX[g], uecl.IDX[uecl.add(g, s)]) for g in uecl.ELEMS for s in ((1, 0), (2, 1))]
    ua += [(uecl.IDX[g], uecl.IDX[uecl.add(g, (9, 0))]) for g in uecl.ELEMS if g[0] < 9]
    ua += [(uecl.IDX[g], uecl.IDX[uecl.add(g, (9, 1))]) for g in uecl.ELEMS if g[0] >= 9]
    assert sorted({tuple(sorted(e)) for e in ua}) == uecl.cayley_edges(uecl.OLD_DRAFT_S) and len(ua) == 108
    assert Counter(h for h, _ in ua) == Counter(a for _, a in ua) == Counter({v: 3 for v in range(36)})


def test_groups_criterion_cyclic():
    """Proposition (Cayley designs with coset pots): Z36 and Z12 x Z3 have a single involution, which lies in every
    subgroup of order six, so no connection set with one element per coset exists (uecl.py groups)."""
    import uecl
    for name in ("Z36", "Z12xZ3"):
        r = uecl._group_job(name)
        assert r["involutions"] == 1 and r["normal_subgroups_order6"] >= 1 and not r["exists"], name
        assert all(not row["criterion"] and row["connection_sets"] == 0 for row in r["per_H"]), name


def test_find_designs():
    """Design finder: 33 triangle-free UCL candidates; only C36(1,8,10,17) seats UCL 2025/26 at cap 2."""
    import find_designs as fd
    c = fd.candidates("ucl")
    assert len(c) == 33 and all(x["D5"] == 6 for x in c)
    f = fields.load_real("ucl-25-26")[0]
    sparse = next(x for x in c if x["name"] == "C36(1,4,10,17)")
    strict = next(x for x in c if x["name"] == "C36(1,8,10,17)")
    assert fd._job((sparse, "field", f, "ucl", 2, 60, []))[1] == "INFEASIBLE"
    assert fd._job((strict, "field", f, "ucl", 2, 60, []))[1] == "FEASIBLE"
    assert fd.parse_profile("6 5 4^2 3 2^3 1^8") == [6, 5, 4, 4, 3, 2, 2, 2] + [1] * 8


def test_type_model():
    """count_fields.py: the type-level integer program agrees with the club-level CP-SAT model (core/model.py) on
    2025/26 tables: the real one; an extreme one at the single-association boundary (6-club association 0+0+3+3,
    5-club 0+1+0+4) with its three pairs in pots holding few small clubs; one step past the boundary for the 6-club
    and for the 5-club association. Both with the single-club associations merged per pot and not; a type-level
    solution becomes a valid draw by the construction of the exactness proof. The direct Burnside count of
    count_fields.py reproduces check_potcount's table counts for 2025/26 (identity permutation)."""
    import count_fields as cf
    from core import model
    f, _ = fields.load_real("ucl-25-26")
    sz = f.assoc_sizes()
    real = [tuple(sum(f.assoc[v] == a and f.pot[v] == p for v in range(36)) for p in range(4))
            for a in sorted(sz, key=lambda a: (-sz[a], a))]
    edge = cf.full_rows([(0, 0, 3, 3), (0, 1, 0, 4), (0, 3, 1, 0), (4, 0, 0, 0), (1, 2, 0, 0)], (0, 2, 2))
    past6 = cf.full_rows([(4, 1, 1, 0), (1, 2, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 0)], (0, 3, 4))
    past5 = cf.full_rows([(3, 1, 1, 1), (0, 5, 0, 0), (2, 1, 1, 0), (1, 1, 1, 1), (1, 1, 0, 1)], (0, 1, 6))
    for rows, want in ((real, "FEASIBLE"), (edge, "FEASIBLE"), (past6, "INFEASIBLE"), (past5, "INFEASIBLE")):
        assert [sum(r[p] for r in rows) for p in range(4)] == [9] * 4 and sorted(map(sum, rows)) == \
            sorted(cf.PROFILE_2526)
        st, sol = cf.type_solve(rows)
        assert st == want and cf.type_solve(rows, merge_singletons=False)[0] == want, rows
        assert model.solve(cf.table_field(rows), workers=1, time_limit=60)[0] == want, rows
        if sol:
            fld, e = cf.realize(rows, sol)
            assert len(e) == 144 and rules.violations(fld, e) == []
    import json                                        # the table count behind the field count is check_potcount's
    pc = json.loads((Path(__file__).resolve().parents[1] / "out" / "checks" / "potcount.json").read_text())
    assert cf.burnside_tables(guyon=True)[0] == pc["ucl-25-26"]["single_assoc_ok"]
    assert cf.burnside_tables(guyon=False)[0] == pc["ucl-25-26"]["all"]


def _real_profile(name):
    import json
    from collections import Counter
    from core import profiles
    d = json.loads((Path(__file__).resolve().parents[1] / "data" / "draws" / f"{name}.json").read_text())
    return profiles.to_pairs(Counter(n["countryCode"] for n in d["nodes"]).values())


def test_ucl_profiles_2427():
    """Exact UCL model (profiles.ucl_profiles): contains every real 2024/25-2026/27 field, equals the
    legacy 187-profile list (out/profiles.json), and the stored v2 list."""
    import json
    from core import profiles
    root = Path(__file__).resolve().parents[1]
    P = set(profiles.ucl_profiles())
    for s in ("24-25", "25-26", "26-27"):
        assert _real_profile(f"ucl-{s}") in P, s
    legacy = {tuple(tuple(x) for x in p) for p in json.loads((root / "out" / "profiles.json").read_text())}
    assert P == legacy and len(P) == 187
    v2 = root / "out" / "profiles_v2" / "ucl.json"
    if v2.exists():
        assert P == {tuple(tuple(x) for x in p) for p in json.loads(v2.read_text())}
    assert max(p[0][0] for p in P) == 7 and profiles.uefa_profiles is profiles.ucl_profiles


def test_uel_profiles_2427():
    """Exact UEL model: every real 2024/25-2026/27 UEL field is in out/profiles_v2/uel.json, and the
    default access-list scenario (computed here, fast) is a subset of the stored list."""
    import json
    from core import profiles
    P = {tuple(tuple(x) for x in p) for p in json.loads(
        (Path(__file__).resolve().parents[1] / "out" / "profiles_v2" / "uel.json").read_text())}
    for s in ("24-25", "25-26", "26-27"):
        assert _real_profile(f"uel-{s}") in P, s
    default = profiles._uel_structure(None, None, ("extra",))
    sub = profiles._uel_pairs(default)
    assert sub <= P and all(_real_profile(f"uel-{s}") in sub for s in ("24-25", "25-26", "26-27"))
    assert max(p[0][0] for p in P) == 5 and all(sum(a * b for a, b in p) == 36 for p in P)


def _draw(rows):
    """Explicit valid draw of a table from the type model (count_fields), or None if it has none."""
    import count_fields as cf
    st, sol = cf.type_solve(rows)
    if st != "FEASIBLE":
        return None
    for fast in (True, False):
        try:
            f, e = cf.realize(rows, sol, fast=fast)
        except AssertionError:
            continue
        if rules.violations(f, e) == []:
            return f, e
    raise AssertionError("type solution did not realise")


def _split(f, a, moved):
    """The field f with the clubs `moved` of association a put into a new association."""
    return fields.Field(f.names, f.pot, [len(f.assoc_names) if v in moved else f.assoc[v] for v in range(f.n)],
                        f.assoc_names + ["split"])


def test_merge_lemma():
    """fields_all.py, merge lemma (Appendix C of the paper): a valid draw of a table in which two associations
    a and b are merged is a valid draw of the table with a and b separate. Random draws (heuristic draws of the real
    2025/26 field, and type-model draws of random (G)-tables of random profiles), each association of >= 2 clubs
    split at random into two non-empty associations. Control: merging two associations of a valid draw usually
    breaks it, so the check is not vacuous."""
    import count_fields as cf
    import fields_all as fa
    rng = random.Random(7)
    draws = []
    f, _ = fields.load_real("ucl-25-26")
    for _ in range(5):
        draws.append((f, sampler.heuristic_draw(f, rng)))
    profs = [p for p in fa.partitions() if max(p) >= 2]
    while len(draws) < 45:
        rows = cf.sample_table(list(rng.choice(profs)), rng, rng.choice(["clubs", "rows"]))
        d = _draw(rows) if rows else None
        if d:
            draws.append(d)
    broken = 0
    for f, e in draws:
        assert rules.violations(f, e) == []
        for a in sorted(set(f.assoc)):
            clubs = [v for v in range(f.n) if f.assoc[v] == a]
            if len(clubs) >= 2:
                moved = set(rng.sample(clubs, rng.randint(1, len(clubs) - 1)))
                assert rules.violations(_split(f, a, moved), e) == [], (a, moved)
        a, b = rng.sample(sorted(set(f.assoc)), 2)                     # control: merge two associations
        merged = fields.Field(f.names, f.pot, [a if x == b else x for x in f.assoc], f.assoc_names)
        broken += rules.violations(merged, e) != []
    assert broken >= len(draws) // 2


def test_fields_all_burnside():
    """fields_all.py, Phase A: the labelled count and the Burnside count over the 5 conjugacy classes of S4 agree
    with direct enumeration plus S4-canonicalisation on small profiles (single clubs, pairs, all classes of
    fixed points), and reproduce the 2025/26 counts of Appendix C of the paper."""
    import fields_all as fa
    for p in [(7, 7, 7, 7, 3, 2, 2, 1), (2, 2, 2, 2) + (1,) * 28, (7, 7, 7, 5, 5, 5), (4, 4) + (1,) * 28,
              (7, 3, 3) + (1,) * 23, (7, 7, 7, 6, 6, 1, 1, 1)]:
        r = fa.profile_counts(p)
        assert fa.brute_counts(p) == (r["g_tables"]["labelled"], r["g_tables"]["up_to_S4"]), p
    r = fa.profile_counts(fa.PROFILE_2526)
    assert (r["g_tables"]["labelled"], r["g_tables"]["up_to_S4"]) == (2152182456, 89736093)
    assert (r["all_tables"]["labelled"], r["all_tables"]["up_to_S4"]) == (3720036368, 155093072)
    assert (r["core"]["labelled"], r["core"]["up_to_S4"]) == (22227232, 930498)
    assert r["g_tables"]["fixed"] == [2152182456, 247284, 0, 9, 0]


def test_maximality():
    """fields_all.py, Phase B: the merge test, maximal tables by brute force against the exact DP, and the DFS
    enumerator against the DP (canonical maximal tables with at least three 7-club rows)."""
    import fields_all as fa
    m = fa.mergeable
    assert m((1, 0, 0, 0), (0, 1, 0, 0)) and m((1, 0, 0, 0), (1, 0, 0, 0))     # single clubs always merge
    assert not m((4, 0, 0, 0), (1, 0, 0, 0)) and m((4, 0, 0, 0), (0, 1, 0, 0))  # (5,0,0,0) fails (G)
    assert not m((2, 0, 0, 0), (3, 0, 0, 0)) and m((2, 0, 0, 0), (0, 3, 0, 0))
    assert m((1, 1, 1, 1), (1, 1, 1, 0))                     # a merged 7-club association (2,2,2,1) is allowed
    assert not m((3, 0, 0, 0), (0, 2, 1, 1))                 # (3,2,1,1): 7 + 3 > 9
    big = [c for c in fa.ROWS if sum(c) >= 4]
    assert not any(m(c, d) for c in big for d in big)        # merged size >= 8 never passes (G)
    assert all(m(c, d) for c in fa.ROWS for d in fa.ROWS if sum(c) + sum(d) <= 4)
    assert fa.is_maximal([(2, 2, 2, 1)] * 5 + [(0, 0, 0, 1)])
    assert not fa.is_maximal([(2, 2, 2, 1)] * 4 + [(1, 1, 1, 1), (0, 0, 0, 2), (0, 0, 0, 1), (0, 0, 0, 1)])
    dp = fa.maximal_dp()
    assert sum(v["up_to_S4"] for v in dp.values()) == 45644261 and len(dp) == 121
    for p in [(7, 7, 7, 7, 7, 1), (7, 7, 7, 7, 6, 2), (7, 7, 7, 6, 6, 3), (7, 7, 7, 6, 4, 3, 2), (7, 7, 7, 7, 3, 3, 2),
              (7, 7, 7, 7, 4, 3, 1)]:
        d = dp.get(p, {"labelled": 0, "up_to_S4": 0})
        assert fa.brute_counts(p, fa.is_maximal) == (d["labelled"], d["up_to_S4"]), p
    got = []
    lab = 0
    for s1 in range(4):                                       # rows 0..3 are the four 7-club rows
        for s2 in range(s1, 4):
            lab += fa.dfs_maximal((0, s1, s2), lambda t, s: got.append(t))[1]
    three = [v for p, v in dp.items() if p.count(7) >= 3]
    assert len(got) == len(set(got)) == sum(v["up_to_S4"] for v in three)
    assert lab == sum(v["labelled"] for v in three)
    for t in got:
        rows = [fa.ROWS[j] for j in t]
        assert fa.is_maximal(rows) and fa.canonical(t)[0] == t
        assert [sum(r[q] for r in rows) for q in range(4)] == [9] * 4


def test_phase_c():
    """fields_all.py, Phase C (Appendix C of the paper, section 9): one-step splits and merges are inverse; the
    solver-free candidate set C of the 27 invalid maximal tables found by B1 has 423 tables and contains them; no
    profile of C is a UCL or UEL access-list profile, so (G) is exact for every access-list profile; the
    core-and-closing configuration (Lemmas 5-6) has no draw by the type model and the club-level model, while
    splitting its closing block 4 = 2 + 2 restores a draw (the hypothesis is sharp)."""
    import json
    import fields_all as fa
    root = Path(__file__).resolve().parents[1]
    seeds = fa.load_seeds(root / "out" / "fields_all" / "b1" / "nonvalid.json")
    assert len(seeds) == 27
    for t in seeds[:5]:
        for s in fa.splits(t):
            assert t in fa.merges(s)
    C, D = fa.candidate_sets(seeds, 8, log=lambda m: None)
    assert len(C) == 423 and set(seeds) <= C and len(D) == 93

    def plist(path):
        return {tuple(x for a, b in p for x in [a] * b) for p in json.loads(path.read_text())}
    access = plist(root / "out" / "profiles.json") | plist(root / "out" / "profiles_v2" / "uel.json")
    assert not {tuple(fa.SIZE[j] for j in t) for t in C} & access
    core = [(3, 3, 0, 0), (4, 1, 0, 0), (2, 0, 3, 0), (0, 4, 0, 1), (0, 1, 0, 4), (0, 0, 4, 0), (0, 0, 0, 4), (0, 0, 2, 0)]
    t = fa.canonical(tuple(sorted(fa.IDX[r] for r in core)))[0]
    assert t in seeds and fa.decide_table(t) == "INFEASIBLE"
    split = core[:6] + [(0, 0, 0, 2), (0, 0, 0, 2), (0, 0, 2, 0)]
    assert fa.decide_table(fa.canonical(tuple(sorted(fa.IDX[r] for r in split)))[0]) == "VALID"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
