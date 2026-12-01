"""Association profiles of a 36-team league phase (UEFA 2024-27 access list).

A profile is a list of pairs [(a1, b1), (a2, b2), ...]: b_x associations have a_x
teams each, a1 > a2 > ..., and sum(a_x * b_x) = 36.

Functions
---------
ucl_profiles()            every UCL league-phase profile the 2024-27 rules can produce (exact model below)
uel_profiles()            the same for the UEL league phase
uefa_profiles             alias of ucl_profiles (backward-compatible name)
uefa_profiles_legacy()    the first, simplified UCL encoding (187 profiles; it produced out/profiles.json)
ucl_max_by_rank(), uel_max_by_rank()   largest possible club count of the association at each access-list rank

Full derivation, quotes and the comparison with the legacy list: Appendix B of the paper.

Sources (all 2024-27 cycle; the access list is the same in all three seasons):
  [UCL]  Regulations of the UEFA Champions League 2024/25, 2025/26, 2026/27, Art. 3 and Annex A
         (official PDFs mirrored at https://kassiesa.net/uefa/files/2024-25-uefa-cl-rules.pdf,
         .../2025-26-uefa-cl-rules.pdf, https://rfef.es/sites/default/files/uefa_ucl_2627.pdf).
  [UEL]  Regulations of the UEFA Europa League 2024/25, 2025/26, 2026/27, Art. 3 and Annex A
         (https://kassiesa.net/uefa/files/2024-25-uefa-el-rules.pdf, .../2025-26-..., .../2026-27-...).
  [CIRC] UEFA "Club competitions 2024-27" circular with the default access list (enclosure p. 19),
         https://rfef.es/sites/default/files/pdf/circulares/Circular%203%20Ciclo%20competiciones%20clubes%20de%20UEFA.pdf

Modelling principles (apply to both competitions)
-------------------------------------------------
P1. Associations are identified by access-list rank 1..55. Which country holds which rank is
    free, so a profile only depends on the club counts per rank. Ranks 16+ are interchangeable
    "low" associations; there are enough of them (>= 38 with a champion, >= 17 with a UEL cup
    winner, after Russia's suspension and Liechtenstein's lack of a league).
P2. Qualifying and play-off results are free: any entrant can win or lose any tie, and the draws
    (seeded v unseeded, same-association clubs kept apart) never prevent a chosen set of winners.
    With n ties and w <= n chosen winners a valid pairing always exists, so only the number of
    winners per round matters [UCL/UEL Art. 14-15].
P3. Individual club coefficients are free: whenever a rule picks "the club with the highest
    individual club coefficient" from a pool, any club of that pool may be picked. Rules that
    pick by association rank ("the association ranked highest in the access list") are applied
    deterministically.
P4. Domestic outcomes are free (who wins the league or cup, who finishes where), and a title
    holder may be any club, including one that qualified for nothing domestically.
P5. Administrative events are excluded: no club refuses to enter, fails licensing, is excluded
    or is moved by the multi-club-ownership rules, and no association is newly suspended.
P6. A UECL title holder that qualifies directly for the UCL league phase takes that place
    (it may choose the UEL league phase instead [UEL 3.10]; we assume no club gives up a UCL
    league-phase place). One that only qualifies for the UCL qualifying phase may choose either.

UCL model (ucl_profiles) -- numbered rules, all from [UCL] Art. 3 / Annex A and [CIRC]
--------------------------------------------------------------------------------------
U1. Direct league-phase places via the domestic league: ranks 1-4: four clubs; rank 5: three;
    rank 6: two; ranks 7-10: one (the champion).                                   [Annex A]
U2. Champions path: 5 league-phase places, entered by the champions of ranks 11-55
    (ranks 11-14 in the play-offs, 15-22 in Q2, 23+ in Q1).                       [Annex A]
U3. League path: 2 league-phase places, entered by one club each of ranks 5-15
    (Q3: 4th of rank 5, 3rd of rank 6, runners-up of ranks 7-9; Q2: runners-up of ranks 10-15). [Annex A]
U4. UCL and UEL title holders each have a league-phase place even if they did not qualify
    domestically [3.03]. A holder that is not a direct domestic qualifier therefore adds one club
    to its association, whatever that association's rank (a holder that sits in the qualifying
    rounds gives its qualifying place up; that only removes options, see the proof note).
U5. If the UCL holder qualifies directly via its league, its place goes to "the domestic champion
    with the highest individual club coefficient of all the clubs that qualify for the champions
    path" [3.04(a)]: +1 champion of rank 11+; the champions path still yields 5 qualifiers.
U6. If the UEL holder qualifies directly via its league, its place goes to the champions-path or
    league-path club with the best coefficient "provided that this club is the highest ranked
    domestically of those from its association that have not already qualified for the league
    phase ... directly" [3.04(b)]. Hence: a champion of rank 11+, or the league-path club of
    ranks 5-10, or the league-path club of ranks 11-15 only if that association's champion was
    already moved up by U5. Paths are then refilled from earlier rounds, so they still yield 5 + 2.
U7. Two European Performance Spots (EPS), to the two associations with the best season
    association coefficient of the previous season [3.07]. Any association is eligible. The EPS
    goes to the association's best-placed club not already in the league phase, after U5/U6.
    It never changes the association's other entries [3.08]: (a) a place it vacates in the
    qualifying phase goes to the same association's next league club, and all lower clubs move up
    one stage [3.08(a), last paragraph]. So an EPS is +1 club and the association keeps its
    champions-path and league-path entrants. (Option eps_literal=False instead assumes that a
    champion taking an EPS hands its champions-path place to another association; it lowers the
    maximum of ranks 11+ by one but gives the same 187 profiles.) The 2024/25 text said "do not
    qualify ... via the domestic championship"; the difference (an EPS falling on a title holder)
    yields no other profile (proof note, section 3).
U8. Every club is in at most one place; each association has one champion-path entrant (its
    champion) and at most one league-path entrant, so path qualifiers come from distinct
    associations within each path.
    Consequence: max 7 clubs (ranks 1-5), 6 (rank 6), 5 (ranks 7-15), 4 (ranks 16+); 187 profiles,
    the same set as the legacy encoding.

UEL model (uel_profiles) -- numbered rules, from [UEL] Art. 3 / Annex A and [CIRC]
-------------------------------------------------------------------------------
E1. League phase = 12 direct domestic places (cup winner + next league club of ranks 1-5,
    cup winner of ranks 6-7) + UECL title holder + 5 UCL champions-path play-off losers
    + 6 UCL league-path losers (4 from Q3, 2 from the play-offs) + 12 UEL play-off winners. [CIRC p.5, Annex A]
E2. UEL play-offs (24 clubs, 12 winners): cup winners of ranks 8-12, 6 UCL champions-path Q3
    losers, 6 winners of the UEL champions-path Q3 (= the 12 UCL champions-path Q2 losers), and
    7 winners of the UEL main-path Q3. Main path: Q3 = cup winners of ranks 13-15 + 3 UCL
    league-path Q2 losers + 8 Q2 winners; Q2 = 4th of rank 6, 3rd of ranks 7-12 + 9 Q1 winners;
    Q1 = cup winners of ranks 16-33.                              [Annex A, Art. 3.05 table]
E3. Cup-winner substitutions (cup winner already qualified for the UCL or via the league) keep the
    association's number of UEL entries and their stages [3.02-3.04]; EPS reallocations likewise
    [UCL 3.08: the "overall quota ... increased by one"].
E4. If the UCL or UEL title holder qualified for the UEL through a domestic competition, its
    association's UEL places drop by one [UEL 3.06, UCL 3.03]. The vacated slot is refilled by
    the rule for "any other vacancies" [UEL 3.09], read as a rank rule: a direct league-phase slot
    goes to the play-off club of the highest-ranked association (the rank-8 cup winner); the
    play-off slot this frees goes, as a bye, to the main-path Q3 club of the highest-ranked
    association (rank 13's cup winner); main-path vacancies are refilled inside the main path.
E5. UECL title holder [3.07-3.10]: (a) not qualified for the UEL league phase domestically: +1 club to
    its association (any); (b) qualified directly: its place goes to the main-path/play-off club
    with the best coefficient "provided that the club is either the domestic cup winner or the
    highest domestically ranked club from its association that has not already qualified for the
    league phase ... directly". A 3rd/4th-placed main-path club always has a better-placed club of
    its association (in the UCL) that is not in the UEL league phase, so we read this as "a cup
    winner" (any of ranks 8-33); uel_profiles(uecl_fill_any=True) also allows the league clubs and
    gives the same 405 profiles; (c) qualified for the UCL and enters it: the place is refilled by
    E4's rule; (d) qualified
    for the UCL qualifying phase and chooses the UEL: +1 to its association and its UCL qualifying
    place is refilled from other associations.
E6. UCL-side moves that change the UEL: U5/U6 and title holders sitting in UCL qualifying remove
    clubs from the UCL paths. Removing a league-path club lets the league path send one more club
    to the UCL (Q3 is refilled by byes from Q2 so that it still has 8 clubs, 6 of them reaching
    the UEL). Removing a champion only removes options (proof note).
E7. Round sizes after any removal are restored by moving clubs up from the previous round [UCL 3.06,
    UEL 3.09], so every source in E1 keeps its size. Only these capacities matter:
      - league path: of the 8 UCL Q3 clubs exactly 6 reach the UEL; the UCL Q2 losers (3 by default)
        can still reach it via the main path;
      - main path: at most 7 main-path clubs reach the play-offs, plus any club given a bye
        straight into the play-offs by E4;
      - the play-offs produce exactly 12 winners; the UCL champions-path play-offs send exactly 5
        losers, so the champions of ranks 11-14 (play-off entrants) not in the UEL are in the UCL.
    Consequence: max 5 clubs (ranks 11-12), 4 (ranks 5-10, 13-15), 3 (ranks 1-4, 16-33), 2 (34+);
    405 profiles. No per-association cap exists in either competition's regulations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement

BASE = [4, 4, 4, 4, 3, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0]     # ranks 1..15, direct places (U1)
N_LOW = 9      # UCL stand-ins for ranks 16+: at most 5 champions + 2 EPS + 2 title-holder places

_B = 64        # a multiset of association sizes is stored as an integer: digit s-1 counts size s
_MARK = _B ** 9


def to_pairs(sizes) -> tuple:
    c = Counter(s for s in sizes if s > 0)
    return tuple(sorted(c.items(), reverse=True))


def to_sizes(pairs) -> list:
    return [a for a, b in pairs for _ in range(b)]


def _enc(size: int) -> int:
    return _B ** (size - 1) if size > 0 else 0


def _dec(code: int) -> list:
    code %= _MARK
    out, s = [], 1
    while code:
        code, n = divmod(code, _B)
        out += [s] * n
        s += 1
    return out


# ---------------------------------------------------------------------------------- UCL

def _ucl_rows(n_low: int = N_LOW) -> list:
    """(rank, direct places, champions-path entrant?, league-path entrant?) -- U1-U3."""
    rows = [(r, BASE[r - 1], r >= 11, r >= 5) for r in range(1, 16)]
    return rows + [(16 + i, 0, True, False) for i in range(n_low)]


def _ucl_options(r, d, cp, lp, eps_literal):
    """Every way one association can fill its league-phase clubs.
    Usage vector: (EPS, holder as extra club, U5 fill, U6 fill, CP qualifier, LP qualifier)."""
    out = set()
    for e in (0, 1):                                     # U7
        for t in (0, 1, 2):                              # U4: title holders not qualified directly
            for va in ((0, 1) if cp else (0,)):          # U5: champion moved up
                vbs = [""]
                if cp and not va:
                    vbs.append("cp")                     # U6: champion moved up
                if lp and (r <= 10 or va):
                    vbs.append("lp")                     # U6: league-path club moved up
                for vb in vbs:
                    cp_left = cp and not va and vb != "cp"
                    if cp_left and e and not eps_literal:
                        cp_left = False                  # alternative reading of 3.08(a)
                    for c in ((0, 1) if cp_left else (0,)):
                        for l in ((0, 1) if lp and vb != "lp" else (0,)):
                            size = d + e + t + va + (vb != "") + c + l
                            out.add((size, (e, t, va, int(vb != ""), c, l)))
    return sorted(out)


def _ucl_ok(st, final=False):
    E, T, VA, VB, C, L = st
    if E > 2 or VA > 1 or VB > 1 or T + VA + VB > 2 or C > 5 or L > 2:
        return False
    return not final or (E == 2 and T + VA + VB == 2 and C == 5 and L == 2)


def _ucl_dp(eps_literal=True, mark=None):
    states = {(0,) * 6: {0}}
    for row in _ucl_rows():
        opts = _ucl_options(*row, eps_literal)
        new = defaultdict(set)
        for st, codes in states.items():
            for size, u in opts:
                ns = tuple(a + b for a, b in zip(st, u))
                if not _ucl_ok(ns):
                    continue
                add = size * _MARK if row[0] == mark else _enc(size)
                new[ns].update(c + add for c in codes)
        states = new
    out = set()
    for st, codes in states.items():
        if _ucl_ok(st, final=True):
            out |= codes
    return out


def ucl_profiles(eps_literal: bool = True) -> list:
    """Every UCL league-phase profile (rules U1-U8, principles P1-P6)."""
    P = {to_pairs(_dec(c)) for c in _ucl_dp(eps_literal)}
    assert all(sum(a * b for a, b in p) == 36 for p in P)
    return sorted(P, reverse=True)


uefa_profiles = ucl_profiles


def ucl_max_by_rank(eps_literal: bool = True) -> dict:
    """{rank: largest possible number of UCL league-phase clubs}; rank 16 stands for all of 16+."""
    return {r: max(c // _MARK for c in _ucl_dp(eps_literal, mark=r)) for r in range(1, 17)}


# ---------------------------------------------------------------------------------- UEL
# Entrant categories of one association (E1, E2):
#   D      direct league-phase place          F       forced into the league phase by a rebalancing
#   LP3    UCL league path, enters Q3         LP2     UCL league path, enters Q2
#   CPPO   UCL champions path, enters PO (ranks 11-14)
#   CPLOW  UCL champions path, enters Q1/Q2 (rank 15 here; ranks 16+ are handled in bulk)
#   PO     UEL play-offs (cup winners 8-12)   POBYE   main-path club given a bye into the play-offs
#   MQ3 / MQ2   UEL main path, enters Q3 / Q2 (cup winners of ranks 16-33 enter Q1, handled in bulk)
CATS = ("D", "F", "LP3", "LP2", "CPPO", "CPLOW", "PO", "POBYE", "MQ3", "MQ2")
N_LOWA, N_LOWB = 17, 21      # ranks 16-33 with champion + cup winner (Russia suspended); 34-55 champion only


def _uel_default() -> dict:
    """rank -> Counter of entrant categories, default 2024-27 access list (E1, E2)."""
    t = {}
    for r in range(1, 5):
        t[r] = Counter(D=2)
    t[5] = Counter(D=2, LP3=1)
    t[6] = Counter(D=1, LP3=1, MQ2=1)
    t[7] = Counter(D=1, LP3=1, MQ2=1)
    for r in (8, 9):
        t[r] = Counter(PO=1, LP3=1, MQ2=1)
    t[10] = Counter(PO=1, LP2=1, MQ2=1)
    for r in (11, 12):
        t[r] = Counter(CPPO=1, LP2=1, PO=1, MQ2=1)
    for r in (13, 14):
        t[r] = Counter(CPPO=1, LP2=1, MQ3=1)
    t[15] = Counter(CPLOW=1, LP2=1, MQ3=1)
    return t


def _po_bye(t):
    """A play-off slot fell vacant: bye for the main-path Q3 club of the highest-ranked association (E4)."""
    for cat in ("MQ3", "MQ2"):
        for r in sorted(t):
            if t[r][cat]:
                t[r][cat] -= 1
                t[r]["POBYE"] += 1
                return
    raise ValueError("no main-path club left for a play-off bye")


def _force_po(t, r):
    t[r]["PO"] -= 1
    t[r]["F"] += 1
    _po_bye(t)


def _top_po(t):
    return min(r for r in t if t[r]["PO"])


def _uel_structure(h1, h2, h3):
    """Apply the title-holder events.  h1, h2: UCL / UEL holder, each None, ('lp', r): it is rank r's
    UCL league-path entrant (or, for the UEL holder, U6 moved that club up), ('dl', r): it holds one
    of rank r's direct UEL places, ('pl', r): it is rank r's UEL play-off cup winner, ('ml', r): it is
    rank r's main-path Q3 cup winner (r = 13-15).
    h3: UECL holder (E5): ('extra',) +1 anywhere; ('poforce', r): rank r's play-off cup winner is moved up
    (E5(b) or (c)) or is the holder; ('qual_main', r): rank r's main-path Q3 cup winner is the holder or is
    moved up by E5(b); ('lowforce',): E5(b) moves up a cup winner of rank 16-33; ('mainforce_any',): looser
    reading of E5(b), may also move up a 3rd/4th-placed main-path club; ('qual_lp', r): E5(d).
    Holder events that only remove a club without moving another one up (a champions-path entrant,
    a main-path Q1/Q2 entrant) are omitted: they only remove options (proof note, section 5)."""
    t = _uel_default()
    hs = [h for h in (h1, h2) if h]
    first = [h for h in hs if h[0] in ("lp", "pl", "ml")] + ([h3] if h3[0] in ("qual_lp", "qual_main") else [])
    for kind, r in first:
        if kind in ("ml", "qual_main"):
            if not t[r]["MQ3"]:
                return None
            t[r]["MQ3"] -= 1                            # main-path Q3 refilled from Q2 (E7)
            if kind == "qual_main":
                t[r]["F"] += 1                          # E5(a): holder in the league phase
            continue
        if kind in ("lp", "qual_lp"):
            cat = "LP3" if t[r]["LP3"] else "LP2"
            if not t[r][cat]:
                return None
            t[r][cat] -= 1
            if kind == "qual_lp":
                t[r]["F"] += 1                          # E5(d)
        else:
            if not t[r]["PO"]:
                return None
            t[r]["PO"] -= 1                             # E4: holder's play-off place lost
            _po_bye(t)
    if h3[0] == "poforce":                              # E5(b)/(c): a play-off club moved up
        r = h3[1]
        if not t[r]["PO"]:
            return None
        _force_po(t, r)
    for kind, r in [h for h in hs if h[0] == "dl"]:
        if not t[r]["D"]:
            return None
        t[r]["D"] -= 1                                  # E4: holder's direct place lost
        _force_po(t, _top_po(t))                        # refilled from the play-offs
    q3 = sum(c["LP3"] for c in t.values())
    q2 = sum(c["LP2"] for c in t.values())
    byes = 2 * (8 - q3) - q2                            # E7: Q3 refilled to 8 clubs
    assert 0 <= byes <= q2
    return t, q3, q2 - (8 - q3), h3[0]


def _canon(t):
    """Ranks with identical default entries are interchangeable once the structure is fixed."""
    groups = [(1, 2, 3, 4), (5,), (6,), (7,), (8, 9), (10,), (11, 12), (13, 14), (15,)]
    return tuple(tuple(sorted(tuple(t[r][c] for c in CATS) for r in g)) for g in groups)


def _uel_scenarios(uecl_fill_any=False):
    hold = [None] + [("lp", r) for r in range(5, 16)] + [("dl", r) for r in range(1, 8)] \
        + [("pl", r) for r in range(8, 13)] + [("ml", r) for r in range(13, 16)]
    t3 = [("extra",), ("mainforce_any" if uecl_fill_any else "lowforce",)] + [("poforce", r) for r in range(8, 13)] \
        + [("qual_lp", r) for r in range(5, 16)] + [("qual_main", r) for r in range(13, 16)]
    seen = {}
    for i, a in enumerate(hold):
        for b in hold[i:]:
            for c in t3:
                s = _uel_structure(a, b, c)
                if s is None:
                    continue
                key = (_canon(s[0]),) + s[1:]
                seen.setdefault(key, s)
    return list(seen.values())


def _uel_options(cnt, extra, mforce, any_main=False):
    """(size, (X, V, M, Z, W, extra used, mainforce used)) for one association; V = X + S."""
    out = set()
    rng = lambda c: range(cnt[c] + 1)                   # noqa: E731
    for x in rng("LP3"):
        for s in rng("LP2"):
            for a in rng("CPPO"):
                for b in rng("CPLOW"):
                    for p in rng("PO"):
                        for pb in rng("POBYE"):
                            for mf in ((0, 1) if mforce and any_main and cnt["MQ2"] else (0,)):
                                for m in range(cnt["MQ3"] + cnt["MQ2"] - mf + 1):
                                    for ex in ((0, 1) if extra else (0,)):
                                        size = cnt["D"] + cnt["F"] + x + s + a + b + p + pb + m + mf + ex
                                        out.add((size, (x, x + s, m, p + pb, a + b, ex, mf)))
    return sorted(out)


def _uel_dead(st, L2):
    """Monotone pruning: every coordinate only grows, so these violations are final (E7)."""
    X, V, M, Z, W, ex, mf = st
    u = max(0, V - 6)
    return V - 6 > L2 or M + u > 7 or Z + M + u > 12 or W + Z + M + u > 17 or ex > 1 or mf > 1


def _uel_finish(state, codes, q3, L2, mode, out, track_low=False):
    """Complete a mid-association state with the low associations (ranks 16+); E7 capacities."""
    _, V, M, Z, W, ex, mf = state                       # X was range-checked in _uel_dp
    u = V - 6                                           # league-path Q2 losers that make it via the main path
    if not 0 <= u <= L2:
        return
    K = M + u
    if K > 7:
        return
    f = 1 if mode == "lowforce" or (mode == "mainforce_any" and not mf) else 0   # forced low cup winner
    lowx = 1 if mode == "extra" and not ex else 0       # UECL holder from a low association
    for M1 in range(0, 7 - K + 1):                      # low cup winners through the main path
        p_cp = 12 - Z - K - M1                          # play-off winners from the champions path
        if p_cp < 0:
            break
        Blow = 5 - W + p_cp                             # low champions in the UEL league phase
        if Blow < 0:
            continue
        M1t = M1 + f
        for n2 in range(0, min(Blow, M1t) + 1):
            n1 = Blow + M1t - 2 * n2
            base = n2 * _enc(2) + n1 * _enc(1)
            variants = [base]
            if lowx:
                variants = [base + _enc(1)]
                if n1:
                    variants.append(base - _enc(1) + _enc(2))
                if n2:
                    variants.append(base - _enc(2) + _enc(3))
            for v in variants:
                for c in codes:
                    out.add(c + v)
                    if track_low:
                        out.add(-max(_dec(v), default=0))


def _uel_dp(struct, mark=None, track_low=False):
    t, q3, L2, mode = struct
    order = sorted(t, key=lambda r: (not t[r]["LP3"], r))   # league-path Q3 ranks first
    last_lp3 = max((i for i, r in enumerate(order) if t[r]["LP3"]), default=-1)
    states = {(0,) * 7: {0}}
    assert last_lp3 >= 0                                # at most 3 of the 5 Q3 league-path clubs are removed
    for i, r in enumerate(order):
        opts = _uel_options(t[r], mode == "extra", mode == "mainforce_any", mode == "mainforce_any")
        new = defaultdict(set)
        for st, codes in states.items():
            for size, d in opts:
                ns = tuple(a + b for a, b in zip(st, d))
                if _uel_dead(ns, L2):
                    continue
                add = size * _MARK if r == mark else _enc(size)
                new[ns].update(c + add for c in codes)
        if i == last_lp3:                               # X is final: 6 of the 8 UCL Q3 clubs reach the UEL
            merged = defaultdict(set)
            for st, codes in new.items():
                if max(0, q3 - 2) <= st[0] <= q3:
                    merged[(0,) + st[1:]] |= codes
            new = merged
        states = new
    out = set()
    for st, codes in states.items():
        _uel_finish(st, codes, q3, L2, mode, out, track_low)
    return out


def _uel_pairs(s):
    return {to_pairs(_dec(c)) for c in _uel_dp(s)}


def uel_profiles(workers: int = 1, uecl_fill_any: bool = False) -> list:
    """Every UEL league-phase profile (rules E1-E7, principles P1-P6). ~3 CPU-minutes.
    uecl_fill_any=True: E5(b) may also pick a league club of the main path (looser reading)."""
    S = _uel_scenarios(uecl_fill_any)
    P = set()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            for part in ex.map(_uel_pairs, S, chunksize=16):
                P |= part
    else:
        for s in S:
            P |= _uel_pairs(s)
    assert all(sum(a * b for a, b in p) == 36 for p in P)
    return sorted(P, reverse=True)


def _uel_low_max(state, q3, L2, mode):
    """Largest low-association size compatible with a final mid state, -1 if none (same checks as _uel_finish)."""
    X, V, M, Z, W, ex, mf = state
    if not (max(0, q3 - 2) <= X <= q3):
        return -1
    u, best = V - 6, -1
    if not 0 <= u <= L2 or M + u > 7:
        return -1
    K = M + u
    f = 1 if mode == "lowforce" or (mode == "mainforce_any" and not mf) else 0
    lowx = 1 if mode == "extra" and not ex else 0
    for M1 in range(0, 7 - K + 1):
        p_cp = 12 - Z - K - M1
        if p_cp < 0:
            break
        Blow = 5 - W + p_cp
        if Blow < 0:
            continue
        top = 2 if Blow and M1 + f else 1 if Blow + M1 + f else 0
        best = max(best, top + lowx)
    return best


def _uel_max_struct(struct):
    """Forward/backward pass over aggregate states: max size of every rank 1-15 and of a low association."""
    t, q3, L2, mode = struct
    order = sorted(t)
    opts = [_uel_options(t[r], mode == "extra", mode == "mainforce_any", mode == "mainforce_any") for r in order]
    fwd = [{(0,) * 7}]
    for op in opts:
        fwd.append({ns for st in fwd[-1] for _, d in op
                    for ns in [tuple(a + b for a, b in zip(st, d))] if not _uel_dead(ns, L2)})
    low = {st: _uel_low_max(st, q3, L2, mode) for st in fwd[-1]}
    good = {st for st, v in low.items() if v >= 0}
    best = {16: max(low.values(), default=-1)}
    for i in range(len(order) - 1, -1, -1):
        prev, m = set(), -1
        for st in fwd[i]:
            for size, d in opts[i]:
                if tuple(a + b for a, b in zip(st, d)) in good:
                    prev.add(st)
                    m = max(m, size)
        best[order[i]] = m
        good = prev
    return best


def uel_max_by_rank(workers: int = 1) -> dict:
    """{rank: largest possible number of UEL league-phase clubs}; rank 16 stands for all of 16+.
    ~30 CPU-minutes; use workers."""
    best = {r: 0 for r in range(1, 17)}
    S = _uel_scenarios()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_uel_max_struct, S, chunksize=8))
    else:
        res = [_uel_max_struct(s) for s in S]
    for m in res:
        for r, v in m.items():
            best[r] = max(best[r], v)
    return best


# ---------------------------------------------------------------------------------- legacy

def uefa_profiles_legacy() -> list:
    """First, simplified UCL encoding (187 profiles; source of out/profiles.json). Rules:
      direct league-phase places by association rank: ranks 1-4 four clubs, rank 5 three,
          rank 6 two, ranks 7-10 one (the champion)
      2 European Performance Spots: +1 club to each of two different associations ranked 1-15
      champions path: 5 qualifiers, champions of associations ranked 11 or lower
      league path: 2 qualifiers, non-champions of different associations ranked 5-15
      2 title-holder places (UCL, UEL). A title holder that did not qualify through its
          league adds one club to its association (any association). A vacant UCL
          title-holder place goes to one more champion (rank 11 or lower); a vacant UEL
          title-holder place goes to one more league-path-type club (ranks 5-15).
    Superseded by ucl_profiles(); see Appendix B of the paper for the differences."""
    out = set()
    R = len(BASE)                       # index 0..14 = ranks 1..15, then N_LOW low associations
    everyone = range(R + N_LOW)
    champs_pool = list(range(10, R + N_LOW))            # ranks 11+
    league_pool = list(range(4, R))                     # ranks 5..15
    for s_ucl in (0, 1):                # 1 = UCL holder takes its place as an extra club
        for s_uel in (0, 1):
            n_ch = 5 + (1 - s_ucl)
            n_lp = 2 + (1 - s_uel)
            holders = s_ucl + s_uel
            for eps in combinations(range(R), 2):
                for lp in combinations(league_pool, n_lp):
                    base = BASE + [0] * N_LOW
                    for i in eps:
                        base[i] += 1
                    for i in lp:
                        base[i] += 1
                    # champions: only how many fall in ranks 11-15 (and which) matters
                    for ch in combinations(champs_pool, n_ch):
                        if any(c >= R for c in ch) and list(c for c in ch if c >= R) != \
                                list(range(R, R + sum(c >= R for c in ch))):
                            continue            # low associations are interchangeable
                        sz = base[:]
                        for i in ch:
                            sz[i] += 1
                        for th in combinations_with_replacement(everyone, holders):
                            fin = sz[:]
                            for i in th:
                                fin[i] += 1
                            out.add(to_pairs(fin))
    return sorted(out, reverse=True)
