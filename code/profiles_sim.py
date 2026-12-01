"""Club-level Monte Carlo cross-check of core/profiles.py (UCL and UEL, 2024-27 access list).

Builds explicit clubs for 55 associations, applies the title-holder, vacancy, EPS and cup-winner
rules club by club (UCL Art. 3.03-3.08, UEL Art. 3.06-3.10), then draws random qualifying
outcomes with the exact exit counts of every path. Every simulated league phase must be one of
the enumerated profiles (a completeness check of the enumeration); the share of enumerated
profiles hit is a soundness indication.

    python3 code/profiles_sim.py [samples] [seed]   ->  out/profiles_v2/sim_check.json
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.profiles import to_pairs  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out" / "profiles_v2"

# default stages of the league clubs L1, L2, ... and of the cup winner (CIRC enclosure p.19)
def league_stages(r):
    ucl = {1: ["D"] * 4, 2: ["D"] * 4, 3: ["D"] * 4, 4: ["D"] * 4, 5: ["D"] * 3 + ["LP3"],
           6: ["D", "D", "LP3"]}.get(r)
    if ucl is None:
        if r <= 9:
            ucl = ["D", "LP3"]
        elif r == 10:
            ucl = ["D", "LP2"]
        elif r <= 14:
            ucl = ["CPPO", "LP2"]
        elif r == 15:
            ucl = ["CPQ2", "LP2"]
        elif r <= 22:
            ucl = ["CPQ2"]
        else:
            ucl = ["CPQ1"]
    uel = ["ED"] if r <= 5 else ["MQ2"] if r <= 12 else []        # next league club in the UEL
    return ucl + uel


def cup_stage(r):
    if r <= 7:
        return "ED"
    if r <= 12:
        return "PO"
    if r <= 15:
        return "MQ3"
    if r <= 33:
        return "MQ1"
    return None


def simulate(rng: random.Random):
    russia = rng.randint(16, 33)                 # suspended: no clubs
    liech = rng.randint(34, 55)                  # no league; its cup winner goes to the UECL
    assocs = [r for r in range(1, 56) if r != russia]
    focus = rng.sample(assocs[:20], rng.randint(1, 4)) if rng.random() < 0.7 else assocs

    def pick_assoc(pool=None):
        pool = pool or assocs
        if rng.random() < 0.6:
            f = [r for r in pool if r in focus]
            if f:
                return rng.choice(f)
        return rng.choice(pool)

    # clubs: (r, "L", position) league clubs, (r, "CW") cup winner (distinct from L1..L6 qualifiers)
    stage = {}
    for r in assocs:
        if r != liech:
            for i, s in enumerate(league_stages(r)):
                stage[(r, "L", i + 1)] = s
        cs = cup_stage(r)
        if cs and r != liech:
            stage[(r, "CW")] = cs
    ucl_lp, uel_lp = [], []          # league-phase clubs
    ucl_drop, uel_force, pobye = set(), [], []

    def ucl_th_club():
        r = pick_assoc()
        kind = rng.random()
        if kind < 0.5:
            cands = [c for c in stage if c[0] == r and c[1] == "L"]
            if cands:
                return rng.choice(cands)
        if kind < 0.6 and (r, "CW") in stage:
            return (r, "CW")
        return (r, "X", rng.random())        # a club not qualified for anything

    def uel_vacancy_309():
        """UEL 3.09: a vacated direct place goes to the play-off club of the highest-ranked association."""
        po = sorted(c for c in stage if stage[c] == "PO")
        c = po[0]
        del stage[c]
        uel_force.append(c)
        give_po_bye()

    def give_po_bye():
        for cat in ("MQ3", "MQ2"):
            m = sorted(c for c in stage if stage[c] == cat)
            if m:
                stage[m[0]] = "POBYE"
                return
        raise RuntimeError("no main-path club for a play-off bye")

    def uel_slot_lost(c):
        s = stage.pop(c)
        if s == "ED":
            uel_vacancy_309()
        elif s in ("PO", "POBYE"):
            give_po_bye()
        # main-path vacancies are refilled inside the main path

    th = []
    for holder in ("UCL", "UEL"):
        c = ucl_th_club()
        while c in th:
            c = ucl_th_club()
        th.append(c)
        s = stage.get(c)
        if s == "D":                                        # qualified directly: vacancy
            del stage[c]
            ucl_lp.append(c)
            if holder == "UCL":                             # 3.04(a)
                cands = [x for x in stage if stage[x].startswith("CP") and x[1] == "L" and x[2] == 1]
            else:                                           # 3.04(b)
                cands = []
                for x in stage:
                    if stage[x].startswith("CP") or stage[x].startswith("LP"):
                        above = [y for y in stage if y[0] == x[0] and y[1] == "L" and y[2] < x[2]]
                        if not above:
                            cands.append(x)
            v = rng.choice(cands)
            del stage[v]
            ucl_lp.append(v)
        else:
            ucl_lp.append(c)
            if s and (s.startswith("CP") or s.startswith("LP")):
                del stage[c]                                 # qualifying place given up
            elif s in ("ED", "PO", "POBYE", "MQ1", "MQ2", "MQ3"):
                uel_slot_lost(c)                             # UEL 3.06 / UCL 3.03

    # EPS (3.07-3.08): best league club not in the league phase; lower clubs move up one stage
    eps_pool = [x for x in assocs if x != liech]          # Liechtenstein has no league
    for r in rng.sample(eps_pool if rng.random() < 0.5 else [x for x in eps_pool if x <= 15], 2):
        pos = sorted(c for c in stage if c[0] == r and c[1] == "L")
        taken = {c[2] for c in ucl_lp if c[0] == r and c[1] == "L"} | \
            {c[2] for c in pos if stage[c] == "D"}
        p = 1
        while p in taken:
            p += 1
        c = (r, "L", p)
        ucl_lp.append(c)
        chain = [x for x in pos if x[2] >= p]
        if c in stage:
            old = [stage[x] for x in chain]
            for x in chain:
                del stage[x]
            for x, s in zip(chain[1:] + [(r, "L", 99)], old):
                stage[x] = s
            # the last stage is taken by the next unqualified club, labelled position 99

    # UECL title holder (UEL 3.07-3.10)
    c = ucl_th_club()
    while c in th:
        c = ucl_th_club()
    s = stage.get(c)
    if c in ucl_lp:
        uel_vacancy_309()                                   # it plays in the UCL
    elif s == "D":
        del stage[c]
        ucl_lp.append(c)                                    # P6: takes the UCL league-phase place
        uel_vacancy_309()
    elif s and (s.startswith("CP") or s.startswith("LP")):
        if rng.random() < 0.5:
            uel_vacancy_309()                               # chooses the UCL
        else:
            del stage[c]
            uel_lp.append(c)                                # chooses the UEL league phase
    elif s == "ED":
        uel_lp.append(c)
        del stage[c]
        m = [x for x in stage if stage[x] in ("PO", "POBYE", "MQ1", "MQ3") and x[1] == "CW"]   # 3.08(a)
        v = rng.choice(m)
        sv = stage.pop(v)
        if sv in ("PO", "POBYE"):
            give_po_bye()
        uel_force.append(v)
    elif s in ("PO", "POBYE", "MQ1", "MQ2", "MQ3"):
        del stage[c]
        uel_lp.append(c)
        if s in ("PO", "POBYE"):
            give_po_bye()
    else:
        uel_lp.append(c)

    # UCL paths: random fates with the exact exit counts (P2)
    k = rng.choice((0.3, 1, 3, 10))                         # how concentrated success is
    w = {r: rng.random() ** k for r in assocs}             # skewed club strength per association
    wc = {}

    def order(clubs):                                       # random strength per club, per association
        return sorted(clubs, key=lambda x: -w[x[0]] * wc.setdefault(x, rng.random() ** k))

    cp = [x for x in stage if stage[x].startswith("CP")]
    lp3 = [x for x in stage if stage[x] == "LP3"]
    lp2 = [x for x in stage if stage[x] == "LP2"]
    ucl_lp += [x for x in stage if stage[x] == "D"]
    # champions path: 5 to the UCL, 5 to the UEL league phase, 6 + 6 into the UEL play-offs
    po_ent = [x for x in cp if stage[x] == "CPPO"]
    rest = [x for x in cp if stage[x] != "CPPO"]
    po_ent = order(po_ent)
    k = rng.randint(max(0, len(po_ent) - 5), min(5, len(po_ent)))   # play-off entrants that win
    win, lose = po_ent[:k], po_ent[k:]
    rest = order(rest)
    nw, nl = 5 - len(win), 5 - len(lose)                  # Q3 winners that win / lose the play-offs
    win += rest[:nw]
    lose += rest[nw:nw + nl]
    rest = rest[nw + nl:]
    ucl_lp += win
    uel_lp += lose
    rng.shuffle(rest)
    to_po = rest[:6]                                         # UCL CP Q3 losers
    q2_losers = rest[6:18]
    to_po += rng.sample(q2_losers, 6)                        # UEL CP Q3 winners
    # league path: of the 8 Q3 clubs 2 reach the UCL, 6 the UEL; Q2 losers go to the main path
    q3_from_q2 = 8 - len(lp3)
    lp2 = order(lp2)
    q3 = lp3 + lp2[:q3_from_q2]
    lp_losers = lp2[q3_from_q2:]
    q3 = order(q3)
    ucl_lp += q3[:2]
    uel_lp += q3[2:]
    # UEL main path: 7 clubs reach the play-offs
    main = order([x for x in stage if stage[x] in ("MQ1", "MQ2", "MQ3")] + lp_losers)
    po = [x for x in stage if stage[x] in ("PO", "POBYE")] + to_po + main[:7]
    assert len(po) == 24, len(po)
    po = order(po)
    uel_lp += po[:12] + uel_force + [x for x in stage if stage[x] == "ED"]
    assert len(ucl_lp) == 36 == len(set(ucl_lp)), (len(ucl_lp), len(set(ucl_lp)))
    assert len(uel_lp) == 36 == len(set(uel_lp)), len(uel_lp)
    return (to_pairs(Counter(x[0] for x in ucl_lp).values()),
            to_pairs(Counter(x[0] for x in uel_lp).values()))


def main(n=200000, seed=0):
    ucl = {tuple(tuple(p) for p in q) for q in json.loads((OUT / "ucl.json").read_text())}
    uel = {tuple(tuple(p) for p in q) for q in json.loads((OUT / "uel.json").read_text())}
    rng = random.Random(seed)
    hit_c, hit_e, bad_c, bad_e = set(), set(), Counter(), Counter()
    for _ in range(n):
        a, b = simulate(rng)
        if a in ucl:
            hit_c.add(a)
        else:
            bad_c[a] += 1
        if b in uel:
            hit_e.add(b)
        else:
            bad_e[b] += 1
    res = {"samples": n, "seed": seed,
           "ucl": {"enumerated": len(ucl), "hit": len(hit_c), "outside": [list(map(list, p)) for p in bad_c]},
           "uel": {"enumerated": len(uel), "hit": len(hit_e), "outside": [list(map(list, p)) for p in bad_e]}}
    (OUT / "sim_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if k in ("samples", "seed") else {kk: (vv if kk != "outside" else len(vv))
                                                               for kk, vv in v.items()}) for k, v in res.items()}))
    return res


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:3]))
