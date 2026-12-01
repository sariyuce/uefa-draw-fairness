"""Which multisets of association sizes >= 3 can a UCL league phase have? (the "3+ patterns")

  python3 code/size_patterns.py        -> out/profiles_v2/ucl_patterns3.json

1. EXACT: the patterns of the 187 UCL access-list profiles (out/profiles_v2/ucl.json, written by make_profiles_v2.py
   from core.profiles._ucl_dp: direct clubs by rank, champions path, league path, 2 EPS, 2 title holders, total 36).
2. MODEL (independent cross-check, the "base allocation plus 4 bonus berths" argument):
     ranks 1-4: 4 clubs; rank 5: 3 or 4 (3 direct + a qualifier); rank 6: 2 or 3; ranks 7-15: 1 or 2; ranks 16+: 0 or 1;
     bonus berths: EPS 1 and EPS 2 (two different associations, any rank) and the two title holders (+1 each, any
     association, may be the same one). The total of 36 is not imposed here, so the model can only over-generate.
3. FILTER: a profile (partition of 36) can occur only if its sizes >= 3, sorted, form one of the patterns.
"""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
OUT = ROOT / "out" / "profiles_v2"


def pattern3(sizes):
    return tuple(sorted((x for x in sizes if x >= 3), reverse=True))


def exact_patterns():
    pl = json.loads((OUT / "ucl.json").read_text())
    c = Counter()
    for p in pl:
        c[pattern3([a for a, b in p for _ in range(b)])] += 1
    return c


def model_patterns():
    """Patterns of sizes >= 3 from base allocation + 4 bonus berths (no total-36 constraint)."""
    # association slots; reps of the mid and tail classes: at most 4 can receive a bonus
    slots = [("top", (4,))] * 4 + [("r5", (3, 4)), ("r6", (2, 3))] + [("mid", (1, 2))] * 4 + [("tail", (0, 1))] * 4
    n = len(slots)
    pats = set()
    for eps in itertools.combinations(range(n), 2):                      # two different associations
        for th in itertools.combinations_with_replacement(range(n), 2):  # two title holders
            bonus = Counter(eps) + Counter(th)
            if max(bonus.values()) > 3:                                  # at most EPS + two holders on one association
                continue
            free = [i for i in range(n) if bonus[i] == 0]
            hit = [i for i in range(n) if bonus[i] > 0]
            for bases in itertools.product(*[slots[i][1] for i in hit]):
                sizes = [b + bonus[i] for b, i in zip(bases, hit)]
                # the unbonused slots keep their base: only rank 5 (3 or 4), ,
                # and the four top associations (4) can reach size >= 3
                for i in free:                                           # unbonused slots keep their base size
                    if slots[i][0] == "top":
                        sizes.append(4)
                opt = [slots[i][1] for i in free if slots[i][0] in ("r5", "r6")]   # rank 5: 3 or 4, rank 6: 2 or 3
                for extra in itertools.product(*opt):
                    pats.add(pattern3(sizes + list(extra)))
    return pats


def model2_patterns():
    """Independent re-implementation of the access list at the level of size patterns (a DP over associations).
    Direct clubs by rank 1..10: 4,4,4,4,3,2,1,1,1,1; ranks 11+ have none. Budgets, each spent exactly:
      2 league-path winners (distinct associations of ranks 5-15, one league-path club each),
      5 champions-path winners (distinct associations of ranks 11+, incl. nine stand-ins for ranks 16+),
      2 EPS (distinct associations, any rank), 2 title-holder berths (+1 each, any association, may coincide).
    25 + 2 + 5 + 2 + 2 = 36. A title holder that qualifies directly only moves its berth to another association, which
    'any association' already covers, so this is a superset of the exact model (equal if no pattern is lost)."""
    direct = [4, 4, 4, 4, 3, 2, 1, 1, 1, 1] + [0] * 5 + [0] * 9
    league_ok = [False] * 4 + [True] * 11 + [False] * 9            # ranks 5-15
    champ_ok = [False] * 10 + [True] * 14                          # ranks 11+
    states = {(0, 0, 0, 0, ()): 1}
    for a, d in enumerate(direct):
        nxt = set()
        for (l, c, e, t, pat) in states:
            for dl in ((0, 1) if league_ok[a] and l < 2 else (0,)):
                for dc in ((0, 1) if champ_ok[a] and c < 5 else (0,)):
                    for de in ((0, 1) if e < 2 else (0,)):
                        for dt in range(0, 3 - t):
                            size = d + dl + dc + de + dt
                            if size > 7:
                                continue
                            q = tuple(sorted(pat + ((size,) if size >= 3 else ()), reverse=True))
                            nxt.add((l + dl, c + dc, e + de, t + dt, q))
        states = {s: 1 for s in nxt}
    return {pat for (l, c, e, t, pat) in states if (l, c, e, t) == (2, 5, 2, 2)}


def passes(profile, patterns):
    """profile: sizes of all associations (partition of 36)."""
    return pattern3(profile) in patterns


def main():
    ex = exact_patterns()
    mo = model_patterns()
    m2 = model2_patterns()
    print("model with path budgets:", len(m2), "| exact missing from it:", len(set(ex) - m2), "| it has but exact lacks:", len(m2 - set(ex)))
    for p in sorted(m2 - set(ex), key=lambda p: (-len(p), p))[:12]:
        print("   model2 only:", p)
    print("exact patterns (>=3):", len(ex), "| simple bonus model patterns:", len(mo))
    print("in the model but not exact:", len(mo - set(ex)), "| exact but not in the model:", len(set(ex) - mo))
    for p in sorted(mo - set(ex), key=lambda p: (-len(p), p))[:12]:
        print("   model only:", p)
    for p in sorted(set(ex) - mo)[:12]:
        print("   exact only:", p)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "ucl_patterns3.json").write_text(json.dumps([{"pattern": list(p), "profiles": n} for p, n in sorted(ex.items(), key=lambda kv: (-len(kv[0]), kv[0]))]))
    print("wrote", OUT / "ucl_patterns3.json")


if __name__ == "__main__":
    main()
