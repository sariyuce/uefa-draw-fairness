"""Summary of the symmetric-design coverage runs (stage 1, stage 2, realistic profiles, descendants) -> out/seat_all/summary.json.
Reads only raw outputs: out/seat_all/logs/full_part*.log, fails/*.jsonl, stage2allowed/, stage2b/, desc/, profiles_v2/, fields_all/maximal.json."""
import ast, glob, json, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields_all as fa  # noqa: E402
ROOT = HERE.parent
O = ROOT / "out" / "seat_all"
pat3 = lambda s: tuple(sorted((x for x in s if x >= 3), reverse=True))

tot = Counter()
for f in sorted(glob.glob(str(O / "logs/full_part*.log"))):
    m = re.findall(r"DONE (\{.*?\}) fails", open(f).read())
    assert len(m) == 1, f
    tot.update(ast.literal_eval(m[0]))
maximal = sum(v["up_to_S4"] for v in json.load(open(ROOT / "out/fields_all/maximal.json"))["profiles"].values())
assert sum(tot.values()) == maximal
ucl_pat = {tuple(x["pattern"]) for x in json.load(open(ROOT / "out/profiles_v2/ucl_patterns3.json"))}
uel_prof = json.load(open(ROOT / "out/profiles_v2/uel.json"))
uel_pat = {pat3([a for a, b in p for _ in range(b)]) for p in uel_prof}
ucl_prof = json.load(open(ROOT / "out/profiles_v2/ucl.json"))
P = [tuple(p) for p in fa.partitions()]
U = {p for p in P if pat3(p) in ucl_pat}
V = {p for p in P if pat3(p) in uel_pat}
F = set()
for f in sorted(glob.glob(str(O / "fails/seat_part*of5.jsonl"))):
    for line in open(f):
        F |= {tuple(t) for t, _ in json.loads(line)["fails"]}
prof = lambda t: tuple(fa.SIZE[j] for j in t)
d31 = {tuple(x["table"]) for x in json.load(open(O / "fails/allowed31_failures.json"))}
res = {}
for f in glob.glob(str(O / "stage2allowed/*.jsonl")) + glob.glob(str(O / "stage2b/p*.jsonl")):
    for line in open(f):
        r = json.loads(line); res[tuple(r["table"])] = r
desc = json.load(open(O / "desc/part0of1.json"))
screen = {r["id"]: r for r in json.load(open(ROOT / "out/census/screen.json"))}
none18 = [t for t in d31 if res[t]["design"] is None]
S = {
    "maximal_tables": maximal, "seated_C36_1234": tot["6325"], "seated_6586": tot["6586"], "failures": tot["FAIL"],
    "share_C36": tot["6325"] / maximal, "share_6586": tot["6586"] / maximal, "share_both": (tot["6325"] + tot["6586"]) / maximal,
    "share_fail": tot["FAIL"] / maximal, "failures_checked": len(F),
    "ucl_patterns": len(ucl_pat), "uel_patterns": len(uel_pat), "ucl_realistic_profiles": len(U), "uel_realistic_profiles": len(V),
    "ucl_access_profiles": len(ucl_prof), "uel_access_profiles": len(uel_prof),
    "ucl_access_all_pass": all(pat3([a for a, b in p for _ in range(b)]) in ucl_pat for p in ucl_prof),
    "uel_access_all_pass": all(pat3([a for a, b in p for _ in range(b)]) in uel_pat for p in uel_prof),
    "failures_in_ucl_realistic": sum(prof(t) in U for t in F), "failures_in_uel_realistic": sum(prof(t) in V for t in F),
    "maximal_in_ucl_realistic": sum(v["up_to_S4"] for k, v in json.load(open(ROOT / "out/fields_all/maximal.json"))["profiles"].items()
                                    if pat3(tuple(int(x) for tok in k.split() for x in ([int(tok.split('^')[0])] * int(tok.split('^')[1]) if '^' in tok else [int(tok)]))) in ucl_pat),
    "maximal_in_uel_realistic": sum(v["up_to_S4"] for k, v in json.load(open(ROOT / "out/fields_all/maximal.json"))["profiles"].items()
                                    if pat3(tuple(int(x) for tok in k.split() for x in ([int(tok.split('^')[0])] * int(tok.split('^')[1]) if '^' in tok else [int(tok)]))) in uel_pat),
    "rule31_failures": len(d31), "rule31_seated_third": sum(res[t]["design"] is not None for t in d31), "rule31_none": len(none18),
    "none18_profiles": sorted({fa.pstr(list(prof(t))) for t in none18}),
    "descendant_pairs": sum(c for _, c in desc), "descendant_median": sorted(c for _, c in desc)[len(desc) // 2], "descendant_tables": len(desc),
    "C36_1234": {"D5": screen[6325]["max5"], "triangles": screen[6325]["triangles"]},
    "g6586": {"D5": screen[6586]["max5"], "triangles": screen[6586]["triangles"]},
    "designs_tested": sum(1 for r in screen.values() if r["pots"] == "FEASIBLE"),
    "shards": 220050,
}
(O / "summary.json").write_text(json.dumps(S, indent=1))
print(json.dumps({k: v for k, v in S.items()}, indent=1))
