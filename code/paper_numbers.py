"""Recompute every number quoted in paper/main.tex from the outputs and check the text quotes it.

Each claim is a string built from the computed values; it must appear verbatim in the LaTeX
source (after joining lines). The script prints every claim with OK or MISSING and exits with
status 1 if any is missing.

  python3 code/paper_numbers.py
Output: out/paper_numbers.json
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "out"
sys.path.insert(0, str(HERE))
from core import clusters, fields, rules  # noqa: E402
from implications import COMPLETED, DECISIVE_A, DRAW_PROB, HFA_ELO, OBSERVED, TOL_COARSE, elo_snapshot  # noqa: E402  (Sec. 2.2, 3.4)
import uecl  # noqa: E402  (Sec. 3.7: the group Z18 x Z2, its pots and UEFA's prohibited clashes)
_raw = (ROOT / "paper" / "main.tex").read_text()
_raw = re.sub(r"\\iffalse.*?\\fi\b", "", _raw, flags=re.S)            # the earlier, longer appendix is kept but not typeset
_raw = re.sub(r"(?<!\\)%[^\n]*", "", _raw)                               # LaTeX comments are not part of the paper
TEX = re.sub(r"\s+", " ", _raw)
claims = []


def load(p):
    return json.loads((OUT / p).read_text())


# Claims of text that is no longer typeset (the Conference League appendix and the parts of the earlier, longer appendix kept
# commented out in paper/main.tex). Their assertions still run; only the check that the text quotes them is retired.
RETIRED = ['compare row other', 'TV mean', 'breaks', 'capped per-team (app)', 'capped resolution', 'capped se', 'capped timing', 'capped z', 'ceremony draws (app)', 'ceremony time (app)', 'clique eight', 'compare caption', 'compare caption draws', 'compare caption other', 'compare caption ucl', 'compare lottery', 'compare opponents', 'compare per-team', 'count by amax', 'draws per field (table 1)', 'draws per field (typical)', 'example caption', 'example five', 'example pots', 'example row A', 'example row B', 'example row C', 'example row D', 'example row E', 'example row F', 'example row G', 'example row X', 'example slots', 'example splits', 'example tight', 'example xy', 'exceptions 346', 'field set random', 'groups all', 'groups best', 'groups count', 'groups pots', 'groups setup', 'groups sparsest', 'match days split', 'max pair change', 'maximal count', 'maximal infeasible', 'maximal valid', 'maximal vms', 'named 2025/26 uecl', 'next uecl', 'orientation uecl', 'p(5,8)', 'p(5,8) words', 'p(5,9)', 'pairings 2pp', 'pot balance', 'random baseline', 'random baseline (3.3)', 'synthetic fields with draws', 'table 1 no ten', 'table 1 uecl draws', 'table 1 uecl floor', 'table full draws', 'table full takeaway', 'table full takeaway (dense)', 'table real (main): uecl-24-25', 'table real (main): uecl-25-26', 'table real (main): uecl-26-27', 'table real: ucl-24-25', 'table real: ucl-25-26', 'table real: ucl-26-27', 'table real: uecl-24-25', 'table real: uecl-25-26', 'table real: uecl-26-27', 'table real: uel-24-25', 'table real: uel-25-26', 'table real: uel-26-27', 'triangles per draw', 'uecl S', 'uecl all dense', 'uecl classes', 'uecl conclusion', 'uecl connection sets', 'uecl connection sets (footnote)', 'uecl count', 'uecl dense', 'uecl draws', 'uecl floor lead', 'uecl footnote', 'uecl format', 'uecl group', 'uecl home away', 'uecl involutions', 'uecl lead', 'uecl lead seats', 'uecl mantel', 'uecl no K23', 'uecl no circulant', 'uecl note', 'uecl note floor', 'uecl note rings', 'uecl note seats', 'uecl pots', 'uecl proof', 'uecl proof end', 'uecl prop', 'uecl real D', 'uecl real vs sim', 'uecl recommend condition', 'uecl recommend effect', 'uecl recommend eval', 'uecl residues', 'uecl rules obeyed', 'uecl seating', 'uecl simulator', 'uecl subgroup', 'uecl table D5', 'uecl table D6', 'uecl table caption', 'uecl table dense', 'uecl table floor', 'uecl table seats', 'uecl table takeaway', 'uecl table triangles', 'uecl two classes', 'universe 7s', 'universe appendix', 'universe row 1', 'universe row 2', 'universe row 3', 'universe row 4', 'universe row 5', 'universe row 6', 'universe row 7', 'universe sixes', 'universe totals']


def claim(label, text):
    if label in RETIRED:
        return
    claims.append((label, text, text in TEX))


def thou(x):
    """LaTeX thousands separator as used in the paper: 1{,}309."""
    s = f"{int(x):,}"
    return s.replace(",", "{,}")


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def rng(a, b, fmt="{:.0f}"):
    return f"{fmt.format(a)}--{fmt.format(b)}"


def pctile(x):
    """A share as a whole percentage; one decimal where rounding would print 100 for a share below 1."""
    return f"{100 * x:.1f}" if round(100 * x) == 100 and x < 1 else f"{round(100 * x)}"


def ordinal(s):
    """'91' -> '91st', '6' -> '6th', '99.8' -> '99.8th'."""
    if "." in s:
        return s + "th"
    k = int(s)
    return s + ("th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th"))


WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']


def _season(f):
    """'uecl-24-25' -> '2024/25'."""
    _, y1_, y2_ = f.split("-")
    return f"20{y1_}/{y2_}"


# ------------------------------------------------------------------ profiles (Table tab:profiles)
P = load("profiles.json")
claim("admissible profiles", f"{len(P)} admissible profiles")


def _profile_tex(fl_):
    """A field's association sizes in partition notation, as printed in the paper: 6\\,5\\,4^2\\,3\\,2^3\\,1^8."""
    cnt_ = Counter(fl_.assoc_sizes().values())
    return "\\,".join(f"{a_}" if b_ == 1 else f"{a_}^{b_}" for a_, b_ in sorted(cnt_.items(), reverse=True))


# Appendix C: the profiles of the three Champions League fields, all admissible (in the 187)
_ucl_fl = {f_: fields.load_real(f_)[0] for f_ in ("ucl-24-25", "ucl-25-26", "ucl-26-27")}
assert all(sorted(Counter(fl_.assoc_sizes().values()).items(), reverse=True)
           in [sorted(map(tuple, p_), reverse=True) for p_ in P] for fl_ in _ucl_fl.values())
claim("profiles UCL", f"${_profile_tex(_ucl_fl['ucl-24-25'])}$ in 2024/25, ${_profile_tex(_ucl_fl['ucl-25-26'])}$ in "
      f"2025/26 and ${_profile_tex(_ucl_fl['ucl-26-27'])}$ in 2026/27")
# Sec. 2.2: the 2025/26 profile in words, its largest association named
_s25 = _ucl_fl["ucl-25-26"].assoc_sizes()
_c25 = sorted(Counter(_s25.values()).items(), reverse=True)
_big = max(_s25, key=_s25.get)
assert _c25[0][1] == 1 and _c25[-1][0] == 1 and [a_ for a_, _ in _c25] == [6, 5, 4, 3, 2, 1]
claim("profile 2025/26", f"with {WORDS[_c25[0][1]]} association of {WORDS[_c25[0][0]]} clubs "
      f"({_ucl_fl['ucl-25-26'].assoc_names[_big]}), "
      + ", ".join(f"{WORDS[b_]} of {WORDS[a_]}" for a_, b_ in _c25[1:-1][:-1])
      + f", {WORDS[_c25[-2][1]]} of {WORDS[_c25[-2][0]]} and {WORDS[_c25[-1][1]]} single clubs, has profile "
      f"${_profile_tex(_ucl_fl['ucl-25-26'])}$")
bmax, bmin = defaultdict(int), defaultdict(lambda: 99)
for p in P:
    d = dict(map(tuple, p))
    for a in range(1, 8):
        bmax[a] = max(bmax[a], d.get(a, 0))
        bmin[a] = min(bmin[a], d.get(a, 0))
claim("single-club max", f"up to {bmax[1]} associations have a single club")
na = [sum(b for _, b in p) for p in P]
claim("number of associations", f"ranges from {min(na)} to {max(na)}")
amax = [max(a for a, _ in p) for p in P]
claim("largest association range", f"between {['', 'one', 'two', 'three', 'four'][min(amax)]} and "
      f"{['', '', '', '', '', 'five', 'six', 'seven'][max(amax)]} clubs")

# ------------------------------------------------------------------ real draws (Table tab:real)
names = {"ucl": "UCL", "uel": "UEL", "uecl": "UECL"}
R = load("analysis/real_draws.json")
# the Conference League's simulated columns come from uecl.py draws (500 draws per field, UEFA's procedure); the
# UCL/UEL ones from the 20,000-draw runs (real_draws.py). Both percentiles are the share with no larger N_{5,7}.
UW = load("uecl/draws.json")
# the four- and five-team counts of Table 1 (empirical.py counts): N_{4,5}, N_{4,6}, N_{5,8}, N_{5,9}; N_{5,7} is
# real_draws.json's n5_dense. Recomputed here from the draws themselves.
EC = {r_["draw"]: r_ for r_ in load("empirical/counts.json")["rows"]}
assert list(EC) == [r_["draw"] for r_ in R]
for r in R:
    ec = EC[r["draw"]]
    _a = clusters.adjacency(36, fields.load_real(r["draw"])[1])
    _e4, _e5 = clusters.internal_edges(_a, 4), clusters.internal_edges(_a, 5)
    assert (ec["n4_ge5"], ec["n4_eq6"]) == (int((_e4 >= 5).sum()), int((_e4 == 6).sum()))
    assert (ec["n5_ge7"], ec["n5_ge8"], ec["n5_eq9"], ec["n5_eq10"]) == tuple(int(x_) for x_ in (
        (_e5 >= 7).sum(), (_e5 >= 8).sum(), (_e5 == 9).sum(), (_e5 == 10).sum()))
    assert ec["n5_ge7"] == r["n5_dense"] and ec["n5_eq10"] == 0 and int(_e5.max()) == r["max5"]
    assert ec["n5_eq9"] <= ec["n5_ge8"] <= ec["n5_ge7"] and ec["n4_eq6"] <= ec["n4_ge5"]
    c, y1, y2 = r["draw"].split("-")
    row = (f"{names[c]} 20{y1}/{y2} & {r['triangles']} & {ec['n4_ge5']} & {ec['n4_eq6']} & {r['max5']} & "
           f"{r['n5_dense']} & {ec['n5_ge8']} & {ec['n5_eq9']} & {r['max6']} & {r['n6_dense']}")
    if "sim_n5_dense_mean" in r:
        row += f" & {r['sim_n5_dense_mean']:.1f} & {pctile(r['sim_pct_le'])}\\%"
    else:
        w_ = UW[f"{r['draw']}|uefa"]
        assert c == "uecl" and w_["real_N57"] == r["n5_dense"]
        row += f" & {w_['N57_mean']:.1f} & {pctile(w_['real_pct_le'])}\\%"
    claim(f"table real: {r['draw']}", row)
    # Table 1 in the main text (Sec. 3.3): the densest groups, the dense five-team groups and the simulated columns
    # (the dense six-team counts left Table 1 in the final polish, at most six columns; they stay in Table realfull,
    # Appendix F, above)
    _sim = ((r["sim_n5_dense_mean"], r["sim_pct_le"]) if "sim_n5_dense_mean" in r else
            (UW[f"{r['draw']}|uefa"]["N57_mean"], UW[f"{r['draw']}|uefa"]["real_pct_le"]))
    claim(f"table real (main): {r['draw']}", f"{names[c]} 20{y1}/{y2} & {r['max5']} & {r['max6']} & {r['n5_dense']} & "
          f"{_sim[0]:.0f} & {pctile(_sim[1])}\\%")
sims = [r for r in R if "sim_pct_le" in r]
claim("percentile range", f"between the {round(100 * min(r['sim_pct_le'] for r in sims))}th and "
      f"{round(100 * max(r['sim_pct_le'] for r in sims))}th percentiles")
# Sec. 3.3: of the Conference League draws only 2026/27 lies far above the UCL/UEL range (6th-88th); 2024/25 (22nd)
# lies inside it and 2025/26 (91st) within five points of its top
_upct = {r_["draw"]: UW[f"{r_['draw']}|uefa"]["real_pct_le"] for r_ in R if r_["draw"].startswith("uecl")}
_far = [f_ for f_, p_ in _upct.items() if p_ > 0.95]
assert _far == ["uecl-26-27"] and all(p_ <= max(r["sim_pct_le"] for r in sims) + 0.05
                                      for f_, p_ in _upct.items() if f_ not in _far)
# Sec. 3.3: "each Champions League draw contains hundreds of dense five-team groups" (the counts are in Table 1; the
# sentence quoting them, claim "UCL dense counts", was cut in the polish phase). n5_dense: >= 7 internal matches
assert [r["draw"][:3] for r in R[:3]] == ["ucl"] * 3 and all(200 <= r["n5_dense"] < 1000 for r in R[:3])
assert all(r_['max5'] >= 8 for r_ in R if not r_['draw'].startswith('uecl'))
claim("eight or nine in seven draws",
      f"in all {WORDS[len([r_ for r_ in R if not r_['draw'].startswith('uecl')])]} draws, "
      f"five teams share at least eight of their ten possible matches")
# Introduction: four clubs that all play each other (N_{4,6}) in the 2025/26 Champions League draw; Sec. 3.3: every
# real draw contains dense groups (max5 >= 7 and max6 >= 10, asserted below)
claim("each real draw", f"shows that each of the {WORDS[len([r_ for r_ in R if not r_['draw'].startswith('uecl')])]} real draws contains dense groups")
# the nine draws: every competition in every season of the 2024-27 cycle (Sec. 2.3, Related work, Tables 1 and 7)
_comps, _seasons = ("ucl", "uel", "uecl"), ("24-25", "25-26", "26-27")
assert sorted(r_["draw"] for r_ in R) == sorted(f"{c_}-{s_}" for c_ in _comps for s_ in _seasons)
claim("table 1 draws", f"The {WORDS[len([r_ for r_ in R if not r_['draw'].startswith('uecl')])]} real draws (UCL, UEL: Champions and Europa League)")
claim("table full draws", f"The {WORDS[len([r_ for r_ in R if not r_['draw'].startswith('uecl')])]} real draws in full")
# Table 1 caption: N_{5,9} counts exactly nine, as no real draw has a five-team group with all ten matches
assert all(EC[r_["draw"]]["n5_eq10"] == 0 for r_ in R) and max(r_["max5"] for r_ in R) == 9
claim("table 1 no ten", f"$N_{{4,6}}$ counts {WORDS[4]} teams that all play each other, and $N_{{5,9}}$ the five-team "
      f"groups with exactly {WORDS[max(r_['max5'] for r_ in R)]} (no real draw has one with all "
      f"{WORDS[math.comb(5, 2)]})")
# every real draw has a dense five-team group (more than t_5 = 6 internal matches) and a dense four-team group (more than
# t_4 = 4); every draw but the 2024/25 Conference League one has a dense six-team group (more than t_6 = 9): that draw's
# densest six-team group has exactly nine matches (D6 = 9, N_{6,10} = 0)
assert all(r["max5"] > 25 // 4 and r["n5_dense"] > 0 and EC[r["draw"]]["n4_ge5"] > 0 for r in R)
_no6 = [r["draw"] for r in R if r["max6"] <= 36 // 4]
assert _no6 == ["uecl-24-25"] and all((r["n6_dense"] > 0) == (r["max6"] > 36 // 4) for r in R)
assert next(r["max6"] for r in R if r["draw"] == "uecl-24-25") == 36 // 4
claim("table full takeaway (dense)", "Dense four- and five-team groups appear in every real draw, and the 2025/26 Champions League draw has the most five-team groups with eight or more matches")
for _f in [r_["draw"] for r_ in R if r_["draw"].startswith("uecl")]:   # six pots of six, six matches per team
    _fl, _e = fields.load_real(_f)
    assert _fl.n_pots == 6 and all(_fl.pot.count(q) == 6 for q in range(6)) and len(_e) == 36 * 6 // 2
# Limitations (scope): the floor theorem and the fixes assume the format of the six UCL and UEL draws; the UECL format
# is the one asserted above
_cu = [fields.load_real(r_["draw"]) for r_ in R if not r_["draw"].startswith("uecl")]
(_cu_fmt,) = {(fl_.n_pots, 2 * len(e_) // fl_.n) for fl_, e_ in _cu}       # (pots, matches per team), one format
assert len(_cu) == 6 and _cu_fmt == (4, 8)
# the scope sentence of the Limitations ("scope (limitations)") is claimed in the Conference League block below
# Introduction: the two formats
claim("intro formats", f"In UCL and UEL, each team plays {WORDS[_cu_fmt[1]]} matches, against {WORDS[_cu_fmt[1] // _cu_fmt[0]]} opponents from each of "
      f"{WORDS[_cu_fmt[0]]} seeding pots. In UECL, each plays {WORDS[2 * len(_e) // _fl.n]} matches, against one from each of {WORDS[_fl.n_pots]} pots")
# Appendix A, "The real draws": all three Conference League draws contain dense groups (asserted above: max5 >= 7 in every
# real draw; the sentence quoting their six matches per team, claim "uecl 3.1", was cut in the polish phase)

# ------------------------------------------------------------------ existence grid (Figure fig:existence)
ex = load("grid/existence.json")
by = defaultdict(dict)
for r in ex:
    by[(json.dumps(r["profile"]), r["placement"], r["pseed"])][r["question"]] = r["status"]
assert all(s in ("FEASIBLE", "INFEASIBLE") for q in by.values() for s in q.values()), "undecided instance"
tot, val, tri = Counter(), Counter(), Counter()
for (pr, _, _), q in by.items():
    a = max(x for x, _ in json.loads(pr))
    tot[a] += 1
    val[a] += q["valid"] == "FEASIBLE"
    tri[a] += q["trifree"] == "FEASIBLE"
# seven placements per profile: evenly spread, sorted ("top" in the data) and five random ones
assert len(by) == 7 * len(P) and Counter(k[1] for k in by) == {"spread": len(P), "top": len(P), "random": 5 * len(P)}
claim("grid valid", f"a valid draw exists for {thou(sum(val.values()))} fields. By the size of the largest association, "
      f"these are all fields with four clubs")
assert val[4] == tot[4]                                     # "all whose largest association has four clubs"
claim("grid valid by a", f"{val[5]} of {tot[5]} with five, {val[6]} of {tot[6]} with six and {val[7]} of {tot[7]} with seven")
claim("grid trifree", f"exists in {thou(sum(tri.values()))} of {thou(sum(val.values()))} cases")
exc = {a: val[a] - tri[a] for a in val if val[a] - tri[a]}
claim("grid exceptions", f"the {['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][sum(exc.values())]} exceptions all have a five-club")
assert set(exc) == {5}

# ------------------------------------------------------------------ Monte Carlo (typical, exposure, capped draw)
S = load("analysis/exposure_summary.json")
real = S["real"]
u = {f: real[f]["uefa"] for f in real}
# abstract and contributions: every simulated UEFA draw of the six UCL/UEL fields has a dense five-team group (the
# total, 120,000 draws, is no longer quoted: claim "simulated draws total" cut in the polish phase)
assert sum(u[f]["draws"] for f in u) == 120_000
assert all(u[f]["p_max5_ge"]["7"] == 1.0 for f in u)
# the same number of draws for every real field (Table 1, Sec. 3.1 and 3.2); real_draws.py reads the same files
(D_,) = {u[f]["draws"] for f in u}
assert all(abs(r["sim_n5_dense_mean"] - u[r["draw"]]["count57_mean"]) < 1e-9 for r in R if "sim_pct_le" in r)
assert all(u[f]["p_max6_ge"]["10"] == 1.0 for f in u)          # no draw without a dense six-team group either
claim("draws per field (typical)", f"{thou(D_)} draws per real field give none without a dense five-team group, and none "
      f"without a dense six-team group, in any of the {WORDS[len(u)]} fields")
claim("draws per field (table 1)", f"Simulated: mean of $N_{{5,7}}$ in {thou(D_)} draws of the field under UEFA's "
      f"procedure")
# Sec. 3.3 no longer repeats the 20,000 draws per field ("against UEFA's simulated draws of the same field"; claim
# "draws per field (3.1)" cut in the final polish): Sec. 2.3 and Table 1 quote it ("data phases", "table 1 simulated")
claim("percentile source (3.3)", "against UEFA's simulated draws of the same field")
# Table 1 in the main text: its caption; every UCL and UEL draw has over a hundred dense five-team groups
claim("table 1 simulated (main)", f"Simulated: mean number of dense five-team groups in {thou(D_)} draws of the field "
      f"under UEFA's procedure")
assert min(r_["n5_dense"] for r_ in R if not r_["draw"].startswith("uecl")) > 100
claim("table 1 over a hundred", "over a hundred in every Champions and Europa League draw")
# the expected counts per field (251-262 UCL, 223-225 UEL) are in Table 1's simulated column, not in the prose (claim
# "count UCL" cut in the polish phase)
ucl = [u[f]["count57_mean"] for f in u if f.startswith("ucl")]
uel = [u[f]["count57_mean"] for f in u if f.startswith("uel")]
assert min(ucl) > max(uel)
# abstract and Sec. 7: "the hundreds of dense groups in a typical draw" (the mean over 20,000 draws of each UCL and UEL
# field, 223-262) fall to none under either fix (the capped draws, asserted below; the designs have D5 = 6)
assert min(ucl + uel) >= 200
claim("p(5,8)", f"occur in at least {pct(min(u[f]['p_max5_ge']['8'] for f in u))}\\% of draws")       # Appendix F
p9 = [u[f]["p_max5_ge"]["9"] for f in u]
claim("p(5,9)", f"five with at least nine in {rng(100 * min(p9), 100 * max(p9))}\\%")                   # Appendix F
# Sec. 3.3, the same two shares in words: "almost every draw" (at least 99%) and "between a third and a half"
assert min(u[f]["p_max5_ge"]["8"] for f in u) > 0.99 and 1 / 3 <= min(p9) and max(p9) <= 1 / 2
claim("p(5,8) words", "almost every draw has five teams with at least eight of their ten matches")
claim("triangles per draw", f"about {round(np.mean([u[f]['tri_mean'] for f in u]), -1):.0f} triangles per draw")
# why draws have dense groups (checks.py random_baseline): schedules that obey only the pot rule, each pot and each pair
# of pots wired uniformly at random (configuration model with rejection), no country rules
rb = load("checks/random_baseline.json")
assert rb["sampler"] == "pot rule only, configuration model with rejection per pot and pot pair"
assert rb["share_d5_ge7"] == 1.0 and rb["n57_min"] > 0           # "a dense group in all ... samples"
claim("random baseline", f"Wiring each pot and each pair of pots at random under the pot rule alone gives "
      f"{rb['tri_mean']:.0f} triangles and {rb['n57_mean']:.0f} dense five-team groups on average, and a dense "
      f"group in all {thou(rb['graphs'])} samples")
assert abs(rb["tri_mean"] - np.mean([u[f]["tri_mean"] for f in u])) < 5   # about what UEFA's procedure gives ...
assert all(abs(rb["n57_mean"] / u[f]["count57_mean"] - 1) < 0.2 for f in u)  # ... within 20% in every real field
# Sec. 3.3 (the full sentence above is in Appendix F)
claim("random baseline (3.3)", f"random wiring gives "
      f"{rb['tri_mean']:.0f}")
prof = [r for r in S["profiles"] if not r.get("no_draws")]
# the synthetic exposure fields: two random pot placements (random0, random1) of every admissible profile
_tag = re.compile(r"prof-(.+)-(random\d)-uefa-cap2-s0")
_runs = {(m_.group(1), m_.group(2)) for m_ in map(_tag.fullmatch, (r["tag"] for r in S["profiles"]))}
_profs = {tuple(sorted((tuple(map(int, x.split("x"))) for x in pr.split("_")), reverse=True)) for pr, _ in _runs}
assert len(_runs) == len(S["profiles"]) == 2 * len(P) and {pl for _, pl in _runs} == {"random0", "random1"}
assert _profs == {tuple(sorted(map(tuple, p_), reverse=True)) for p_ in P}
# the random set (Sec. 2.4, "field sets"): its drawable fields are those with valid draws; UEFA's procedure with an
# exact completion check never fails on them
assert all(r_["failed"] == 0 for r_ in prof) and len(S["profiles"]) - len(prof) == sum(1 for r_ in S["profiles"]
                                                                                    if r_.get("no_draws"))
claim("synthetic fields with draws", f"Over the {len(prof)} drawable fields of the random set")
byA = defaultdict(list)
for r in prof:
    byA[r["amax"]].append(r["count57_mean"])
claim("count by amax", f"{np.mean(byA[4]):.0f} for $a_{{\\max}}=4$, {np.mean(byA[5]):.0f} for 5 and {np.mean(byA[6]):.0f} for 6")
dev = max(abs(real[f]["heuristic"]["count57_mean"] / u[f]["count57_mean"] - 1) for f in real)
assert dev < 0.02, dev
# Sec. 2.3, the simulator's simplifications (core/uefa.py docstring): the robustness check, stated once (the repeats in
# Sec. 3.2 and 3.4, claims "heuristic within" and "heuristic within (team)", were cut in the polish phase)
claim("heuristic within (2.1)", f"gives the same dense-group counts to within {math.ceil(100 * dev)}\\%")
# exposure (the expected number of (5,7)-clusters containing a team) by association size. The section and its figure
# were cut in iter8 (make_figures.fig_exposure still draws the figure, which the paper no longer includes); Sec. 3.2
# keeps one sentence ("exposure scale"). The other exposure numbers are no longer quoted; the assertions still check
# them.
c = u["ucl-25-26"]
assert c["by_size"]["6"]["mean"] > c["by_size"]["1"]["mean"]       # an English club (six) in more than a one-club one
pots = [g["mean"] for g in c["by_pot"].values()]
# the pot means (35.8-37.1) are no longer quoted (cut in iter6); they still differ less than the association sizes'
assert max(pots) - min(pots) < c["by_size"]["6"]["mean"] - c["by_size"]["1"]["mean"]
w = c["by_size_within_pot"]
assert w["1"] < 0 < w["6"] and c["corr_size_within_pot"] > 0.5     # within pots: below / above the pot mean
per_team = 5 * c["count57_mean"] / 36                     # each (5,7)-cluster contains five teams
assert all(w[str(a)] < w[str(a + 1)] for a in range(1, 6))   # monotone ("rises steadily"), so the ends span the range
claim("exposure scale", f"The two ends differ by about {w['6'] - w['1']:.1f} groups, about "
      f"{100 * (w['6'] - w['1']) / per_team:.0f}\\% of the average of about {per_team:.0f} such groups per team")
assert max(c["by_size_within_pot_se"].values()) < 0.1    # orange 95% intervals in the figure are small
vis = [a for a in sorted(S["profiles_pooled_within_pot"]) if 1.96 * max(S["profiles_pooled_within_pot"][a]["se"], c["by_size_within_pot_se"][a]) > 0.09]
assert vis == ["3", "6"], vis                             # fig_exposure: intervals visible beyond the markers only there
pooled = S["profiles_pooled_within_pot"]                   # the pooled values are no longer quoted (cut in iter5)
assert sorted(pooled) == [str(a) for a in range(1, 7)]
assert all(pooled[str(a)]["mean_resid"] < pooled[str(a + 1)]["mean_resid"] for a in range(1, 6))  # "the same rise"
assert max(v["se"] for v in pooled.values()) < 0.08
# the correlation is positive in the other Champions and Europa League fields too: all six simulated real fields
assert set(real) == {f"{c_}-{y_}" for c_ in ("ucl", "uel") for y_ in ("24-25", "25-26", "26-27")}
assert all(real[f]["uefa"]["corr_size_within_pot"] > 0 for f in real)
tf = {f: real[f]["uefa-trifree"] for f in real}
claim("capped draws", f"{thou(tf['ucl-24-25']['draws'])} draws per real field, none failed")
assert len({t["draws"] for t in tf.values()}) == 1                    # the same number for each of the six fields
assert all(t["failed"] == 0 and t["p_max5_ge"]["7"] == 0 and t["p_max5_ge"]["6"] == 1 for t in tf.values())
assert all(t["p_max6_ge"]["9"] == 1 and t["p_max6_ge"]["10"] == 0 for t in tf.values())   # every capped draw: D6 = 9
(cd5,), (cd6,) = ({max(int(k) for k, v in t[key].items() if v == 1) for t in tf.values()}
                  for key in ("p_max5_ge", "p_max6_ge"))         # one value each over all six fields
# every capped draw has D5 = cd5 and D6 = cd6 (the sentence was cut in iter8; Table 5 quotes both, "compare D5/D6")
assert (cd5, cd6) == (6, 9)
dist = {f: real[f]["distortion_trifree_vs_uefa"] for f in real}
tvm = [d["team_tv_mean"] for d in dist.values()]                         # all six fields (1.1-1.7%; no longer quoted)
uclt = [dist[f]["team_tv_mean"] for f in dist if f.startswith("ucl")]   # 1.5-1.7%: Sec. 3.6 and Table 5
_tvmax = max(dist[f]["team_tv_max"] for f in dist if f.startswith("ucl"))
assert _tvmax == max(d["team_tv_max"] for d in dist.values())          # the largest team shift is a UCL one
claim("TV mean", f"averages {rng(100 * min(uclt), 100 * max(uclt), '{:.1f}')}\\% in the Champions League (at most "
      f"{100 * _tvmax:.1f}\\%)")
claim("TV (6.1)", f"In the Champions League, {rng(100 * min(uclt), 100 * max(uclt), '{:.1f}')}\\% of a club's "
      f"opponent probability moves")                           # Sec. 6.1; the full sentence is in Appendix D
fmax = max(dist, key=lambda f: dist[f]["max_abs"])
c_, y1, y2 = fmax.split("-")
# the pairing that moves most (analyze_exposure.py: max_pair, max_pair_p = its probability without and with the cap)
mp_, (mp0, mp1) = dist[fmax]["max_pair"], dist[fmax]["max_pair_p"]
assert abs(abs(mp1 - mp0) - dist[fmax]["max_abs"]) < 1e-12
_fm, _ = fields.load_real(fmax)
_mv = [list(_fm.names).index(t_) for t_ in mp_]
_mpot, _msz = {_fm.pot[v_] for v_ in _mv}, {_fm.assoc_sizes()[_fm.assoc[v_]] for v_ in _mv}
assert len(_mpot) == 1 and len(_msz) == 1 and _fm.assoc[_mv[0]] != _fm.assoc[_mv[1]]   # same pot, same size class
(_mpv,), (_msv,) = _mpot, _msz
claim("max pair change", f"at most {100 * dist[fmax]['max_abs']:.1f} percentage points ({mp_[0]} against {mp_[1]}, "
      f"two pot-{_mpv + 1} clubs from {WORDS[_msv]}-club associations, {pct(mp0)}\\% to {pct(mp1)}\\%, "
      f"{names[c_]} 20{y1}/{y2})")                                                    # Appendix D
# Sec. 6.1 (rounded) and Sec. 7
claim("max pair (6.1)", f"The largest shift is for {mp_[0]} and {mp_[1]} in the 20{y1}/{y2} "
      f"{ {'ucl': 'Champions League', 'uel': 'Europa League'}[c_]}, two pot-{_mpv + 1} clubs from {WORDS[_msv]}-club "
      f"associations: their chance of meeting falls from {100 * mp0:.0f}\\% to {100 * mp1:.0f}\\%")
# (the Introduction no longer quotes the largest pairing change: claim "max pair change (intro)" cut in the polish
# phase; Sec. 6.1 and Table 5 quote it)
# the share of the pairings that can occur (drawn at least once by either procedure) whose probability moves by more
# than 2 percentage points (analyze_exposure.py, share_pairs_gt2pp; 20,000 UEFA draws against 5,000 capped draws)
_sh = {f: dist[f]["share_pairs_gt2pp"] for f in dist}
_shu, _she = ([_sh[f] for f in dist if f.startswith(c_)] for c_ in ("ucl", "uel"))
assert all(dist[f]["pairs_possible"] > 500 for f in dist) and max(_she) < min(_shu)
claim("pairings 2pp", f"In the Champions League {rng(100 * min(_shu), 100 * max(_shu))}\\% of the pairings that can "
      f"occur move by more than 2 percentage points, against at most {100 * max(_she):.1f}\\% in the Europa League")
assert dist[fmax]["max_abs_z"] > 10          # far beyond its own sampling noise (12 standard errors; no longer quoted)
noise = [d["team_tv_noise"] for d in dist.values()]
assert round(100 * min(noise), 1) == round(100 * max(noise), 1)
claim("tv noise", f"against about {100 * min(noise):.1f}\\% between two samples of the same procedure")
# "in the Europa League it is within that noise"
assert all(dist[f]["team_tv_mean"] <= dist[f]["team_tv_noise"] * 1.05 for f in dist if f.startswith("uel"))
assert min(uclt) > 1.05 * max(noise)                     # ... while the Champions League shifts exceed it
# the largest pairing changes of the other two UCL seasons (4.7 and 6.9 pp; no longer quoted since iter10)
oth = sorted(dist[f]["max_abs"] for f in dist if f.startswith("ucl") and f != fmax)
assert len(oth) == 2 and max(oth) < dist[fmax]["max_abs"]
hv = [real[f]["distortion_heuristic_vs_uefa"]["team_tv_mean"] for f in real]
# UEFA's procedure against the heuristic sampler: also of the order of the noise (0.7-1.0%; no longer quoted)
assert max(hv) <= 1.05 * min(noise)

# ------------------------------------------------------------------ implications
m = load("implications/mechanism.json")
c5, c6 = np.array(m["curves"]["5"]), np.array(m["curves"]["6"])
claim("median elo", f"($\\approx{round(m['median_elo'] / 5) * 5:.0f}$)")
claim("model (a) cut-off", f"advance at {m['threshold']:.1f} points, the mean 24th-best total")    # model table
x_ex = next(r["max5"] for r in R if r["draw"] == "ucl-25-26")   # the 2025/26 example group (9 internal matches)
claim("draw rate (a)", f"{100 * (1 - DECISIVE_A):.0f}\\%, none (neutral venue)")            # model table, row (a)
# row (b): the module constants of implications.py that g2.json was run with (the sensitivity grid's base setting,
# asserted against g2.json below)
claim("draw rate (b)", f"{100 * DRAW_PROB:.0f}\\%, {HFA_ELO:.0f} Elo points")
ob = load("implications/observed_rates.json")              # implications.py observed: the completed league phases
oa, oc = ob["all"], ob["by_competition"]["ucl"]
nph = len(ob["phases"])
# the six completed phases (implications.OBSERVED): the five of the outcome test (COMPLETED, with club coefficients)
# and the 2024/25 Conference League, which has results but no coefficients
assert oa["phases"] == sorted(ob["phases"]) == OBSERVED and set(COMPLETED) < set(OBSERVED)
assert oc["matches"] == 2 * 144 and oa["matches"] == 4 * 144 + 2 * 108
claim("observed draws", f"In the {WORDS[nph]} completed league phases {pct(oa['draw_rate'])}\\% of {oa['matches']} "
      f"matches were drawn ({pct(oc['draw_rate'])}\\% of {oc['matches']} in the Champions League)")
claim("observed home", f"Home teams took {pct(oa['home_expected_score'])}\\% of the points (a win counting one, a draw "
      f"one half), a home advantage of about {oa['implied_hfa_elo']:.0f} Elo points")
mcd = ob["model_c"]["mean_draw_prob"]                       # model (c) on the 144 matches of the real 2025/26 draw
assert ob["model_c"]["draw"] == "ucl-25-26" and ob["model_c"]["matches"] == 144
assert abs((1 - DECISIVE_A) - oc["draw_rate"]) < 2 * oc["draw_rate_se"]     # model (a) matches the UCL rate
assert abs(mcd - oa["draw_rate"]) < 2 * oa["draw_rate_se"]                    # model (c) matches the pooled rate
assert DRAW_PROB > oa["draw_rate"] + 2 * oa["draw_rate_se"]                   # model (b)'s 25% is high
claim("model c draw rate", f"(c) team level & Sections~\\ref{{sec:whopays}},~\\ref{{sec:evaluation}} & "
      f"{100 * mcd:.0f}\\%, none &")                                       # model table, row (c)
_ven = {v_ for f_, x_ in ob["home_away_per_team"].items() if not f_.startswith("uecl") for v_ in map(tuple, x_)}
assert len(_ven) == 1 and sum(next(iter(_ven))) == 8 and "ucl-25-26" in ob["home_away_per_team"]  # 2025/26 included
claim("model c venue", f"no home advantage (every team still plays {WORDS[next(iter(_ven))[0]]} home and "
      f"{WORDS[next(iter(_ven))[1]]} away matches)")                 # every completed UCL and UEL phase
claim("draw rates (limitations)", f"We only check their draw rates against the {WORDS[nph]} completed league phases")
claim("draw rates (box)", f"Models (a) and (c) match the observed draw rates of the Champions League and of the "
      f"{WORDS[nph]} completed league phases pooled")
# Sec. 2.3, the data: the nine draws, the six played league phases (five of them used), 20,000 simulated draws per UCL
# and UEL field
claim("data draws", f"We study the {WORDS[len([r_ for r_ in R if not r_['draw'].startswith('uecl')])]} Champions and Europa League draws of 2024/25, 2025/26 and 2026/27")
# the played phases are exactly the draws of 2024/25 and 2025/26 in our data, every match with a result; the 2026/27
# draws have none. The observed rates use all of them (implications.OBSERVED); the outcome test (implications.COMPLETED,
# cases) uses all but the 2024/25 Conference League, which has no club coefficients (data/coefficients/dataset_coefs.json)
_played = []
for r_ in R:
    _ed = json.loads((ROOT / "data" / "draws" / f"{r_['draw']}.json").read_text())["edges"]
    _sc = [e_.get("homeGoals") is not None and e_.get("awayGoals") is not None for e_ in _ed]
    assert all(_sc) or not any(_sc)                                  # a phase is either complete or not started
    if all(_sc):
        _played.append(r_["draw"])
assert sorted(_played) == sorted(r_["draw"] for r_ in R if r_["draw"].endswith(("24-25", "25-26")))
_coefs = json.loads((ROOT / "data" / "coefficients" / "dataset_coefs.json").read_text())
assert sorted(ob["phases"]) == sorted(_played)                       # the draw-rate check uses every played phase
_unused = sorted(set(_played) - set(COMPLETED))                      # ... the outcome test all but one
assert set(COMPLETED) < set(_played) and _unused == ["uecl-24-25"] and "uecl-24-25" not in _coefs
assert all(f_ in _coefs for f_ in COMPLETED)
# UEFA's club coefficient (5-year club ranking, kassiesa.net method5): the larger of the club's own points over five
# seasons and 20% of its association's points. A rule of UEFA's, not computed here; quoted in Sec. 2.3
COEF_YEARS, COEF_ASSOC_SHARE = 5, 0.20
claim("data simulations", f"We simulate each real Champions and Europa League field {thou(D_)} times under it "
      f"and play simulated seasons with ClubElo ratings")
assert c5[10, 0] == math.comb(5, 2) and c6[15, 0] == math.comb(6, 2)       # m = all pairs
# Sec. 4.1, rounded to whole percentages as the decision needs (17.1% and 10.6%: the caption of Figure 3, claim
# "penalty baselines", and its panels)
claim("mechanism k=5", f"all five reach the top 24 in about {100 * c5[0, 1]:.0f}\\% of simulated seasons; when all "
      f"{WORDS[math.comb(5, 2)]} pairs meet, in about {100 * c5[10, 1]:.0f}\\%")
# Figure 3's takeaway: the average fall per internal match (0.65 percentage points) as "about two-thirds of a point"
_slope = 100 * (c5[0, 1] - c5[10, 1]) / 10
assert 0.6 <= _slope <= 0.7
claim("per match", "lowers their joint chance, on average, by about two-thirds of a percentage point (model (a))")
# ... and its shaded band: the densest five-team groups of the six real UCL and UEL draws (make_figures.fig_penalty)
_band5 = sorted({r_["max5"] for r_ in R if not r_["draw"].startswith("uecl")})
assert _band5 == [8, 9]
# the takeaway no longer names the band ("where UEFA's real draws reach eight or nine", claim "penalty band", cut in the
# final polish): the fixes' line for five teams, t_5 = 6, lies below the densest group of every real draw, all nine;
# for six teams, t_6 = 9 lies below the densest six-team group of the six UCL and UEL draws the figure shades (the
# 2024/25 Conference League draw has D6 = 9, at the line)
assert 25 // 4 < min(r_["max5"] for r_ in R)
assert 36 // 4 < min(r_["max6"] for r_ in R if not r_["draw"].startswith("uecl"))
claim("penalty floor", f"the template and the baseline stop the slide at {WORDS[25 // 4]} matches, below the densest group of every real "
      f"draw")
claim("penalty line", f"the most a sparse design allows ({WORDS[25 // 4]} matches for five teams, {WORDS[36 // 4]} for six)")
# six teams: 12.1% -> 5.2% at m = 15 (57% relative; the numbers left the prose in the polish phase, the figure shows them)
assert c6[15, 1] < c6[0, 1] / 2
claim("mechanism k=6", f"For six teams the chance more than halves")
assert math.comb(6, 2) == 15
# the chance that at least k-1 advance "falls far less" (8% for five teams and 17% for six at full density; claim "km1"
# cut in the polish phase): asserted below ("orange falls less") and shown by the figure's orange curves
assert 1 - c5[10, 2] / c5[0, 2] < 0.1 and 1 - c6[15, 2] / c6[0, 2] < 0.2
assert c5[6, 0] == 6 and c5[9, 0] == 9 and c5[6, 1] > c5[9, 1]
claim("penalty baselines", f"relative to the value with none ({pct(c5[0, 1])}\\% for all five, "
      f"{pct(c6[0, 1])}\\% for all six)")                 # also on the panels (make_figures.fig_penalty)
# binomial standard error of every plotted probability (20,000 seasons per point)
claim("penalty sims", f"{thou(m['sims'])} simulated seasons per point")                 # Figure 3 caption
assert c5[10, 2] / c5[0, 2] > c5[10, 1] / c5[0, 1] and c6[15, 2] / c6[0, 2] > c6[15, 1] / c6[0, 1]  # orange falls less
# model (a): moving a group from nine internal matches to the floor of six raises its joint probability (10.8% to
# 12.5%; claim "floor vs nine" cut in the polish phase, as Table 2's fixes'-density row makes the same point)
assert c5[6, 1] > c5[9, 1]
# zero-sum invariants (checks.py zerosum): every draw has the same total and the same variance of internal matches
# over all five-team groups, and every season exactly C(24,5) groups lie entirely in the top 24
zs = load("checks/zerosum.json")
th = zs["theory"]
assert th["matches"] == 36 * 8 // 2 and th["groups"] == math.comb(36, 5) and th["top_groups"] == math.comb(24, 5)
assert th["sum"] == th["matches"] * math.comb(34, 3) and abs(th["mean"] - 144 * math.comb(34, 3) / math.comb(36, 5)) < 1e-12
_zsets = [zs["real_summary"]] + list(zs["simulated"].values())
assert all(z_["sum_equal"] and z_["sum_sq_equal"] for z_ in _zsets)     # exact, so mean and variance are equal too
assert zs["real_summary"]["draws"] == 6 and [zs["simulated"][r_]["draws"] for r_ in zs["simulated"]] == [1000, 1000]
assert all(abs(v - th["top"]) < 1e-9 for z_ in zs["simulated"].values() for v in z_["p24_sum"])   # 24 advance
assert zs["real"]["ucl-25-26"]["max"] == x_ex and zs["simulated"]["team_effects_capped"]["max"] == [6, 6]
claim("zero-sum mean", f"every draw has {th['matches']} matches, so the $\\binom{{36}}{{5}}$ five-team groups have "
      f"{th['mean']:.2f} internal matches on average whatever the draw")
claim("zero-sum variance", "Even the variance of the number of internal matches across five-team groups is the same, because in an 8-regular graph the number of pairs of "
      "matches that share a team is fixed")                         # Sec. 4.1, footnote (sum_sq_equal, asserted above)
# the number of pairs of matches that share a team: sum over teams of C(8, 2), the same for every 8-regular graph
assert th["matches"] * 2 == 36 * 8
claim("zero-sum top24", f"In every season exactly $\\binom{{{th['top']}}}{{5}}$ of them finish entirely in the top "
      f"{th['top']}, an average joint probability of {100 * th['top_share']:.1f}\\%")
# Sec. 2.1, Format: UEFA's access to the knockout phase after the league phase (all three competitions): places 1-8 to
# the round of 16, 9-24 to a play-off whose winners take the other eight places, 25-36 out. The cut-off of the top 24
# is the one every model and the zero-sum invariant use.
_direct, _ko = 8, 24
assert (_ko - _direct) // 2 == _direct and _ko == th["top"] and _fl.n == 2 * th["matches"] // 8   # 36 teams
# Introduction (moved there from Sec. 2.1 in the additions round): the split of the table after the league phase
claim("top 24 format", f"The top {WORDS[_direct]} teams go straight to the round of {2 * _direct}, places {WORDS[_direct + 1]} to {_ko} play off for the "
      f"other {WORDS[_direct]} places, and the rest are out")
# (the restatement "Reaching the top 24 is thus what keeps a team in the competition", claim "top 24 outcome (2.1)",
# was cut in polish iteration 2: the Introduction's first sentence says it in words; the asserts above still hold)
# Sec. 2.1, rule (R1): 8-regular with 144 matches
claim("format 144", f"so every team has {WORDS[8]} opponents and a draw has {th['matches']} matches")
# Introduction and Sec. 2.1: the country cap of two, today's rule (R3): the rule checker's default, which the real
# draws pass (Sec. 2.1, every real draw obeys (R1)-(R3); tests/test_core.py)
import inspect  # noqa: E402
_cap_today = inspect.signature(rules.violations).parameters["cap"].default
assert _cap_today == 2 and all(rules.violations(*fields.load_real(f_), cap=_cap_today) == []
                               for f_ in ("ucl-24-25", "ucl-25-26", "ucl-26-27"))
claim("intro country cap", f"no team meets more than {WORDS[_cap_today]} teams of one country")
# Introduction: the format the league phase replaced (UEFA's group stage up to 2023/24, not in the data: stated
# constants). Eight groups of four, a double round robin in each: six matches per team, 32 teams.
_old_groups, _old_size = 8, 4
assert _old_groups * _old_size == 32 and 2 * (_old_size - 1) == 6
g = load("implications/g2.json")
G2, G3 = g["clusters"]["G2"], g["clusters"]["G3"]
se2 = math.sqrt(G2["joint_top24"] * (1 - G2["joint_top24"]) / g["sims"])      # binomial Monte Carlo error
# Table tab:g2. 95% bootstrap intervals of the two member-matched reductions, resampling seasons and controls together
# (implications.py g2_boot: the same seasons, seed and controls as g2.json, whose point estimates it reproduces; it
# also redraws g2's coarse controls and records their internal matches)
bt = load("implications/g2_boot.json")
assert bt["sims"] == g["sims"] and bt["seed"] == g["seed"] and bt["group"] == G2["teams"] and bt["B"] >= 1000
for k_, key_ in (("sparse", "matched"), ("c56", "matched56")):
    assert abs(bt[k_]["reduction"] - G2[f"{key_}_reduction"]) < 1e-12 and bt[k_]["n"] == G2[f"{key_}_n"]
    assert bt[k_]["internal"] == G2[f"{key_}_internal"] and bt[k_]["lo"] < bt[k_]["reduction"] < bt[k_]["hi"]
assert abs(bt["coarse"]["reduction"] - G2["relative_reduction"]) < 1e-12 and bt["coarse"]["n"] == G2["baseline_n"]
assert bt["coarse"]["tol"] == TOL_COARSE and bt["coarse"]["max_internal"] == 2 and bt["coarse"]["internal"][1] <= 2
assert G2["baseline_n"] == G2["matched_n"] == G2["matched56_n"]                 # "three sets of 200"
# the earlier interval from the group's Monte Carlo error alone (no longer quoted): resampling the controls as well
# hardly widens it (the controls' mean has a much smaller error than the group's own probability)
lo95, hi95 = (1 - (G2["joint_top24"] + z * se2) / G2["matched_mean"] for z in (1.96, -1.96))
assert abs((bt["sparse"]["hi"] - bt["sparse"]["lo"]) / (hi95 - lo95) - 1) < 0.15
# club names as printed in the paper (data/draws labels, accents in LaTeX)
_lab = {n_["id"]: n_["label"].replace("é", "\\'e")
        for n_ in json.loads((ROOT / "data" / "draws" / "ucl-25-26.json").read_text())["nodes"]}
_elo = elo_snapshot()
claim("g2 table caption", f"The {WORDS[G2['internal']]}-match group of 2025/26 ("
      + ", ".join(_lab[t_] for t_ in G2["teams"]) + f") against three sets of {G2['baseline_n']} five-team groups "
      f"of the same draw (model (b), {thou(g['sims'])} seasons). Monte Carlo standard error of the group's probability: "
      f"{100 * se2:.2f} percentage points")
claim("g2 row group", f"The {WORDS[G2['internal']]}-match group & {G2['internal']} & {pct(G2['joint_top24'], 2)}\\% "
      f"& --- & {G2['dependence_ratio']:.2f}\\\\")
# the coarse controls: total Elo within TOL_COARSE of the group's total (implications.g2), in Elo points
claim("g2 row coarse", f"Coarse: total Elo within {100 * TOL_COARSE:.0f}\\% "
      f"({round(TOL_COARSE * sum(_elo[t_] for t_ in G2['teams']))} points) & "
      f"{bt['coarse']['internal'][0]}--{bt['coarse']['internal'][1]} & {pct(G2['baseline_mean'], 2)}\\% & "
      f"{100 * G2['relative_reduction']:.0f}\\% & ---\\\\")
claim("g2 row close", f"Close: each member within {math.ceil(G2['matched_max_member_gap'])} Elo points & "
      f"{G2['matched_internal'][0]}--{G2['matched_internal'][1]} & {pct(G2['matched_mean'], 2)}\\% & "
      f"{100 * G2['matched_reduction']:.0f}\\% ({100 * bt['sparse']['lo']:.0f}--{100 * bt['sparse']['hi']:.0f}\\%) & "
      f"{G2['dependence_ratio_matched']:.2f}\\\\")
claim("g2 row c56", f"Close, at a sparse design's density (within {math.ceil(G2['matched56_max_member_gap'])} points) & "
      f"{G2['matched56_internal'][0]}--{G2['matched56_internal'][1]} & {pct(G2['matched56_mean'], 2)}\\% & "
      f"{100 * G2['matched56_reduction']:.0f}\\% ({100 * bt['c56']['lo']:.0f}--{100 * bt['c56']['hi']:.0f}\\%) & "
      f"{G2['dependence_ratio_matched56']:.2f}\\\\")
assert G3["internal"] == 8 and G3["teams"] == ["psv", "eintracht-frankfurt", "liverpool", "galatasaray",
                                                "atletico-madrid"]                # "An eight-match group" (caption)
claim("G3 caption", f"An {WORDS[G3['internal']]}-match group of the same draw ("
      + ", ".join(_lab[t_] for t_ in G3["teams"]) + f") loses {100 * G3['relative_reduction']:.0f}\\%, "
      f"{100 * G3['matched_reduction']:.0f}\\% and {100 * G3['matched56_reduction']:.0f}\\% against the coarse, close "
      f"sparse and sparse-density controls")
assert 0 < G3["matched56_reduction"] < G3["matched_reduction"] < G3["relative_reduction"]
# Table 2 caption: the last row's controls (five or six internal matches) are matched within a wider tolerance
assert G2["matched56_max_member_gap"] > G2["matched_max_member_gap"]
claim("g2 tolerance", f"The last row's controls are matched less tightly ({math.ceil(G2['matched56_max_member_gap'])} "
      f"against {math.ceil(G2['matched_max_member_gap'])} Elo points per member)")
# the two group models agree in direction (the Sec. 2.2 sentence quoting both was cut in iter6)
assert c5[9, 1] < c5[2, 1]
assert G2["matched_reduction"] > 0
assert G2["internal"] == 9
gs = load("implications/g2_sensitivity.json")                  # implications.py sensitivity: draw rate x home adv.
red = [r["matched_reduction"] for r in gs["rows"]]
dps, hfas = sorted({r["draw_prob"] for r in gs["rows"]}), sorted({r["hfa_elo"] for r in gs["rows"]})
assert len(gs["rows"]) == len(dps) * len(hfas) and gs["group"] == G2["teams"] and gs["matched_n"] == G2["matched_n"]
assert all(0.35 <= x <= 0.60 for x in red)
base = next(r for r in gs["rows"] if r["draw_prob"] == DRAW_PROB and r["hfa_elo"] == HFA_ELO)   # the g2.json setting
assert gs["seed"] == g["seed"] and abs(base["joint_top24"] - G2["joint_top24"]) < 3 * se2
assert bt["sparse"]["lo"] <= base["matched_reduction"] <= bt["sparse"]["hi"]   # inside the bootstrap interval
claim("model b vary", f"model (b)'s {100 * DRAW_PROB:.0f}\\% is high, and we vary it from {100 * dps[0]:.0f}\\% to "
      f"{100 * dps[-1]:.0f}\\% and home advantage from {hfas[0]:.0f} to {hfas[-1]:.0f} Elo points")
_comps = [oa, *ob["by_competition"].values()]                 # every observed rate and home advantage is in the grid
assert all(dps[0] - r_["draw_rate_se"] <= r_["draw_rate"] <= dps[-1] for r_ in _comps)
assert all(hfas[0] <= r_["implied_hfa_elo"] <= hfas[-1] for r_ in _comps)
claim("G2 sensitivity", f"With draw rates of {100 * dps[0]:.0f}--{100 * dps[-1]:.0f}\\% and home advantages of "
      f"{hfas[0]:.0f}--{hfas[-1]:.0f} Elo points the reduction against the close sparse controls stays between "
      f"{100 * min(red):.0f}\\% and {100 * max(red):.0f}\\%")
claim("G2 sensitivity (limitations)", f"the 2025/26 group's shortfall stays between {100 * min(red):.0f}\\% and "
      f"{100 * max(red):.0f}\\% across the draw rates and home advantages we varied")
# the same comparison at the observed pooled rates (implications.py observed_g2): same group, controls and seed
go = load("implications/g2_observed.json")
(gor,) = go["rows"]
assert go["group"] == G2["teams"] and go["matched_n"] == G2["matched_n"] and go["seed"] == g["seed"]
assert gor["draw_prob"] == oa["draw_rate"] and gor["hfa_elo"] == oa["implied_hfa_elo"]
assert min(red) <= gor["matched_reduction"] <= max(red)                      # inside the sensitivity range
assert bt["sparse"]["lo"] <= gor["matched_reduction"] <= bt["sparse"]["hi"]   # "inside the 95% interval"
claim("G2 observed", f"At the observed rates ({pct(oa['draw_rate'])}\\% draws, "
      f"{oa['implied_hfa_elo']:.0f} Elo points) the group's joint probability is {pct(gor['joint_top24'], 2)}\\% "
      f"against {pct(gor['matched_mean'], 2)}\\%, a {100 * gor['matched_reduction']:.0f}\\% reduction, inside the 95\\% "
      f"interval of")
claim("G3 reduction", f"loses {100 * G3['relative_reduction']:.0f}\\%")
assert G2["dependence_ratio"] < G2["dependence_ratio_matched56"] < G2["dependence_ratio_matched"]
# Sec. 4.2: the dependence ratio (joint probability over the product of the members' own probabilities) in words
claim("dependence (box)", f"all five advance together only {G2['dependence_ratio']:.2f} times as often as "
      f"independent results would predict, against {G2['dependence_ratio_matched']:.2f} for the close sparse "
      f"groups")
assert 0.4 <= G2["matched_reduction"] <= 0.6                  # "half that of closely matched sparse groups" (box)
# Sec. 4.2 (the group's 1.35% left the prose in the final polish; Figure 4 and Table 6 show it, claim "g2 row group")
claim("g2 half", f"In simulation, the five all reach the top 24 about half as often as the closest sparse groups (95\\% "
      f"interval for the shortfall: {100 * bt['sparse']['lo']:.0f}--{100 * bt['sparse']['hi']:.0f}\\%; at the observed draw "
      f"rate and home advantage, {100 * gor['matched_reduction']:.0f}\\%)")
# nine internal matches against five or six, the density both fixes still allow (implications.py g2, matched56_*)
b56 = G2["matched56_internal"]                                  # internal matches of the 200 controls: min, max
assert G3["matched56_internal"] == b56 and b56 == [cd5 - 1, cd5]   # up to D5 = 6, which every capped draw has
assert G2["matched_internal"][1] == 2 and G2["matched56_n"] == G2["matched_n"]
assert G2["matched56_reduction"] < G2["matched_reduction"] and G3["matched56_reduction"] < G3["matched_reduction"]
assert G2["matched56_reduction"] > 0 and bt["c56"]["lo"] > 0      # a reduction, even at the lower 95% bound
assert c5[6, 1] > c5[9, 1]                                       # model (a): moving nine to six helps (same sign)
assert 0.2 <= G2["matched56_reduction"] <= 0.3                   # "about a quarter"
claim("g2 quarter", f"they fall about a quarter short ({100 * bt['c56']['lo']:.0f}--{100 * bt['c56']['hi']:.0f}\\%)")
# Figure 4 (make_figures.fig_group): the caption's sample sizes and control sets
claim("group caption", f"(model (b), {thou(g['sims'])} simulated seasons of the real draw)")
claim("group caption controls", f"the {G2['matched_n']} five-team groups of the same draw closest to them member by "
      f"member with {G2['matched_internal'][0]}--{G2['matched_internal'][1]} and with "
      f"{G2['matched56_internal'][0]}--{G2['matched56_internal'][1]} internal matches")
# abstract and Introduction: the same group against the close sparse controls (0-2 internal matches: groups that rarely
# meet), in words: its joint probability is about half theirs (1.35% against 2.64%, Table 2; the abstract's and the
# Introduction's percentages, claims "G2 abstract" and "G2 intro", were cut in the polish phase)
assert G2["matched_internal"] == [0, 2]
assert 0.4 <= G2["joint_top24"] / G2["matched_mean"] <= 0.6
_ci = f"(95\\% interval for the shortfall: {100 * bt['sparse']['lo']:.0f}--{100 * bt['sparse']['hi']:.0f}\\%"
# the abstract gives the interval in a shorter form, and no longer the quarter (Sec. 1 and 4.2 do, claim "g2 quarter")
claim("G2 intro", f"all {WORDS[len(G2['teams'])]} clubs of the 2025/26 group reach the top 24 about half as often as "
      f"comparable groups that rarely meet (95\\% interval for the shortfall: {100 * bt['sparse']['lo']:.0f}--{100 * bt['sparse']['hi']:.0f}\\%)")
te = load("implications/team_effects.json")["summary"]
w = te["within_sd_by_pot"]
claim("team draws", f"we sampled {thou(te['draws'])} draws with the heuristic generator")
claim("team seasons", f"and played {thou(load('implications/team_effects.json')['seasons'])} seasons of each (model (c))")
claim("lottery by pot", f"{100 * w['2']:.1f}, {100 * w['3']:.1f} and {100 * w['4']:.1f} percentage points in pots 2, 3 and 4 ({100 * w['1']:.1f} in pot~1)")
# Sec. 4.3: the pot-3 value in words (10.3 percentage points; the full list is in Appendix D)
assert abs(w["3"] - 0.10) < 0.01 and w["3"] == max(w.values())
claim("lottery pot 3", "a pot-3 club's top-24 probability varies with a standard deviation of about ten percentage "
      "points")
# R^2 of the own-schedule regression, pooled over all 36 teams (98.7%), rounded to two digits in the prose
assert round(100 * te["share_own_schedule"]) == 99
claim("own schedule share", f"explain about {round(100 * te['share_own_schedule'])}\\% of this variation")
claim("cluster r2", f"explain {100 * te['cluster_r2_after_schedule']:.2f}\\% of the remaining variance")
claim("cluster per sd", f"under {math.ceil(10 * max(abs(v) for v in te['cluster_effect_pp_per_sd'].values())) / 10:.1f} percentage points per standard deviation")
claim("resid", f"The residual ({100 * te['resid_sd']:.1f} percentage points,")              # Appendix D
assert te["noise_sd"] < te["resid_sd"]                       # the residual exceeds the Monte Carlo noise
claim("noise", f"against Monte Carlo noise of {100 * te['noise_sd']:.2f}) is not explained by dense-group memberships")
claim("weak member", f"its expected points are {-te['weak_member_pots34']['exp_pts_diff']:.2f} lower and its top-24 probability {-100 * te['weak_member_pots34']['p24_diff']:.1f} percentage points lower")
claim("weak member teams", f"binned means over the {te['weak_member_pots34']['teams']} clubs of pots 3 and 4")
tcv = load("implications/team_curves.json")                 # Figure whopays (team_effects.py --curves), same run
assert tcv["source"] == "team_effects.npz" and tcv["draws"] == te["draws"]
assert tcv["teams"] == te["weak_member_pots34"]["teams"] and tcv["plotted"] == "exp_pts_lost"
cv = tcv["measures"][tcv["plotted"]]
assert cv["gap_bins"] == tcv["bins"] and cv["gap"] < 0.01    # "same curve": mean |orange - blue| < 1 pp over the bins
for _m in tcv["measures"].values():                          # role draws have harder schedules, on both measures
    assert _m["group_mean"]["top"]["x"] > _m["group_mean"]["bottom"]["x"]
_nt, _nb = ([b[k]["n"] for b in cv["bins"]] for k in ("top", "bottom"))
assert _nt[-1] > _nt[0] and _nb[-1] < _nb[0]                 # bottom panel: role draws sit at the hard end
om = load("implications/opp_matches.json")                 # team_effects.py --opponents: matches among opponents
oh, ou = om["runs"]["team_effects"], om["runs"]["team_effects_uefa"]   # the Sec. 3.4 run; UEFA's procedure
assert oh["draws"] == te["draws"] and ou["draws"] == load("implications/team_effects_uefa.json")["draws"]
assert oh["teams"] == ou["teams"] == te["weak_member_pots34"]["teams"]
assert abs(oh["p24_by_weak"] - te["weak_member_pots34"]["p24_diff"]) < 1e-12   # the same quarters as the 4.7 pp
for r_ in (oh, ou):
    assert 0 < r_["tri_by_oppelo"] < 0.05 * r_["mean"]["tri"]   # strong opponents hardly play each other more
    assert r_["weak_by_oppelo"] > 0 and r_["weak_share_by_oppelo"] > 0   # ... but the team is more often one of
    assert -0.01 < r_["p24_by_tri"] < 0                          # the two weakest; matches among opponents cost < 1 pp
for k_ in ("tri_by_oppelo", "weak_by_oppelo", "p24_by_tri"):    # UEFA's procedure: same sign, same order of magnitude
    assert np.sign(oh[k_]) == np.sign(ou[k_]) and 0.1 < ou[k_] / oh[k_] < 10
# the opp_matches quantities (matches among a team's opponents, the weakest-member role against schedule strength)
# are no longer quoted (cut in iter5 with the "weakest member pays" paragraph); the assertions above still check them
claim("whopays caption", f"binned means over the {tcv['teams']} clubs of pots 3 and 4 and {thou(tcv['draws'])} draws")
# the null under UEFA's procedure (team_effects_uefa: 1,000 draws), including the strong-heavy measure x57_sh
tuj = load("implications/team_effects_uefa.json")
teu = tuj["summary"]
assert set(teu["cluster_effect_pp_per_sd"]) == set(te["cluster_effect_pp_per_sd"]) and "x57_sh" in teu["cluster_effect_pp_per_sd"]
assert max(abs(v) for v in teu["cluster_effect_pp_per_sd"].values()) < 0.1       # "under 0.1 ... for every measure"
assert teu["cluster_r2_after_schedule"] < 0.005 and abs(teu["share_own_schedule"] - te["share_own_schedule"]) < 0.01
claim("cluster r2 uefa", f"Under UEFA's procedure ({thou(tuj['draws'])} draws) dense-group memberships explain "
      f"{100 * teu['cluster_r2_after_schedule']:.2f}\\%")
# pot composition of the dense five-team groups (team_effects.py --potmix): heuristic run (Sec. 3.4) and UEFA's
pm = load("implications/pot_mix.json")
ph_, pu_ = pm["runs"]["team_effects"], pm["runs"]["team_effects_uefa"]
assert ph_["draws"] == te["draws"] and pu_["draws"] == tuj["draws"]
for r_ in (ph_, pu_):
    assert max(r_["patterns"], key=r_["patterns"].get) == "2-1-1-1"            # the most frequent pattern
    assert abs(r_["top_ge3"] - pm["baseline"]["top_ge3"]) < 0.03                 # pot-balanced
    assert abs(r_["dense_per_draw"] / u["ucl-25-26"]["count57_mean"] - 1) < math.ceil(100 * dev) / 100   # cf. Sec. 3.2
assert abs(pu_["top_ge3"] - ph_["top_ge3"]) < 0.01                              # UEFA's procedure: within 1 point
assert abs(pu_["patterns"]["2-1-1-1"] - ph_["patterns"]["2-1-1-1"]) < 0.01      # ... for both quantities
assert abs(pm["baseline"]["top_ge3"] - sum(math.comb(18, k_) * math.comb(18, 5 - k_) for k_ in range(3, 6))
           / math.comb(36, 5)) < 1e-12
claim("pot mix 2111", f"{pct(ph_['patterns']['2-1-1-1'], 0)}\\% take two teams from one pot and one from each other pot")
# the same pattern for a random five-team group: pick the pot with two teams, then 2 of its 9 and 1 of 9 in each other
assert abs(pm["baseline"]["pattern_2111"] - 4 * math.comb(9, 2) * 9 ** 3 / math.comb(36, 5)) < 1e-12
claim("pot mix baseline", f"against {pct(pm['baseline']['pattern_2111'], 0)}\\% for a random five-team group")
assert abs(G2["relative_reduction"] - 2 / 3) < 0.03
cj = load("implications/cases.json")
cs = cj["rows"]
assert len(cs) == 10 and len({r["season"] for r in cs}) == 5 and {r["k"] for r in cs} == {5, 6}
short = [r for r in cs if r["actual_top24"] < r["baseline_mean"]]
assert all((r["delta_sigma"] < 0) == (r in short) for r in cs)
# one five- and one six-team group per completed season
assert sorted((r["season"], r["k"]) for r in cs) == sorted({(r["season"], k_) for r in cs for k_ in (5, 6)})
bal = [r for r in cs if r["kind"] == "balanced"]             # no longer quoted (cut in iter3), still checked
neg = sorted(r["delta_sigma"] for r in bal if r["delta_sigma"] < 0)
assert len(bal) == 4 and len(neg) == 3
pos = [r for r in bal if r["delta_sigma"] > 0]
assert len(pos) == 1 and pos[0]["season"] == "ucl-25-26" and pos[0]["k"] == 6
assert any("Bod" in t for t in pos[0]["cluster"])
nseason = len({r["season"] for r in cs})
assert sorted({r["season"] for r in cs}) == sorted(COMPLETED)        # the five phases with club coefficients
_pnull = sum(math.comb(len(cs), k_) for k_ in range(len(cs) + 1)
             if abs(k_ - len(cs) / 2) >= abs(len(short) - len(cs) / 2)) / 2 ** len(cs)
assert _pnull > 0.05                                          # "a null": a coin flip would do as well (sign test)
nbase = {r["baseline_n"] for r in cs}
assert len(nbase) == 1 and all(r["M"] > r["k"] ** 2 // 4 for r in cs)   # same controls count; dense groups (M > t_k)
# Sec. 3.3, "Real seasons" (moved from the Limitations in iter8): the null, "as chance would predict" (sign test above)
claim("seasons (null)", f"The {WORDS[nseason]} completed league phases with club coefficients cannot settle this. In each season we "
      f"compared the densest {WORDS[min(r['k'] for r in cs)]}- and {WORDS[max(r['k'] for r in cs)]}-team group (highest club "
      f"coefficients among ties) with the average of {nbase.pop()} "
      f"strength-matched sparser groups; the dense group came out lower in {WORDS[len(short)]} of {WORDS[len(cs)]} "
      f"cases, as chance would predict")

# ------------------------------------------------------------------ Theorem 1 (the floor) and Figure 1's example
# the counts of the proof sketch (Sec. 3.1) and of the full proof (Appendix B), for 8-regular graphs on 36 vertices
_deg, _nv = 8, 36
_non = _nv - 1 - _deg                     # the teams that v does not meet: 27
_send = _deg * (_deg - 1)                 # matches that v's opponents send to them when no two opponents meet: 56
assert _send > 2 * _non                   # so some team w shares three opponents with v (pigeonhole)
claim("floor sketch", f"its {WORDS[_deg]} opponents send {_send} matches to the {_non} teams it does not meet")
claim("floor proof", f"each has {WORDS[_deg - 1]} matches against the {_non} teams that $v$ does not meet: {_send} "
      f"matches in all. As ${_send}>2\\cdot {_non}$")
_out = 3 * (_deg - 2)                     # the outside opponents of a triangle: 18
_rest = _nv - 3 - _out                    # the teams left: 15
claim("floor proof outside", f"Each team of $T$ has {WORDS[_deg - 2]} opponents outside $T$")
claim("floor proof distinct", f"Otherwise the {_out} outside opponents are distinct")
assert _out * (_deg - 1) > _deg * _rest   # 126 > 120 match slots: the contradiction
claim("floor proof triangle", f"Otherwise the {_out} play none of each other, and each has {WORDS[_deg - 1]} matches "
      f"against the remaining ${_nv}-3-{_out}={_rest}$ teams. That makes {_out * (_deg - 1)} matches into teams that "
      f"have only ${_deg}\\cdot {_rest}={_deg * _rest}$ match slots")
# Figure 1, right: the highlighted five positions of C36(1,8,10,17), chosen as make_figures.fig_rings does (the most
# evenly spread five-team group at the maximum), form K_{2,3}: two positions with three common opponents, the floor's structure
from make_figures import circulant as _circulant, spread_group as _spread  # noqa: E402
_cadj = clusters.adjacency(36, _circulant((1, 8, 10, 17)))
_ce5 = clusters.internal_edges(_cadj, 5)
_hl = _spread(_ce5, clusters._subsets(36, 5))
assert int(_ce5.max()) == 6
_in = {v_: {int(x_) for x_ in np.nonzero(_cadj[v_])[0]} & set(_hl) for v_ in _hl}
_two = sorted(v_ for v_ in _hl if len(_in[v_]) == 3)
_three = sorted(set(_hl) - set(_two))
assert len(_two) == 2 and all(_in[a_] == set(_three) for a_ in _two)    # 2 x 3 = 6 matches: all of them
claim("rings K23", "The highlighted group in (b) is two teams with three common opponents")

# ------------------------------------------------------------------ census and designs
screen = load("census/screen.json")
pot = [r for r in screen if r["pots"] == "FEASIBLE"]
claim("census size", f"{thou(len(screen))} are 8-regular")
claim("census with pots", f"\\textbf{{{len(pot)}}} of these split into four pots of nine with two opponents per pot")
tfc = [r for r in pot if r["triangles"] == 0]
floor = [r for r in pot if r["max5"] == 6]
claim("census at floor", f"of the {len(pot)}, {len(floor)} attain the floor $D_5=6$ of Theorem~\\ref{{thm:floor}}, "
      f"{sum(r['triangles'] > 0 for r in floor)} of them with triangles")
# Sec. 5.5: the triangle-free graphs are exactly the floor graphs without triangles ("the other 33"), as Proposition 1
# puts every triangle-free graph at the floor
assert all(r["max5"] == 6 for r in tfc) and len(tfc) == len(floor) - sum(r["triangles"] > 0 for r in floor)
claim("census triangle-free", f"the other {len(tfc)} are triangle-free")
assert min(r["max5"] for r in screen) == 6
circ = load("checks/circulants.json")
claim("circulant classes", f"the {circ['classes']} isomorphism classes of triangle-free circulants")
claim("non-circulants", f"and {len(circ['non_circulant_ids'])} non-circulant graphs")
assign = load("census/assign.json")
st = defaultdict(dict)
for r in assign:
    st[r["id"]][r["field"]] = r["status"]
U = ["ucl-24-25", "ucl-25-26", "ucl-26-27"]
n = {f: sum(st[i][f] == "FEASIBLE" for i in st) for f in U}
assert all(all(st[i][f] == "FEASIBLE" for i in st) for f in ("uel-24-25", "uel-25-26", "uel-26-27"))
assert _ucl_fl["ucl-25-26"].assoc_names[_big] == "England" and _c25[0][0] == 6
claim("strict UCL english", f"the season with {WORDS[_c25[0][0]]} English clubs")
allu = [i for i in st if all(st[i][f] == "FEASIBLE" for f in U)]
sid = {r["id"]: r for r in screen}
assert [i for i in allu if sid[i]["triangles"] == 0] == [658]
assert 658 in {r_["id"] for r_ in tfc} and {i for i in allu if sid[i]["triangles"] == 0} <= {r_["id"] for r_ in tfc}
assert all(st[925][f] == "INFEASIBLE" for f in U)
cinv = Counter(v for _, v, _ in load("census/c_invariant.json"))     # capacity c(G): no longer quoted, still checked
assert sum(cinv.values()) == len(pot) and max(cinv) == 7
c7 = [g_ for g_, v, _ in load("census/c_invariant.json") if v == 7]
assert len(c7) == 1 and sid[c7[0]]["max5"] == 10                   # contains K5
cap = load("census/capacity_cap2.json")
fl = defaultdict(dict)
for r in cap:
    fl[r["id"]][(json.dumps(r["profile"]), r["placement"], r["pseed"])] = r["status"]
nf = len(fl[658])
le6 = [k for k in fl[658] if max(a for a, _ in json.loads(k[0])) <= 6]
assert all(fl[658][k] == "FEASIBLE" for k in le6) and sum(v == "FEASIBLE" for v in fl[658].values()) == len(le6)
f925 = [k for k, v in fl[925].items() if v == "FEASIBLE"]
assert all(max(a for a, _ in json.loads(k[0])) == 4 for k in f925)

met = {r["id"]: r for r in load("census/design_metrics.json")}
circs = [r for r in met.values() if r.get("circulant")]
best = met[925]
for key in ("at_cap5", "mutual_sd", "biclique_total", "cyc_weighted"):   # the last two: "two further measures"
    assert best[key] == min(r[key] for r in circs), key
assert best["cycles"]["4"] == min(r["cycles"]["4"] for r in circs)


def mrow(i, label):
    r = met[i]
    return f"{label} & {thou(r['at_cap5'])} & {r['cycles']['4']} & {r['mutual_sd']:.2f}, {r['mutual_max']} & {r['max6']}"


claim("metrics 925", mrow(925, "$C_{36}(1,4,10,17)$"))
claim("metrics 977", mrow(977, "$H_{977}$ (non-circulant)"))
claim("metrics 658", mrow(658, "$C_{36}(1,8,10,17)$"))
assert met[658]["at_cap5"] > 10 * max(met[925]["at_cap5"], met[977]["at_cap5"])
claim("metrics takeaway", "differ more than tenfold in how many five-team groups sit at it")   # caption of Table 3
# the old "ends of a trade-off" sentence (Sec. 3.7, cut in iter6): both designs sit at the floor, and the sparsest
# circulant seats none of the three UCL fields under the strict rules (st[925], above); its two counts are now in the
# claim "design choice" (Sec. 3.5)
assert met[658]["max5"] == met[925]["max5"] == 6 and met[658]["at_cap5"] > met[925]["at_cap5"]
orb = load("checks/orbits.json")
assert orb["edge_transitive"] == ["658"] or orb["edge_transitive"] == [658]
assert len([g_ for g_ in orb["edge_transitive"] if int(g_) in met]) == 1    # exactly one of the 33 candidates
claim("edge-transitive", "$C_{36}(1,8,10,17)$, the only edge-transitive candidate")
assert len(met) == len(tfc) and met[658]["cycles"]["4"] == max(r["cycles"]["4"] for r in met.values())
for key in ("at_cap5", "mutual_sd", "mutual_max", "biclique_total", "cyc_weighted"):   # least sparse on every measure
    assert met[658][key] == max(r[key] for r in met.values()), key
ps = load("checks/potsplits.json")
# checks.py potsplits enumerates the pot splits of C36(1,4,10,17) (check_potsplits)
claim("pot splits", f"the only one of the {ps['partitions']} pot splits of $C_{{36}}(1,4,10,17)$")
assert ps["residue"]["cap5_pot_pattern"] == {str((2, 1, 1, 1)): 252}          # two from one pot, one from each other
assert ps["residue"]["cap5_same_pot_pairs"] == {"1": 252}
assert ps["by_sparse_same_pot_and_32"].get("36|0") == 1                       # residue: the only split with every
assert all(t == {"6|0": 9} for k, t in ps["residue"]["match_types_by_pot_pair"].items() if k[0] == k[2])  # within-pot
# match outside the five-sets at the floor ("6|0": 6 four-cycles, 0 five-sets at the floor)
assert sum(v for k, v in ps["by_sparse_same_pot_and_32"].items() if k.split("|")[0] == "36") == 1
# Sec. 2.5: "the only split in which every five-team group at the floor takes two teams that do not meet from one pot
# and one from each other pot". The residue split has this property: pattern (2,1,1,1) for all 252 groups, and no
# within-pot match lies in a group at the floor. Any split with it has no within-pot match in such a group, and the
# last assert shows that no other split has all 36 of its within-pot matches outside them.
gens = (1, 4, 10, 17)                                                          # Design 1 worked example
opp0 = sorted({s_ % 36 for g_ in gens for s_ in (g_, -g_)})
by_pot = [[o for o in opp0 if o % 4 == q] for q in range(4)]                   # residue pots: pot q+1 = positions q mod 4

# design selection (Table tab:select)
sel = load("census/design_select.json")
order = [r["id"] for r in load("census/design_metrics.json")]
feas = defaultdict(list)
keys = {}
for r in sel:
    k = json.dumps(r["field"])
    keys[k] = r["field"]
    if r["status"] == "FEASIBLE":
        feas[k].append(r["id"])
for k in feas:
    feas[k].sort(key=order.index)


def gname(i):
    c_ = met[i].get("circulant")
    return f"$C_{{36}}({','.join(map(str, c_))})$" if c_ else f"$H_{{{i}}}$"


# Sec. 6.2 (real fields): how many of the 33 triangle-free designs seat each Champions League field under the strict
# rules (the rows of the former Table "select" are now one sentence)
assert feas[json.dumps(["real", "ucl-25-26"])] == [658]                   # the one design that seats the 2025/26 field
_nseat = {f_: len(feas[json.dumps(["real", f_])]) for f_ in U}
assert _nseat["ucl-25-26"] == 1 and 658 in feas[json.dumps(["real", "ucl-24-25"])] and 658 in feas[json.dumps(["real", "ucl-26-27"])]
for f in ("uel-24-25", "uel-25-26", "uel-26-27"):
    assert feas[json.dumps(["real", f])][0] == 977 and len(feas[json.dumps(["real", f])]) == 33
_fuel = feas[json.dumps(["real", "uel-24-25"])]                  # every candidate seats all three Europa League fields
assert all(feas[json.dumps(["real", f])] == _fuel for f in ("uel-25-26", "uel-26-27"))
assert [i for i in _fuel if met[i].get("circulant")][0] == 925 and len(_fuel) == len(met)   # H977 first, then C36(1,4,10,17)
assert 663 in feas[json.dumps(["real", "ucl-24-25"])] and 663 in feas[json.dumps(["real", "ucl-26-27"])]   # C36(1,4,6,17)
assert 663 not in feas[json.dumps(["real", "ucl-25-26"])]
profk = [k for k, f in keys.items() if f[0] == "profile"]
assert {len(feas.get(k, [])) <= len(met) for k in profk} == {True} and len(set(order)) == len(met)
assert len(profk) == 4 * len(P)           # the sample of realistic fields: four placements per profile
cntA = Counter(keys[k][1][0][0] for k in profk)
noneA = Counter(keys[k][1][0][0] for k in profk if not feas.get(k))
first = {a: Counter(feas[k][0] for k in profk if feas.get(k) and keys[k][1][0][0] == a) for a in (4, 5, 6)}
s658 = sum(658 in feas.get(k, []) for k in profk)
s925 = {a: sum(925 in feas.get(k, []) for k in profk if keys[k][1][0][0] == a) for a in (4, 5, 6, 7)}
uns = load("checks/unseatable.json")["rows"]
nval = sum(r["valid"] == "INFEASIBLE" for r in uns)
ntf = sum(r["trifree"] == "INFEASIBLE" for r in uns)
nrest = sum(r["trifree"] == "FEASIBLE" for r in uns)
assert all(r["valid"] in ("FEASIBLE", "INFEASIBLE") and r["trifree"] in (None, "FEASIBLE", "INFEASIBLE") for r in uns)
drawable = len(profk) - nval
# Sec. 6.2: "the fields that no design seats are mostly fields with no valid draw at all" (106 of the 139; the
# accounting sentence, claim "unseatable", was cut in the polish phase)
assert len(uns) == nval + ntf + nrest and nval > len(uns) / 2
# "and only four do not" (claim "unseatable rest") was cut in the final polish; the four (nrest) are still claimed in
# Appendix C ("existence 7 sliver")
assert nrest == 4
# The realistic-placement sample (four placements per profile) is no longer a field set of the paper; its counts are
# kept as assertions where they guard the one paragraph that remains (Sec. 3.2, "Some fields have no triangle-free
# draw": 29 of the drawable sampled fields have no triangle-free draw, 27 of them a draw at the floor, 2 undecided).
assert drawable == 642 and drawable - ntf - nrest == 609 and drawable - ntf == 613     # 748 sampled, 642 drawable
assert sum(s925.values()) < drawable / 3 and s658 == 595                               # (Fig. tradeoff, not in the paper)
fo = load("checks/forced.json")["rows"]
assert all(r["max5_le6"] == "FEASIBLE" and r["max5"] == 6 and r["violations"] == 0 for r in fo)
assert {json.dumps(r["field"]) for r in fo} <= {json.dumps(r["field"]) for r in uns if r["trifree"] == "INFEASIBLE"}
assert ntf - len(fo) == 2   # "two were left undecided"
# Lemma (averaging, Model details box): D_k <= floor(k D_{k-1} / (k-2)). Each pair of a k-set S lies in exactly k-2 of
# its k subsets of size k-1, so (k-2) e(S) = sum of their edge counts <= k D_{k-1}. For k = 6 and D5 <= 6 (the forced
# fields' draws, forced.json max5 = 6): 4 e(S) <= 36, so e(S) <= 9 = t_6, and no dense six-team group (10 or more)
for k_ in range(3, 9):
    assert all(sum(set(p_) <= set(sub_) for sub_ in combinations(range(k_), k_ - 1)) == k_ - 2
               for p_ in combinations(range(k_), 2))
_lem6 = 6 * cd5 // (6 - 2)
assert cd5 == 25 // 4 and 6 * cd5 == 36 and _lem6 == 36 // 4 == 9 and _lem6 + 1 == 10  # D5 <= 6 => D6 <= 9 = t_6
assert all(r["max5"] <= cd5 for r in fo)                       # so every forced draw found has D6 <= 9 as well
# repeating the step: floor(k t_{k-1} / (k-2)) = t_k for every k >= 6, so D5 <= 6 gives D_k <= t_k for all k >= 5
assert all(k_ * ((k_ - 1) ** 2 // 4) // (k_ - 2) == k_ * k_ // 4 for k_ in range(6, 37))
claim("lemma statement", f"In particular, if no five-team group has more than {WORDS[cd5]} internal matches, no six-team "
      f"group has more than {WORDS[_lem6]}")
claim("lemma proof", f"For six teams and $D_5\\le6$ this reads $4\\,e(S)\\le 6\\cdot 6=36$, so $e(S)\\le 9$")
claim("lemma repeat", f"a draw with $D_5\\le6$ has no dense group of {WORDS[5]} or more "
      f"teams, even if it contains triangles")
claim("fallback six", f"A cap of {WORDS[cd5]} on five-team groups also holds every six-team group to {WORDS[_lem6]}")
claim("fix2 fallback sample", f"The solver showed that draws at the floor exist for all but {WORDS[ntf - len(fo)]} of "
      f"the sampled fields without a triangle-free draw")
# Sec. 5.4, Fix 2: the fallback for the fields with no triangle-free draw (the counts are in Sec. 3.2, the protected
# sentence, and Sec. 6.1; the repeats in Fix 2 and the Conclusion, claims "forced fallback" and "fallback
# (conclusion)", were cut in the polish phase)
claim("fallback fields", f"the same check can cap every five-team group at {WORDS[cd5]} matches, triangles "
      f"allowed")                                                                       # the floor, D5 = 6
assert sum(exc.values()) == 8 and set(exc) == {5}
# the box no longer quotes the triangle-free shares (claim "trifree share" cut in iter6); they are claimed in Sec. 3.2
# ("grid trifree", "drawable forced") and Table 5 ("compare fields")
# Sec. 2.3 (Fields): the two sets of synthetic fields that remain (the existence grid and the random exposure runs),
# one bullet each; the realistic set is no longer defined in the paper
assert len(by) % len(P) == 0 and len(S["profiles"]) == len(_runs) == 2 * len(P)
claim("field sets profiles", f"we use two sets of synthetic fields, built from the {len(P)} Champions League profiles (the Europa League is covered only by its three real fields)")
claim("field set realistic", f"the \\emph{{realistic set}}: four placements per profile built by resampling the pot placements of the real "
      f"fields, {4 * len(P)} fields")
claim("field set existence", f"the \\emph{{existence set}}: {WORDS[len(by) // len(P)]} pot placements per profile "
      f"(evenly spread, sorted by association size, and {WORDS[len(by) // len(P) - 2]} uniformly random ones), "
      f"{thou(len(by))} fields")
claim("field set random", f"the \\emph{{random set}}: {WORDS[len(_runs) // len(P)]} uniformly random placements per "
      f"profile, of which {len(prof)} are \\emph{{drawable}}, that is, admit a valid draw")
# the capped draw on the nine real fields (Sec. 3.2 "The real fields"): 5,000 draws for each Champions and Europa
# League field (tf, above), 500 for each Conference League field (uecl.py draws), none failed, none with a triangle
# (the capped draw is UEFA's procedure with the triangle rule); the capped D5 is 6 in every draw (asserted with tf)
_ucap = {f_: UW[f"{f_}|capped"] for f_ in ("uecl-24-25", "uecl-25-26", "uecl-26-27")}
assert all(v_["failed"] == 0 and v_["draws"] == 500 and v_["D5_dist"] == {"6": 500} for v_ in _ucap.values())
claim("capped floor every draw", f"and every draw sat at the floor of {WORDS[cd5]} matches")      # Sec. 6.1
# the 29 / 27 / 2 fields of the sample, their relation to the other counts of the sample (guards, not quoted)
assert len(profk) - len(uns) == drawable - ntf - nrest     # fields some candidate seats = drawable - forced - rest
assert drawable - ntf + len(fo) == drawable - (ntf - len(fo))


# capped draw: cost of a live draw (checks.py capped_timing) and the lottery it leaves (team_effects.py)
ct = load("checks/capped_timing.json")
assert ct["failed"] == 0
claim("capped timing", f"takes about {ct['cpu_s_median']:.1f} seconds of CPU time on one core "
      f"(median of {ct['draws']} draws), and the slowest single completion check "
      f"about {ct['max_check_s']:.2f} seconds")
claim("capped timing (6.1)", f"takes about {ct['cpu_s_median']:.1f} seconds of computing time on one core")
tc, tu = load("implications/team_effects_capped.json"), load("implications/team_effects_uefa.json")
assert tc["no_triangle"] and tc["sampler"] == "uefa" and tc["failed"] == 0 and tc["summary"]["x57_max"] == 0
assert not tu["no_triangle"] and tu["sampler"] == "uefa" and tu["draws"] == tc["draws"]
wc, wu = tc["summary"]["within_sd_by_pot"], tu["summary"]["within_sd_by_pot"]
assert all(abs(wc[q] - wu[q]) < 0.005 for q in "234")                            # unchanged, within half a point
# the within-pot lottery is unchanged under the cap: the SDs are no longer quoted in the text (cut in iter8) but in
# Table 5 ("compare lottery"); no capped draw has a dense five-team group (x57_max == 0, asserted above)
claim("capped draws each", f"Under UEFA's procedure with and without the triangle rule ({thou(tc['draws'])} draws each of the "
      f"2025/26 field, model (c))")
cmp_ = load("implications/capped_vs_uefa.json")             # team_effects.py --compare: per-team mean, capped - uncapped
assert cmp_["base"] == "team_effects_uefa" and cmp_["capped"] == "team_effects_capped" and len(cmp_["teams"]) == 36
assert all(r["draws_uefa"] == tu["draws"] and r["draws_capped"] == tc["draws"] for r in cmp_["teams"])
assert cmp_["max_abs_z"] < 3 and cmp_["mean_abs_diff"] < 1.5 * cmp_["mean_se"]   # the size of the simulation noise
claim("capped per-team", f"The largest change in a club's mean top-24 probability is "
      f"{100 * cmp_['max_abs_diff']:.1f} percentage points,")
_se_max = max(r["se"] for r in cmp_["teams"])               # per-team standard error of the capped - uncapped mean
assert _se_max < 0.01                                        # below one percentage point
claim("capped se", f"against per-team standard errors of at most {100 * _se_max:.1f}.")
# multiple comparisons: |z| > 2 has probability P(|Z| > 2) = 0.0455 per team under no effect; with 36 teams, the
# binomial chance of at least as many such teams as observed is above 5%, so the count is consistent with chance
_zs = [r["z"] for r in cmp_["teams"]]
assert cmp_["n_abs_z_gt2"] == sum(abs(z_) > 2 for z_ in _zs) and abs(cmp_["max_abs_z"] - max(map(abs, _zs))) < 1e-12
_p2, _nt = math.erfc(2 / math.sqrt(2)), len(cmp_["teams"])
_tail = sum(math.comb(_nt, k_) * _p2 ** k_ * (1 - _p2) ** (_nt - k_) for k_ in range(cmp_["n_abs_z_gt2"], _nt + 1))
assert _tail > 0.05, _tail
# the expected count, _nt * _p2, holds whatever the dependence between teams (linearity); the tail treats the teams as
# independent (their changes sum to zero, a small negative dependence)
claim("capped z", f"{WORDS[cmp_['n_abs_z_gt2']].capitalize()} of the {_nt} teams have $|z|>2$, at most {cmp_['max_abs_z']:.1f}, "
      f"against about {_nt * _p2:.1f} expected by chance ({WORDS[cmp_['n_abs_z_gt2']]} or more: probability "
      f"{_tail:.2f}), consistent with chance.")
# the resolution of 1,000 draws per arm: about two per-team standard errors
claim("capped resolution", f"Changes smaller than about {200 * _se_max:.1f} percentage points cannot be excluded")
# Appendix D restates the largest change before the standard errors
claim("capped per-team (app)", f"The largest change in a team's mean top-24 probability, "
      f"{100 * cmp_['max_abs_diff']:.1f} percentage points, is to be set against per-team standard errors")
assert 200 * _se_max >= 100 * cmp_["max_abs_diff"]          # the largest observed change is within the resolution
assert cmp_["max_abs_z"] < 3 and cmp_["mean_abs_diff"] < 1.5 * cmp_["mean_se"]   # as for "capped per-team"
claim("capped per-team (box)", "changes no club's chance detectably")
assert max(te["cluster_r2_after_schedule"], teu["cluster_r2_after_schedule"]) < 0.005   # the null of Sec. 3.4
# Sec. 6.4's lead ("Both fixes keep every five-team group at six matches, which by itself changes no team's chance",
# claim "structure changes no chance (box)") was cut to one sentence in the final polish; the null stays asserted above

pc = load("checks/potcount.json")      # the single-association test's counts; the exact counts are claimed below

# ------------------------------------------------------------------ valid fields: exact counts (Sec. 3.2, Appendix "Valid fields")
# code/count_fields.py (the 2025/26 profile), code/fields_all.py (every profile), code/rules_profiles.py (the rules-only
# universe), code/universal.py (the hard fields). Proofs: Appendix C of the paper, fields_all.md, profiles_2427.md.
import fields_all as fa  # noqa: E402
from itertools import permutations  # noqa: E402
from core import profiles as _profmod  # noqa: E402

FC = load("fields/count.json")
FA = load("fields_all/counts.json")
FI = load("fields_all/invalid.json")
FM = load("fields_all/maximal.json")
FB = load("fields_all/b1/certify.json")
FLP = load("fields_all/lp_invalid.json")
FEX = load("fields_all/example.json")
FV = load("fields/validate.json")
RP = load("rules_profiles/summary.json")
NV = load("fields_all/b1/nonvalid.json")
UEL = load("profiles_v2/uel.json")
_all = fa.partitions(36, 7)


def _prof(pairs):
    """[(a, b), ...] -> the sorted tuple of association sizes."""
    return tuple(sorted((a_ for a_, b_ in pairs for _ in range(b_)), reverse=True))


FAR = {tuple(r_["profile"]): r_ for r_ in FA["rows"]}
INV = {tuple(r_["partition"]): r_ for r_ in FI["by_profile"]}


def _nvalid(pr, key="labelled"):
    """Valid fields of a profile: the tables that pass the test minus the invalid ones."""
    k_ = {"labelled": "labelled", "S4": "up_to_S4"}[key]
    return FAR[pr]["g_tables"][k_] - (INV[pr]["invalid"][k_] if pr in INV else 0)


# --- the 2025/26 profile (Sec. 3.2 bullet, Appendix Table "count2526")
_a, _v = FC["all_tables"], FC["valid_fields"]
_zero = {"labelled": 0, "up_to_pot_relabelling": 0}
assert FC["tables_passing_single_association_condition"] == _v and FC["invalid_among_condition_passing"] == _zero
assert FC["undecided"] == _zero
assert FC["invalid_overall"]["labelled"] == _a["labelled"] - _v["labelled"]
assert FC["invalid_overall"]["up_to_pot_relabelling"] == _a["up_to_pot_relabelling"] - _v["up_to_pot_relabelling"]
assert 0.57 < _v["labelled"] / _a["labelled"] < 0.58 and 0.57 < _v["up_to_pot_relabelling"] / _a["up_to_pot_relabelling"] < 0.58
_p26 = tuple(sorted(_ucl_fl["ucl-25-26"].assoc_sizes().values(), reverse=True))
assert (_nvalid(_p26), _nvalid(_p26, "S4")) == (_v["labelled"], _v["up_to_pot_relabelling"])
assert _v["labelled"] == pc["ucl-25-26"]["single_assoc_ok"] and pc["ucl-25-26"]["all"] == _a["labelled"]
assert FAR[_p26]["all_tables"]["labelled"] == _a["labelled"] and FAR[_p26]["all_tables"]["up_to_S4"] == _a["up_to_pot_relabelling"]
assert FI["ucl_2025_26"]["unchanged"] and _p26 not in INV
claim("count table all", f"All tables & {thou(_a['labelled'])} & {thou(_a['up_to_pot_relabelling'])}")
claim("count table pass", f"Pass the test & {thou(_v['labelled'])} & {thou(_v['up_to_pot_relabelling'])}")
claim("count table valid", f"Valid fields & {thou(_v['labelled'])} & {thou(_v['up_to_pot_relabelling'])}")
claim("count table fail", f"Fail the test (no draw) & {thou(FC['invalid_overall']['labelled'])} & "
      f"{thou(FC['invalid_overall']['up_to_pot_relabelling'])}")
claim("count caption", f"All {thou(_v['labelled'])} tables of the 2025/26 profile that pass the test are valid; a bit "
      f"under 58\\% of all tables")
claim("count 2.2 billion", f"every one of the {_v['labelled'] / 1e9:.1f} billion tables that pass it is a valid field")
claim("count 2.2 billion (fields)", f"the 2025/26 profile alone has {_v['labelled'] / 1e9:.1f} billion valid "
      f"association-by-pot tables")
# the test binds two associations of this profile only: the six-club one (at most 3 per pot) and the five-club one
assert all(s_ + s_ <= 8 for s_ in (1, 2, 3, 4))                      # s + n <= s + s <= 8 for s <= 4: never binds
assert [n_ for n_ in range(7) if 6 + n_ <= 9] == [0, 1, 2, 3] and [n_ for n_ in range(6) if 5 + n_ <= 9] == [0, 1, 2, 3, 4]
claim("count binds", "the six-club association may have at most three clubs in any pot, and the five-club association "
      "may not have all five in one pot")
_co = FC["cores"]
assert _co["free_infeasible_orbits"] == _co["unknown_or_failed_orbits"] == 0 and _co["free_feasible_orbits"] == _co["orbits"]
claim("count cores", f"There are {thou(_co['orbits'])} cores up to relabelling the pots")
assert FV["tables"] == 10000 and FV["mismatches"] == 0 and FV["club_unknown"] == 0
claim("count validate", f"on {thou(FV['tables'])} random tables, with no mismatch")
assert 0.025 < FB["mean_seconds_per_table_in_worker"] < 0.04
claim("count 30 ms", "takes about 30 milliseconds")

# --- the rules-only universe (Sec. 3.2 bullet, Appendix "Every profile the rules allow")
assert max(a_ for a_ in range(1, 37) if 8 * a_ <= 2 * (36 - a_)) == 7
assert len(_all) == RP["partitions_tested"] == FA["profiles"] == len(FA["rows"]) == 4011 and all(max(pr) <= 7 for pr in _all)
assert set(FAR) == set(_all) and set(INV) <= set(_all)
assert RP["feasible"] == 4011 and RP["status"] == {"FEASIBLE": 4011} and not RP["infeasible_examples"]
assert all(_nvalid(pr) > 0 and _nvalid(pr, "S4") > 0 for pr in _all)      # every profile has a valid field
assert RP["max_associations_of_size"] == {str(a_): 36 // a_ for a_ in range(1, 8)}      # nothing beyond arithmetic
_p7 = (7,) * 5 + (1,)
assert FAR[_p7]["g_tables"]["up_to_S4"] == 1 and _nvalid(_p7, "S4") == 1 and _p7 not in INV
assert sorted(c_ for c_ in fa.comps(7) if fa.g_ok(c_)) == sorted(set(permutations((2, 2, 2, 1))))   # 7-row: (2,2,2,1)
assert sum(RP["largest_association"].values()) == 4011
assert all(RP["largest_association"][str(a_)] == sum(max(pr) == a_ for pr in _all) for a_ in range(1, 8))
_ucl_p = [_prof(p_) for p_ in P]
_uel_p = [_prof(p_) for p_ in UEL]
assert len(_ucl_p) == 187 and len(_uel_p) == 405 and set(_ucl_p) <= set(_all) and set(_uel_p) <= set(_all)
assert max(max(pr) for pr in _ucl_p) == 7 and max(max(pr) for pr in _uel_p) == 5
claim("universe appendix", f"there are exactly {thou(len(_all))} of them. All {thou(len(_all))} are \\emph{{drawable}}")
claim("universe 7s", "five associations of seven clubs and one single club is a profile, and it has a valid field, in "
      "which every seven-club association has the pot pattern $(2,2,2,1)$ up to a permutation")
_cu, _ce = Counter(max(pr) for pr in _ucl_p), Counter(max(pr) for pr in _uel_p)
for a_ in range(7, 0, -1):
    claim(f"universe row {a_}", f"{a_} club{'s' if a_ > 1 else ''} & {thou(RP['largest_association'][str(a_)])} & "
          f"{thou(_cu[a_]) if _cu[a_] else '---'} & {thou(_ce[a_]) if _ce[a_] else '---'}")
claim("universe totals", f"All profiles & {thou(len(_all))} & {len(_ucl_p)} & {len(_uel_p)}")
assert all(pr.count(7) <= 1 and (6 not in pr or 7 not in pr) for pr in _ucl_p)     # one seven, and then no six
_two6 = sum(pr.count(6) == 2 for pr in _ucl_p)
assert _two6 == 8 and max(pr.count(6) for pr in _ucl_p) == 2
claim("universe sixes", f"so at most one association can have seven and then no other has six. Two associations can "
      f"have six, in {_two6} of the {len(_ucl_p)} profiles")
assert all(max(pr) <= 5 for pr in _uel_p)                                         # no six-club association in the UEL

# --- when the test is sufficient: maximal tables, certification (Appendix "merging and maximal tables")
assert FM["maximal_tables"]["up_to_S4"] == FM["dp_check"]["dp_up_to_S4"] and FM["maximal_tables"]["labelled"] == \
    FM["dp_check"]["dp_labelled"] and FM["dp_check"]["mismatches"] == 0
assert FB["tables"] == FM["maximal_tables"]["up_to_S4"] and FB["status"] == {"VALID": FB["tables"] - 27, "INFEASIBLE": 27}
assert len(FM["profiles"]) == FM["dp_check"]["profiles"]
claim("maximal count", f"There are exactly {thou(FM['maximal_tables']['up_to_S4'])} maximal tables up to relabelling the "
      f"pots ({thou(FM['maximal_tables']['labelled'])} with labelled pots), in {len(FM['profiles'])} profiles")
claim("maximal valid", f"\\item {thou(FB['status']['VALID'])} are valid, each with an explicit draw checked against the rules;")
claim("maximal infeasible", f"\\item {FB['status']['INFEASIBLE']} are infeasible, each confirmed by the unmerged program "
      f"and by the club-level model")
_runs = FB["runs"]
assert len(_runs) == FB["parts"] == 5 and {r_["cpus"] for r_ in _runs} == {88} and {r_["procs"] for r_ in _runs} == {88}
assert all(3000 < r_["wall_seconds"] < 3600 for r_ in _runs)                      # about an hour per VM
claim("maximal vms", f"ran sharded on {WORDS[len(_runs)]} spot VMs with {_runs[0]['cpus']} cores each, about an hour per VM")

# --- the exceptions (Sec. 3.2 bullets, Appendix "The 350 exceptions")
_n350 = FI["invalid_tables"]
assert _n350 == {"up_to_S4": 350, "labelled": 24 * 350} and sum(r_["invalid"]["up_to_S4"] for r_ in FI["by_profile"]) == 350
assert FI["valid_fields_total"] == {"labelled": FI["g_tables_total"]["labelled"] - 8400,
                                    "up_to_S4": FI["g_tables_total"]["up_to_S4"] - 350}
assert FI["g_tables_total"] == FA["totals"]["g_tables"]
assert sum(_nvalid(pr) for pr in _all) == FI["valid_fields_total"]["labelled"]
assert sum(_nvalid(pr, "S4") for pr in _all) == FI["valid_fields_total"]["up_to_S4"]
_np = FI["profiles_with_invalid_tables"]
assert _np == len(INV) == 60 and FI["condition_G_sufficient_for"] == f"{4011 - _np} of 4011 profiles"
_six5 = [pr for pr in _all if 6 in pr and pr.count(5) >= 3]
assert all(6 in pr and pr.count(5) >= 3 for pr in INV) and len(_six5) == 131          # "a six and three fives"
assert FI["invalid_maximal_tables"] == len(NV) == 27 and FI["explained_by"] == {"core-closing": 346, "sixes": 4}
_rows = [len(t_) for r_ in FI["by_profile"] for t_ in r_["invalid_tables"]]
assert min(_rows) == 7 and max(_rows) == 16 and len(_rows) == 350
_cand = FI["candidates"]
assert _cand["C"]["tables"] == 423 and _cand["decided"] == {"VALID": 601056, "INFEASIBLE": 350}
assert _cand["total"] == sum(_cand["decided"].values()) == 601406 and max(map(int, _cand["D_slice"]["by_rows"])) == 12
_ph = FI["runs"]
assert len(_ph) == 1 and _ph[0]["cpus"] == 88 and 120 < _ph[0]["wall_seconds"] < 240                # about three minutes
assert all(FI["checks"].values())
claim("exceptions candidates", f"and decided every one of these {_cand['C']['tables']} tables exactly")
claim("exceptions slice", f"Together that is {thou(_cand['total'])} tables, decided in about three minutes on one VM with "
      f"{_ph[0]['cpus']} cores: {thou(_cand['decided']['VALID'])} are valid and {_cand['decided']['INFEASIBLE']} are "
      f"infeasible")
claim("exceptions result", f"\\item \\emph{{{_n350['up_to_S4']} tables up to relabelling the pots, "
      f"{thou(_n350['labelled'])} with labelled pots, have no draw although they pass the test.}} They are the "
      f"{FI['invalid_maximal_tables']} maximal tables and {_n350['up_to_S4'] - FI['invalid_maximal_tables']} refinements "
      f"of them, with {min(_rows)} to {max(_rows)} associations")
claim("exceptions profiles", f"\\item \\emph{{They lie in {_np} of the {thou(len(_all))} profiles.}} Each of the {_np} has a "
      f"six-club association and at least three of five clubs; {len(_six5)} profiles have these, and the test is "
      f"sufficient for the other {thou(4011 - _np)}")
assert FLP == {"invalid_tables": 350, "lp_infeasible": 350, "lp_feasible": 0, "control_valid_tables_of_C": 73,
               "control_lp_feasible": 73}
claim("exceptions lp", f"\\item \\emph{{All {FLP['lp_infeasible']} are infeasible already as linear programs:}}")
claim("exceptions 346", f"346 of the {_n350['up_to_S4']} contain the first, and four the second")
# the three-sixes family has three 6s and three 5s; the core-and-closing family needs a 6 and at least three 5s
assert all(pr.count(6) >= 1 and pr.count(5) >= 3 for pr in INV)
# Appendix, test paragraph: the exceptions need at least four associations of five or more clubs (a six and three fives);
# four is attained (6 5^3 4^3 3), so "at least four" is the exact minimum over the 60 profiles
_large = [sum(1 for a_ in pr if a_ >= 5) for pr in INV]
assert min(_large) == 4 and all(pr.count(6) >= 1 and pr.count(5) >= 3 for pr in INV)
claim("exceptions four large", f"only when at least {WORDS[min(_large)]} associations of five or more clubs meet, a "
      f"six-club association with at least three five-club ones")
# no access-list profile is affected: none of the 60 profiles is among the 187 and the 405
assert set(INV).isdisjoint(_ucl_p) and set(INV).isdisjoint(_uel_p)
assert FI["access_lists"]["UCL (187 profiles)"] == "none" and FI["access_lists"]["UEL (405 profiles)"] == "none"
assert all(pr.count(6) <= 2 and (pr.count(5) <= 2 or 6 not in pr) for pr in _ucl_p) and not any(6 in pr for pr in _uel_p)
claim("exceptions access lists", f"\\item \\emph{{None of the {_n350['up_to_S4']} lies in a Champions or Europa League "
      f"profile.}}")
claim("exceptions access lists (appendix)", "no Champions League profile with a six has more than two fives or more than "
      "two sixes, and no Europa League profile has a six")
_seeds = Counter(x_["profile"] for x_ in NV)
for _pr, _c in sorted(_seeds.items(), key=lambda kv: -kv[1]):
    claim(f"seeds {_pr}", "$" + "\\,".join(_pr.split()) + f"$ & {_c}\\\\")
assert len(_seeds) == 7 and sum(_seeds.values()) == 27
claim("seeds caption", f"The {len(NV)} infeasible maximal tables lie in {WORDS[len(_seeds)]} profiles, all with a six-club "
      f"association and at least three of five clubs")
# Table 'totals' (Appendix "Corrected totals")
_gt, _vt = FI["g_tables_total"], FI["valid_fields_total"]
claim("totals pass", f"Tables that pass the test & {thou(_gt['labelled'])} & {thou(_gt['up_to_S4'])}")
claim("totals invalid", f"Of these, no draw & {thou(_n350['labelled'])} & {thou(_n350['up_to_S4'])}")
claim("totals valid", f"Valid fields & {thou(_vt['labelled'])} & {thou(_vt['up_to_S4'])}")
assert 1.9e12 < _vt["labelled"] < 2.1e12 and _gt["labelled"] - _vt["labelled"] == _n350["labelled"]
_ucl_valid = sum(_nvalid(pr) for pr in set(_ucl_p))
assert _ucl_valid == pc["all_profiles_single_assoc_ok"] and 1.35e11 < _ucl_valid < 1.45e11
claim("totals ucl", f"the valid fields number {thou(_ucl_valid)}, equal to the number of tables that pass the test")
claim("fields 1.4e11", f"the 187 admissible profiles together have ${_ucl_valid / 1e11:.1f}\\times10^{{11}}$")

# --- the worked example (Appendix): Table 1 of b1/nonvalid.json
_ex = NV[0]["rows"]
assert FEX["table"] == _ex and FEX["pots"] == [9, 9, 9, 9] and FEX["type_program"] == FEX["decide"] == "INFEASIBLE"
assert FEX["lp_feasible"] is False and [x_["status"] for x_ in FEX["splits"]] == ["VALID"] * 4 and len(FEX["splits"]) == 4
_nm = "XABCDEFG"
_sz = [sum(r_) for r_ in _ex]
assert _sz == [6, 5, 5, 5, 5, 4, 4, 2] and _ex[0] == [3, 3, 0, 0] and _ex[1] == [4, 1, 0, 0]
assert _ex[2] == [1, 0, 4, 0] and _ex[3] == [0, 4, 1, 0] and _ex[4] == [0, 1, 4, 0]
assert _ex[5] == [1, 0, 0, 3] and _ex[6] == [0, 0, 0, 4] and _ex[7] == [0, 0, 0, 2]
assert FEX["tight"] == [[_nm[i_], q_ + 1] for i_, r_ in enumerate(_ex) for q_ in range(4) if r_[q_] and _sz[i_] + r_[q_] == 9]
assert FEX["tight"] == [["X", 1], ["X", 2], ["A", 1], ["B", 3], ["C", 2], ["D", 3]]       # step 1
assert (3 + 4 - 2, 3 + 4 - 2) == (5, 5) and 3 * 2 == 6                                  # steps 2 and 3: at least 5 X-A, X-C
assert 6 + 8 == 14 and 14 - 2 * 5 == 4 == 2 + 2                                          # step 4: slot counting
assert [(x_, 8 - x_, 8 - x_) for x_ in range(9) if (8 - x_) + (8 - x_) == 2] == [(7, 1, 1)]   # step 5: y = z = 1
claim("example caption", f"profile $6\\,5^4\\,4^2\\,2$. Every column sums to 9")
for i_, r_ in enumerate(_ex):
    claim(f"example row {_nm[i_]}", f"${_nm[i_]}$ & " + " & ".join(str(v_) for v_ in r_) + f" & {sum(r_)}\\\\")
claim("example pots", "Column sum & 9 & 9 & 9 & 9 & 36")
claim("example tight", "$X$ is tight in pots 1 and 2 ($6+3=9$), $A$ in pot 1, $C$ in pot 2, and both $B$ and $D$ in pot 3")
claim("example slots", "have $6+8=14$ own-pot places. The five $X$--$C$ matches use 10, and the remaining four are exactly "
      "the places of $a$ and $d$")
claim("example splits", f"into two associations of two and two, or of three and one, gives a valid table, each with an "
      f"explicit draw (we checked all {WORDS[len(FEX['splits'])]} ways)")
claim("example five", "at least $3+4-2=5$ matches join $X$ and $A$ inside pot 1")
claim("example xy", "Own-pot places give $x+y=8$, $x+z=8$ and $y+z=2$, so $y=z=1$")

# --- the access-list enumeration and its assumptions (Appendix "Fields")
assert {_prof(p_) for p_ in _profmod.ucl_profiles(eps_literal=False)} == set(_ucl_p)     # the other reading, same 187
_sim = load("profiles_v2/sim_check.json")
assert _sim["samples"] == 10 ** 6 and _sim["ucl"]["outside"] == [] and _sim["uel"]["outside"] == []
assert _sim["ucl"]["enumerated"] == len(_ucl_p) and _sim["uel"]["enumerated"] == len(_uel_p)
claim("assumptions uel", f"gives {len(UEL)} profiles with at most {WORDS[max(max(pr) for pr in _uel_p)]} clubs from one "
      f"association")
claim("assumptions sim", "a club-level Monte Carlo of $10^6$ seasons never produced a field outside either list")

# --- the hard fields (code/universal.py; no longer quoted in the paper)
_hard = load("universal/hard.json")                      # the 33 drawable fields no triangle-free design seats
_floor_designs = drawable - ntf - nrest + sum(r_["best"]["D5"] == cd5 for r_ in _hard["rows"])   # (also Table "compare")
assert _hard["fields"] == ntf + nrest and _hard["with_a_fit"] == _hard["fields"]
assert _hard["no_fit_proven"] == _hard["undecided"] == 0
assert {json.dumps(r_["field"]) for r_ in _hard["rows"]} == {json.dumps(r_["field"]) for r_ in uns if r_["valid"] == "FEASIBLE"}
_n443 = sum(r_["pots"] == "FEASIBLE" for r_ in load("census/screen.json"))
assert _n443 == 443 and all(r_["fits"] <= _n443 for r_ in _hard["rows"])
_d5 = Counter(r_["best"]["D5"] for r_ in _hard["rows"])
_amax = {d_: Counter(max(a_ for a_, _ in r_["field"][1]) for r_ in _hard["rows"] if r_["best"]["D5"] == d_) for d_ in _d5}
assert _d5 == {6: 24, 7: 7, 10: 2} and _amax == {6: {5: 24}, 7: {6: 7}, 10: {7: 2}}
assert 0 == sum(r_["unknown"] for r_ in _hard["rows"] if r_["best"]["D5"] > cd5)      # the best D5 above 6 is proven
assert _floor_designs == drawable - ntf - nrest + _d5[6]
# (the paragraph "Designs with triangles seat the rest", with claims "hard 33/floor/seven/ten/summary", was cut with the
# realistic set; the checks above stay as assertions, and out/universal/hard.json stays in the repository)

# --- the existence verdicts agree with the test (Sec. 3.2): every solver verdict of Figure "existence" and of the sample of realistic fields
def _passes_test(fl_):
    sz_ = fl_.assoc_sizes()
    return all(sz_[a_] + n_ <= 9 for (a_, _), n_ in Counter(zip(fl_.assoc, fl_.pot)).items())


import random as _random  # noqa: E402
assert all((q_["valid"] == "FEASIBLE") == _passes_test(fields.from_profile([tuple(x_) for x_ in json.loads(pr_)], pl_,
                                                                         _random.Random(ps_)))
           for (pr_, pl_, ps_), q_ in by.items())                                 # the 1,309 fields of the existence set
assert all((r_["valid"] == "FEASIBLE") == _passes_test(fields.from_profile([tuple(x_) for x_ in r_["field"][1]], "empirical",
                                                                         _random.Random(r_["field"][2]))) for r_ in uns)
assert len(by) == 1309 and nval == sum(r_["valid"] == "INFEASIBLE" for r_ in uns)   # the realistic set: 748 fields

# ------------------------------------------------------------------ solver checks
mc = load("checks/model.json")
assert mc["trifree"]["status"] == "FEASIBLE" and mc["trifree"]["max5"] == 6 and mc["trifree"]["violations"] == 0
assert mc["max5_le6"]["status"] == "FEASIBLE" and mc["max5_le6"]["max5"] == 6 and mc["max5_le6"]["triangles"] > 0
assert mc["four_K9"]["edges"] == 144 and mc["four_K9"]["violations"] > 0
cl = load("checks/cliques.json")
assert all(cl[p]["witness"] for p in ("(2, 1, 1, 1)", "(2, 2, 1, 1)", "(2, 2, 2, 1)", "(2, 2, 2, 2)"))
claim("clique eight", f"a valid draw can contain {WORDS[8]} teams that all play each other")   # Sec. 3.2: (2,2,2,2)
c3 = load("checks/cap3.json")                           # C36(1,4,10,17): "<field>|cap<k>"; H977: "H977|<field>|cap<k>"
c3c = {k: v for k, v in c3.items() if not k.startswith("H977|")}       # the circulant's keys only
assert all(c3c[f"{f}|cap2"] == "INFEASIBLE" and c3c[f"{f}|cap3"] == "FEASIBLE" for f in U)
assert all(c3[f"H977|{f}|cap2"] == "INFEASIBLE" and c3[f"H977|{f}|cap3"] == "FEASIBLE" for f in U)

dk = load("checks/densek.json")
assert dk["C36(1,8,10,17)"]["8"]["edges"] == 16 == 8 * 8 // 4          # attains the triangle-free bound
claim("densest 8 658", f"contains eight teams with {dk['C36(1,8,10,17)']['8']['edges']} matches among them; this is "
      f"the Tur\\'an bound $t_8={dk['C36(1,8,10,17)']['8']['turan']}$")
assert dk["C36(1,8,10,17)"]["8"]["turan"] == 8 * 8 // 4
# k = 8 for the other designs and the real draws: best found within the time limit ("the densest ... we found")
assert all(dk[g]["8"]["status"] in ("FEASIBLE", "OPTIMAL") for g in dk)
lo8 = [dk[f]["8"]["edges"] for f in U + ["uel-24-25", "uel-25-26", "uel-26-27"]]
vt = load("checks/densek_vt.json")                      # proofs with vertex 0 fixed (checks.py densek_vt)
assert all(vt[g]["8"]["status"] == "OPTIMAL" for g in ("C36(1,4,10,17)", "H977"))
assert vt["C36(1,4,10,17)"]["8"]["edges"] == dk["C36(1,4,10,17)"]["8"]["edges"]
claim("densest 8 designs", f"$C_{{36}}(1,4,10,17)$ and $H_{{977}}$ have {vt['C36(1,4,10,17)']['8']['edges']}")
assert dk["C36(1,4,10,17)"]["8"]["edges"] == dk["H977"]["8"]["edges"]
claim("densest 8 real", f"Europa League draws has one with {min(lo8)} to {max(lo8)}")   # an eight-team group
# Sec. 5.1 and 5.5: "the sparsest designs also have sparser groups of eight than any real Champions or Europa League
# draw" (13, proven with vertex 0 fixed, against 16-18)
assert vt["C36(1,4,10,17)"]["8"]["edges"] < min(lo8) and vt["H977"]["8"]["edges"] < min(lo8)
assert dk["C36(1,4,10,17)"]["6"] == {"edges": 8, "status": "OPTIMAL", "turan": 9}      # proven, not just found
assert met[925]["max6"] == dk["C36(1,4,10,17)"]["6"]["edges"] == dk["C36(1,4,10,17)"]["6"]["turan"] - 1
# the fixed design C36(1,4,10,17) goes one lower than the capped draw, D6 = 8 against 9 (the sentence was cut in
# iter8; Table 4 "metrics 925" and Table 5 "compare D6" quote it)
assert dk["C36(1,4,10,17)"]["6"]["edges"] == cd6 - 1

# ------------------------------------------------------------------ comparison of the three regimes (Table tab:compare)
rd = [r for r in R if not r["draw"].startswith("uecl")]       # D5, D6 of UEFA's draw: the six UCL/UEL rows of Table 1
assert len(rd) == 6 and {r["draw"][:3] for r in rd} == {"ucl", "uel"}
r5, r6 = [r["max5"] for r in rd], [r["max6"] for r in rd]
fx = {i for k in profk if feas.get(k) for i in feas[k][:1]} | {feas[json.dumps(["real", f])][0] for f in
                                                             U + ["uel-24-25", "uel-25-26", "uel-26-27"]}
fd5, fd6 = {met[i]["max5"] for i in fx}, sorted({met[i]["max6"] for i in fx})   # the designs selected for some field
assert fd5 == {cd5} == {6} and fd6 == [8, 9] and {met[i]["max6"] for i in met} == set(fd6)
claim("zero-sum cap", f"since no five-team group has more than {WORDS[cd5]} internal matches")
cap_need = min(int(k.split("|cap")[1]) for k, v in c3c.items() if v == "FEASIBLE")   # smallest cap seating the 3 UCL
assert all(c3c[f"{f}|cap{cap_need}"] == "FEASIBLE" and c3c[f"{f}|cap{cap_need - 1}"] == "INFEASIBLE" for f in U)
claim("compare caption", f"$D_5$, $D_6$: {WORDS[len(rd)]} real UCL and UEL draws")
claim("compare caption draws", f"{thou(tc['draws'])} draws of the 2025/26 field")
claim("compare D5", f"Densest five-team group, $D_5$ & {min(r5)}--{max(r5)} & {cd5} & {fd5.pop()}\\\\")
assert sorted(set(r5)) == [8, 9]                    # every real UCL and UEL draw: eight or nine
claim("compare rule", "Rule change & none & no two of a team's opponents meet & publish the design\\\\")
# Sec. 3.5, the choice between the designs: C36(1,8,10,17) is the only triangle-free design seating all three UCL
# fields under the strict rules (asserted above: allu); no dense five- or six-team group; its densest eight-team group
# (16 = t_8, exact by Turan) is at most, and within two of, the densest found in each real draw (16 to 18)
assert [i for i in allu if sid[i]["triangles"] == 0] == [658] and met[658]["max5"] == 6 and met[658]["max6"] <= 9
d8 = dk["C36(1,8,10,17)"]["8"]["edges"]
assert d8 <= min(lo8) and d8 >= max(lo8) - 2                    # "nearly as dense as in real draws"
# Sec. 5.5: 3,600 against 252 five-team groups at the floor (Table 4), "over ten times as many" (claim "design
# choice", which quoted both counts, was cut in the polish phase)
assert met[658]["at_cap5"] > 10 * met[925]["at_cap5"]
claim("design choice", "with over ten times as many five-team groups at the floor as $C_{36}(1,4,10,17)$")
# H977 (census graph 977): sparser at the floor, the same D6 and densest eight-team group (both proven with vertex 0
# fixed, asserted OPTIMAL above), not a circulant, and like C36(1,4,10,17) it seats the three UCL fields at cap 3 only
# (checks.py cap3, keys "H977|<field>|cap<k>")
assert met[977]["at_cap5"] < met[925]["at_cap5"] and met[977]["max6"] == met[925]["max6"]
assert vt["H977"]["8"]["edges"] == vt["C36(1,4,10,17)"]["8"]["edges"]
assert "circulant" not in met[977] and 977 in circ["non_circulant_ids"]
assert all(c3[f"H977|{f}|cap{cap_need}"] == "FEASIBLE" for f in U)
# Sec. 5.5: "H977 matches C36(1,4,10,17) on six- and eight-team groups" (claim "H977 choice" cut in the polish phase;
# its 180 groups at the floor are in Table 4)
assert met[977]["max6"] == met[925]["max6"]
# both sparse designs, C36(1,4,10,17) and H977, seat the three UCL fields at cap 3 but not at cap 2 (checks.py cap3)
assert all(c3c[f"{f}|cap{cap_need - 1}"] == c3[f"H977|{f}|cap{cap_need - 1}"] == "INFEASIBLE" for f in U)
# what the cap of three costs (checks.py cap3min): the fewest teams that face three clubs of one association in any
# seating of the field under the cap 3, proven optimal; an arbitrary seating (census_assign.seat) has more
c3m = load("checks/cap3min.json")
GN = {"C36(1,4,10,17)": 925, "H977": 977}
assert set(c3m) == {f"{g_}|{f}" for g_ in GN for f in U} and all(v["status"] == "OPTIMAL" for v in c3m.values())
assert cap_need == 3 and all(v["seat_witness_teams"] > v["teams"] > 0 for v in c3m.values())
assert met[925].get("circulant") == [1, 4, 10, 17] and "circulant" not in met[977]
mc3, mh3 = ([c3m[f"{g_}|{f}"]["teams"] for f in U] for g_ in GN)
nteam = {len(v["team_of"]) for v in c3m.values()}.pop()
# Sec. 3.6 (moved from Sec. 3.5 in iter8): the sparsest circulant and the sparsest design, H977 (fewest five-team
# groups at the floor), seat no UCL field at cap 2 and all three at cap 3 ("feasible for both"; asserted above)
assert met[977]["at_cap5"] == min(r_["at_cap5"] for r_ in met.values())
# Sec. 6.2 quotes the circulant's minima as a range ("cap3 min (conclusion)" below); Appendix E gives them by season
# with H977's ("ceremony cap3", in the deployment block). The old sentence, claim "cap3 cost", was cut in the polish
# phase.
assert nteam == 36 and all(h_ >= c_ for h_, c_ in zip(mh3, mc3))
# fields where each regime guarantees D5 = 6: none for UEFA's draw; the capped draw's triangle-free fields plus the
# fallback fields ("forced fallback"), the same count as the protected sentence ("not forced fields"); the fixed design
assert drawable - ntf + len(fo) == drawable - (ntf - len(fo))
assert cd5 == 25 // 4                                         # "the floor": D5 = 6 (Theorem 1)
# the "Other fields" row has no number; the realistic-set counts of the former row stay as assertions (see above)
assert (drawable - ntf) + len(fo) + (ntf - len(fo)) == drawable and ntf - len(fo) == 2
claim("compare row other", "Other fields & every field with a valid draw & a triangle-free draw, or the fallback & a "
      "fitting design, if one exists (design finder)\\\\")
claim("compare caption other", f"Other fields: the capped draw needs a triangle-free draw, or else the fallback that caps "
      f"five-team groups at {WORDS[cd5]} with triangles allowed (and so six-team groups at {WORDS[36 // 4]}, "
      f"Lemma~\\ref{{lem:avg}}), which we did not run")
# Conclusion and abstract: the recommendation. checks.py cap3 seats C36(1,4,10,17), the sparsest circulant (asserted
# above as `best`), which seats none of the three UCL fields at cap 2 (st[925]) and all three at cap 3 (cap_need)
assert c3c.keys() == {f"{f}|cap{k_}" for f in U for k_ in (2, 3)} and best is met[925]
assert set(c3) - set(c3c) == {f"H977|{f}|cap{k_}" for f in U for k_ in (2, 3)}
# under today's cap neither sparse design seats any of the three UCL fields (asserted above), at the cap of three both
# Introduction: the fixed design is the long-run option. Its sparsest forms (C36(1,4,10,17), H977) seat the three UCL
# fields only at cap 3 (asserted above), while every census graph seats every Europa League field at cap 2
# "... and has sparser eight-team groups than the only triangle-free design that seats them today" (C36(1,8,10,17))
assert vt["C36(1,4,10,17)"]["8"]["edges"] < dk["C36(1,8,10,17)"]["8"]["edges"]
assert fmax.startswith("ucl")                                # the largest pairing change is a UCL one (caption)
# the caption names the sample of the row (Sec. 6.1 quotes the UCL fields, "TV mean")
claim("compare caption ucl", f"Opponent probability moved: mean total variation over the {WORDS[len(uclt)]} UCL fields "
      f"(largest pairing)")
claim("compare opponents", f"Opponent probability moved & --- & {rng(100 * min(uclt), 100 * max(uclt), '{:.1f}')}\\% "
      f"({100 * dist[fmax]['max_abs']:.1f} pp) & not measured\\\\")
# Table 5: the country cap each regime needs in the Champions League. UEFA's draw and the capped draw use today's cap
# (the sampler's default, asserted in the deployment block); the fixed design seats every UCL field at today's cap
# with a less sparse design (Table 6: C36(1,4,6,17), C36(1,8,10,17)), while the sparsest ones need cap_need
assert all(feas[json.dumps(["real", f])] for f in U) and _cap_today == cap_need - 1
claim("compare lottery", f"Spread of top-24 chance within pots 2/3/4 (SD) & {'/'.join(f'{100 * wu[q]:.1f}' for q in '234')} & "
      f"{'/'.join(f'{100 * wc[q]:.1f}' for q in '234')} & not measured\\\\")
claim("compare per-team", f"Largest change in a club's top-24 chance & --- & {100 * cmp_['max_abs_diff']:.1f} & not measured\\\\")

# ------------------------------------------------------------------ Conference League (Sec. sec:uecl; code/uecl.py)
# Placed last because it compares with the Champions League results above. Outputs: uecl/design.json (Cayley designs
# on Z18 x Z2), uecl/seat.json (the real fields seated on the chosen design, prohibited clashes included) and
# uecl/draws.json (500 draws per field, UEFA's procedure with and without the cap; loaded above as UW).
UF = ["uecl-24-25", "uecl-25-26", "uecl-26-27"]
assert UF == [r_["draw"] for r_ in R if r_["draw"].startswith("uecl")]


def _list(xs):
    """'a, b and c' for a list of strings."""
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


_useasons = f"{_season(UF[0])} to {_season(UF[-1])}"
ud, us = load("uecl/design.json"), load("uecl/seat.json")
ur = {r_["draw"]: r_ for r_ in R if r_["draw"] in UF}
assert sorted(ur) == UF == sorted(us) and set(UW) == {f"{f}|{k_}" for f in UF for k_ in ("uefa", "capped")}
_ufl = {f: fields.load_real(f) for f in UF}
((un, upots, upsize, udeg),) = {(fl_.n, fl_.n_pots, fl_.pot.count(0), 2 * len(e_) // fl_.n) for fl_, e_ in _ufl.values()}
assert (un, upots, upsize, udeg) == (36, 6, 6, 6) and upots * upsize == un and udeg == upots   # one opponent per pot
for f in UF:                                    # all real draws obey (R1) with one opponent per pot, (R2) and (R3)
    assert rules.violations(*_ufl[f], r=1, cap=2) == []
t5 = 5 * 5 // 4                                 # Mantel: at most six matches among five teams without a triangle
claim("uecl format", f"also has {un} teams, but in {WORDS[upots]} pots of {WORDS[upsize]}, and each team plays one "
      f"opponent from every pot, its own included: {WORDS[udeg]} matches, so the match graph is {udeg}-regular with "
      f"{un * udeg // 2} matches")
assert udeg % 2 == 0                            # even degree: an Euler tour of each component orients it evenly
claim("uecl home away", f"gives every team {WORDS[udeg // 2]} home and {WORDS[udeg // 2]} away matches")
claim("uecl rules obeyed", f"The country ban (R2) and the country cap (R3) are unchanged; all {WORDS[len(UF)]} real draws "
      f"obey them")
claim("uecl dense", f"a dense five-team group still has at least {WORDS[t5 + 1]} internal matches")
# a dense five-team group in every real draw; a dense six-team group in all but 2024/25 (D6 = 9 = t_6 there)
assert all(ur[f]["max5"] > t5 for f in UF)
_u6 = [f for f in UF if ur[f]["max6"] <= 6 * 6 // 4]
assert _u6 == ["uecl-24-25"]


def _mlist(sym_, vs_):
    """'$D_5=7$, $7$ and $8$'."""
    return _list([f"${sym_}={vs_[0]}$"] + [f"${v_}$" for v_ in vs_[1:]])


claim("uecl real D", f"the {WORDS[len(UF)]} real draws have {_mlist('D_5', [ur[f]['max5'] for f in UF])} and "
      f"{_mlist('D_6', [ur[f]['max6'] for f in UF])} (Table~\\ref{{tab:real-uecl}}). Each has a dense five-team group, and all "
      f"but the {_season(_u6[0])} draw a dense six-team group")
claim("uecl all dense", f"All {WORDS[len(UF)]} real draws contain dense groups")    # Appendix A, "The real draws"
claim("uecl simulator", f"for the Conference League it draws {WORDS[udeg // upots]} opponent per pot")

# the floor (Proposition prop:uecl): a triangle plus two further opponents of one of its teams, or (no triangle) a
# 4-cycle plus one further opponent; the pigeonhole count uses n = 36
ch = ud["chosen"]
_fl5 = 3 + 2
_nonnb, _into = un - 1 - udeg, udeg * (udeg - 1)  # teams a team does not meet; matches its opponents send to them
assert _into > _nonnb and _fl5 == 4 + 1
assert ch["D5"] == _fl5 == min(c_["D5"] for c_ in ud["classes"])   # attained by the design: the floor is tight
claim("uecl prop", f"Every {udeg}-regular graph on {un} vertices contains five vertices spanning at least "
      f"{WORDS[_fl5]} edges. Hence $D_5(G)\\ge {_fl5}$ for every Conference League draw and design")
claim("uecl proof", f"the five teams span at least $3+2={_fl5}$ matches. Otherwise fix a team $v$. Its {WORDS[udeg]} "
      f"opponents do not play each other, so each has {WORDS[udeg - 1]} matches against the "
      f"${un}-1-{udeg}={_nonnb}$ teams $v$ does not meet: {_into} matches, more than {_nonnb}")
claim("uecl proof end", f"gives five teams with {WORDS[_fl5]} matches")
claim("uecl count", f"The argument needs the count ${_into}>{_nonnb}$, so it holds on {un} vertices, not for "
      f"6-regular graphs in general")
assert cd5 - _fl5 == 1                           # Theorem 1's floor (six, every capped UCL/UEL draw) minus this one
claim("uecl floor lead", f"The analogue of Theorem~\\ref{{thm:floor}} is {WORDS[cd5 - _fl5]} match lower, and the "
      f"design below attains it")
assert t5 == 2 * 3 > _fl5                        # K_{2,3}: the only triangle-free five-team group with six matches
claim("uecl mantel", f"a triangle-free schedule can still have five teams with {WORDS[t5]} matches, and by Mantel's "
      f"theorem such a group is two teams with three common opponents ($K_{{2,3}}$)")

# no circulant on Z36 with residue pots (uecl.py design enumerates all candidate connection sets: none)
assert ud["z36_residue_circulants"] == 0
_fix = [q for q in range(1, upots) if (-q) % upots == q]          # residue classes that negation maps to themselves
_inv36 = [s for s in range(1, un) if 2 * s % un == 0]             # elements of Z36 equal to their own negative
assert _fix == [3] and _inv36 == [18] and _inv36[0] % upots == 0
_sub6 = {frozenset(k_ * j_ % un for j_ in range(un)) for k_ in range(un)}
assert sum(len(h_) == upsize for h_ in _sub6) == 1                # Z36 has one subgroup of order six: <6>
claim("uecl residues", f"a circulant on $\\mathbb{{Z}}_{{{un}}}$ with pots as residues mod {upots}")
claim("uecl subgroup", f"as $\\mathbb{{Z}}_{{{un}}}$ has only one subgroup of order {WORDS[upsize]}, no other split "
      f"into {WORDS[upots]} pots of {WORDS[upsize]} has this property")
claim("uecl no circulant", f"That map takes the residue class {_fix[0]} to itself, so its single element must equal "
      f"its own negative, $2s\\equiv 0 \\pmod{{{un}}}$; the only such $s\\neq0$ is {_inv36[0]}, which lies in residue "
      f"{_inv36[0] % upots}")

# the Cayley design on Z18 x Z2 (uecl.py: ELEMS, add, neg, pot_of)
_m = 1 + max(a_ for a_, _ in uecl.ELEMS)
_k = _m // upsize                                                 # H = <(3,0)> has six elements
assert _m * 2 == un and {b_ for _, b_ in uecl.ELEMS} == {0, 1} and _k == 3
GRP = f"$\\mathbb{{Z}}_{{{_m}}}\\times\\mathbb{{Z}}_2$"
_H = {(_k * j_ % _m, 0) for j_ in range(_m)}
assert len(_H) == upsize and all(uecl.pot_of(g_) == g_[0] % _k + _k * g_[1] for g_ in uecl.ELEMS)
assert all(uecl.pot_of(uecl.add(g_, h_)) == uecl.pot_of(g_) for g_ in uecl.ELEMS for h_ in _H)   # pots = cosets of H
claim("uecl group", f"We take the abelian group {GRP}: positions $(a,b)$ with $a$ modulo {_m} and $b$ modulo 2, "
      f"two rings of {_m}")
# Sec. 6.5, the main-text note: "a Cayley graph on two rings of 18 positions" (Z18 x Z2; the pointer from Sec. 5.2,
# claim "uecl group (2.5)", was cut in the polish phase)
claim("uecl note rings", f"a Cayley graph on two rings of {_m} positions does")
assert all(len({a_ for a_, b_ in uecl.ELEMS if uecl.pot_of((a_, b_)) == q}) == _m // _k for q in range(upots))
claim("uecl pots", f"The pots are the {WORDS[upots]} cosets of $H=\\langle({_k},0)\\rangle$, each made of every "
      f"{ {3: 'third'}[_k]} position of one ring and labelled by $(a \\bmod {_k}, b)$")
_Sp = [(1, 0), (_m - 1, 0), (2, 1), (_m - 2, 1), (_m // 2, 0), (_m // 2, 1)]   # the order of the text
assert set(_Sp) == {tuple(s_) for s_ in ud["old_draft_S"]} == set(uecl.OLD_DRAFT_S)
assert all(sorted(uecl.pot_of(uecl.add(g_, s_)) for s_ in _Sp) == list(range(upots)) for g_ in uecl.ELEMS)
claim("uecl S", "$S=\\{" + ",".join(f"({a_},{b_})" for a_, b_ in _Sp) + "\\}$, the team at $(a,b)$ plays "
      f"$(a\\pm1,b)$ on its ring, $(a\\pm2,b+1)$ on the other ring, and the positions opposite it on both rings, "
      f"$(a+{_m // 2},b)$ and $(a+{_m // 2},b+1)$: one opponent in each pot")
_inv = [g_ for g_ in uecl.ELEMS if g_ != (0, 0) and uecl.neg(g_) == g_]
assert len(_inv) == 3 and len(_inv36) == 1                        # what Z36 lacks
claim("uecl involutions", f"This group has {WORDS[len(_inv)]} elements equal to their own negative, "
      + ", ".join(f"$({a_},{b_})$" for a_, b_ in _inv[:-1]) + f" and $({_inv[-1][0]},{_inv[-1][1]})$")
# counting the connection sets: negation permutes the pots; a pot it fixes needs an element equal to its own negative,
# and in a pair of pots it swaps the element of one pot fixes the other
_npot = {uecl.pot_of(g_): uecl.pot_of(uecl.neg(g_)) for g_ in uecl.ELEMS}
assert all(_npot[uecl.pot_of(g_)] == uecl.pot_of(uecl.neg(g_)) for g_ in uecl.ELEMS)     # well defined on the pots
_self = [q for q in range(upots) if _npot[q] == q]
_swap = {tuple(sorted((q, _npot[q]))) for q in range(upots) if _npot[q] != q}
_choice = sorted([sum(uecl.pot_of(g_) == q for g_ in _inv) for q in _self] + [upsize] * len(_swap))
assert math.prod(_choice) == ud["connection_sets"] == len(uecl.connection_sets())
assert [g_ for g_ in _inv if uecl.pot_of(g_) == uecl.pot_of((0, 0))] == [(_m // 2, 0)]
assert [g_ for g_ in _inv if uecl.pot_of(g_) == uecl.pot_of((0, 1))] == [(0, 1), (_m // 2, 1)]
claim("uecl connection sets", f"leave {ud['connection_sets']} connection sets")
claim("uecl connection sets (footnote)", "There are $" + "\\cdot".join(map(str, _choice)) + f"$ of them: a pot that "
      f"negation maps to itself needs an element equal to its own negative, so $H$ admits only $({_m // 2},0)$ and the "
      f"pot of $(0,1)$ admits $(0,1)$ or $({_m // 2},1)$; in each of the {WORDS[len(_swap)]} pairs of pots that "
      f"negation swaps, any of the {WORDS[upsize]} elements of one pot can be chosen")
_cls = ud["classes"]
assert len(_cls) == ud["trifree_connected_nonbipartite_classes"]
assert all(c_["triangles"] == 0 and c_["connected"] and not c_["bipartite"] for c_ in _cls)
_at = sorted(c_["at_D5"] for c_ in _cls if c_["D5"] == ch["D5"])
assert len(_at) == 2 and ch["at_D5"] == _at[0] < _at[1]
claim("uecl classes", f"The triangle-free, connected and non-bipartite graphs among them form {WORDS[len(_cls)]} "
      f"isomorphism classes")
claim("uecl two classes", f"{WORDS[len(_at)].capitalize()} classes reach $D_5={ch['D5']}$; $S$ is the one with fewer "
      f"five-team groups at {WORDS[ch['D5']]} matches ({thou(_at[0])} against {thou(_at[1])}), and it has "
      f"$D_6={ch['D6']}$")
# recomputed from the matches of the chosen design: triangle-free, D5 and D6 as stored, at most two common opponents
_E = uecl.cayley_edges([tuple(s_) for s_ in ch["S"]])
_A = clusters.adjacency(un, _E)
_A2 = _A.astype(np.int64) @ _A.astype(np.int64)
np.fill_diagonal(_A2, 0)
assert len(_E) == un * udeg // 2 and clusters.triangles(_A) == ch["triangles"] == 0
assert int(clusters.internal_edges(_A, 5).max()) == ch["D5"] and int(clusters.max_density(_A, 6)) == ch["D6"]
assert _A2.max() == 2 and 2 * 3 > ch["D5"]                        # K_{2,3} would put six matches on five teams
claim("uecl no K23", f"$D_5={ch['D5']}$ means no two teams share three opponents")
# footnote: the stored representative is the image of the text's S under phi(a, b) = (a + 9b, b), an automorphism
# of Z18 x Z2 that maps every pot to itself (so the seating, computed on the representative, holds for S)
_phi = {g_: ((g_[0] + (_m // 2) * g_[1]) % _m, g_[1]) for g_ in uecl.ELEMS}
assert sorted(_phi.values()) == sorted(uecl.ELEMS)
assert all(_phi[uecl.add(g_, h_)] == uecl.add(_phi[g_], _phi[h_]) for g_ in uecl.ELEMS for h_ in uecl.ELEMS)
assert all(uecl.pot_of(_phi[g_]) == uecl.pot_of(g_) for g_ in uecl.ELEMS)
assert {_phi[s_] for s_ in _Sp} == {tuple(s_) for s_ in ch["S"]} and ud["chosen_is_old_draft_class"]
assert all(ud["old_draft_metrics"][k_] == ch[k_] for k_ in ("D5", "at_D5", "D6", "triangles", "four_cycles"))
claim("uecl footnote", "stores the equivalent set $\\{" + ",".join(f"({a_},{b_})" for a_, b_ in
                                                                    sorted(tuple(s_) for s_ in ch["S"]))
      + f"\\}}$, the image of $S$ under the automorphism $(a,b)\\mapsto(a+{_m // 2}b,b)$, which maps every pot to "
      f"itself")

# seating (uecl.py seat): all three real fields on the chosen design, cap 2, UEFA's prohibited clashes (uecl.BANNED) as
# constraints. Checked again here from the stored assignment and the design's matches.
_ban = {frozenset(p_) for p_ in uecl.BANNED}
_inplay = {}                                                       # fields in which a prohibited pair could meet
for f in UF:
    s_, (fl_, _) = us[f], _ufl[f]
    assert s_["status"] in ("FEASIBLE", "OPTIMAL") and s_["violations"] == 0 and s_["banned_clashes"] == 0
    assert s_["D5"] == ch["D5"] and s_["triangles"] == 0
    _pos = {tuple(p_): fl_.names.index(t_) for t_, p_ in s_["assignment"].items()}
    assert len(_pos) == un and sorted(_pos.values()) == list(range(un))
    _mp = [(_pos[uecl.ELEMS[u_]], _pos[uecl.ELEMS[v_]]) for u_, v_ in _E]
    assert rules.violations(fl_, _mp, r=1, cap=2) == []              # (R1)-(R3), country cap two
    _an = [fl_.assoc_names[a_] for a_ in fl_.assoc]
    _inplay[f] = any(set(p_) <= set(_an) for p_ in uecl.BANNED)    # a prohibited pair is in play in this field
    assert not any(frozenset((_an[a_], _an[b_])) in _ban for a_, b_ in _mp)   # ... and never meets
    assert all(len({uecl.pot_of(g_) for g_, t_ in _pos.items() if fl_.pot[t_] == q}) == 1 for q in range(upots))
    assert s_["max_assoc"] == max(fl_.assoc_sizes().values()) and s_["associations"] == len(fl_.assoc_sizes())
_uas = sorted({us[f]["associations"] for f in UF})
_umax = [us[f]["max_assoc"] for f in UF]
assert len(_uas) == 2 and _uas[1] == _uas[0] + 1 and _umax[0] < _umax[1] == _umax[2]
assert [_inplay[f] for f in UF] == [False, True, True]             # none in the 2024/25 field
claim("uecl seating", f"teams of all {WORDS[len(UF)]} real fields ({_useasons}) on the design under the draw rules, "
      f"including UEFA's prohibited clashes: (R1)--(R3) with the country cap at two and no prohibited pair, each pot of "
      f"the design taking one UEFA pot. The fields have {_uas[0]} or {_uas[1]} associations; the largest has "
      f"{WORDS[_umax[0]]} clubs in {_season(UF[0])} and {WORDS[_umax[1]]} in the other {WORDS[len(UF) - 1]} seasons, and "
      f"only the later {WORDS[sum(_inplay.values())]} fields contain a prohibited pair")
# every real field seats (asserted above): Sec. 6.5, Appendix A's lead, Table 4 and recommendation 3
claim("uecl note seats", f"It fits all {WORDS[len(UF)]} real fields under the draw rules, including UEFA's prohibited "
      f"clashes")
claim("uecl lead seats", f"and fits all {WORDS[len(UF)]} real fields under the draw rules")
claim("uecl table seats", f"Fits all {WORDS[len(UF)]} real fields under the draw rules & --- & --- & yes")
claim("uecl recommend condition", f"No condition: it fits the draw rules for all {WORDS[len(UF)]} real fields")
claim("uecl recommend effect", f"and all {WORDS[len(UF)]} real fields fit under the draw rules, including UEFA's "
      f"prohibited clashes")

# simulated draws (uecl.py draws): UEFA's procedure and the capped draw, the same number of draws in all four runs
(nd,) = {v_["draws"] for v_ in UW.values()}
assert all(v_["failed"] == 0 and len(v_["N57_list"]) == nd for v_ in UW.values())
_U, _C = [UW[f"{f}|uefa"] for f in UF], [UW[f"{f}|capped"] for f in UF]


def _span(rows, key):
    """Smallest and largest value drawn, pooled over the runs."""
    ks = sorted({int(k_) for r_ in rows for k_, c_ in r_[key].items() if c_ > 0})
    return ks[0], ks[-1]


ud5, ud6, cu5, cu6 = _span(_U, "D5_dist"), _span(_U, "D6_dist"), _span(_C, "D5_dist"), _span(_C, "D6_dist")
assert all(r_["D5_dist"] == {str(cu5[0]): nd} for r_ in _C) and cu5[0] == cu5[1]      # D5 = 6 in every capped draw
assert {int(k_) for r_ in _C for k_ in r_["D6_dist"]} == {cu6[0], cu6[1]} == {cu6[0], cu6[0] + 1}   # "8 or 9"
assert cu5[0] > ch["D5"] and cu6[0] > ch["D6"]                    # the design is strictly sparser than every capped draw
assert cu5[0] == t5                                                # the capped draw sits at Mantel's bound, t_5 = 6
assert all(r_["p_N57_pos"] == 0 and r_["tri_mean"] == 0 and max(r_["N57_list"]) == 0 for r_ in _C)
assert all(abs(np.mean(r_["N57_list"]) - r_["N57_mean"]) < 1e-9 for r_ in _U + _C)
assert all(abs(np.mean([n_ > 0 for n_ in r_["N57_list"]]) - r_["p_N57_pos"]) < 1e-12 for r_ in _U)
_dense = sum(n_ > 0 for r_ in _U for n_ in r_["N57_list"])         # UEFA draws with a dense five-team group
_tri = round(float(np.mean([r_["tri_mean"] for r_ in _U])))
assert all(ud5[0] <= ur[f]["max5"] <= ud5[1] and ud6[0] <= ur[f]["max6"] <= ud6[1] for f in UF)   # in the range
# Appendix A: the ranges of D5 and D6 and the triangles are in Table 7; the text keeps the count of UEFA draws with a
# dense group, which the table gives only as a range of shares
claim("uecl draws", f"Over {nd} draws of each real field, UEFA's procedure produces a dense five-team group in "
      f"{thou(_dense)} of the {thou(len(UF) * nd)} draws; the capped draw never fails and never produces one, but stops at "
      f"$D_5={cu5[0]}$")
# where the real draws sit: the share of simulated draws with no more dense five-team groups (as in Table 1)
for f, r_ in zip(UF, _U):
    assert r_["real_N57"] == ur[f]["n5_dense"]
    assert abs(np.mean([n_ <= r_["real_N57"] for n_ in r_["N57_list"]]) - r_["real_pct_le"]) < 1e-12
_pc = [ordinal(pctile(r_["real_pct_le"])) for r_ in _U]
_hi = max(range(len(UF)), key=lambda i_: _U[i_]["real_pct_le"])
_more = sum(n_ > _U[_hi]["real_N57"] for n_ in _U[_hi]["N57_list"])
assert _more == 1 and _U[_hi]["real_pct_le"] > max(r_["sim_pct_le"] for r_ in sims)   # above every UCL/UEL draw
assert UF[_hi] == UF[-1] and all(r_["real_pct_le"] < 0.95 for i_, r_ in enumerate(_U) if i_ != _hi)  # the others: not
assert all(ud5[0] <= ur[f]["max5"] <= ud5[1] and ud6[0] <= ur[f]["max6"] <= ud6[1] for f in UF)   # in the range
claim("uecl real vs sim", f"The {WORDS[len(UF)]} draws' $D_5$ and $D_6$ lie in UEFA's simulated range, and their "
      f"dense-group counts sit at the {_list(_pc)} percentiles of the simulated draws ({_useasons}). The first "
      f"{WORDS[len(UF) - 1]} are not unusual, like the Champions and Europa League draws, which sit between the "
      f"{round(100 * min(r['sim_pct_le'] for r in sims))}th and {round(100 * max(r['sim_pct_le'] for r in sims))}th "
      f"percentiles (Table~\\ref{{tab:real}} in Section~\\ref{{sec:typical}}). The {_season(UF[_hi])} draw is: only {WORDS[_more]} of the {nd} "
      f"simulated draws of its field has more")
claim("table 1 uecl draws", f"UEFA's procedure ({nd} for the Conference League)")
claim("table 1 uecl floor", f"its floor is $D_5={_fl5}$ (Appendix~\\ref{{sec:uecl}})")
# Table tab:uecl, row by row, and its caption


def _p1(x):
    s_ = f"{100 * x:.1f}"
    return s_[:-2] if s_.endswith(".0") else s_


_pp = sorted(r_["p_N57_pos"] for r_ in _U)
assert ch["D5"] <= t5 and ch["triangles"] == 0                     # the design: no dense group, no triangle
claim("uecl table caption", f"{nd} draws of each of the {WORDS[len(UF)]} real fields ({_useasons}); $D_5$ and "
      f"$D_6$: range over all {thou(len(UF) * nd)} draws; draws with a dense group: range over the "
      f"{WORDS[len(UF)]} fields")
claim("uecl table floor", f"The floor is $D_5={_fl5}$ (Proposition~\\ref{{prop:uecl}})")
claim("uecl table D5", f"Densest five-team group, $D_5$ & {ud5[0]}--{ud5[1]} & {cu5[0]} & {ch['D5']}\\\\")
claim("uecl table D6", f"Densest six-team group, $D_6$ & {ud6[0]}--{ud6[1]} & {cu6[0]}--{cu6[1]} & {ch['D6']}\\\\")
claim("uecl table dense", f"Draws with a dense five-team group & {_p1(_pp[0])}--{_p1(_pp[-1])}\\% & 0\\% & 0\\% (any "
      f"assignment of clubs)\\\\")
claim("uecl table triangles", f"Triangles per draw (mean) & {_tri} & 0 & {ch['triangles']}\\\\")
# abstract, Introduction, the main-text note (Sec. 6.5), Appendix A's lead, Conclusion and Limitations. The abstract
# states the Conference League result without numbers since the polish phase (claims "uecl abstract", "uecl abstract
# capped", "uecl box", "uecl box design" and "terms uecl floor" cut with the box and the glossary)
assert cu5[0] - _fl5 == 1 and t5 - _fl5 == 1                       # one fewer than the capped draw (and its bound t_5)
claim("uecl note", f"The Conference League's league phase has {WORDS[upots]} pots of {WORDS[upsize]} and "
      f"{WORDS[udeg]} matches per team, so its floor is lower: some five teams always share {WORDS[_fl5]} matches")
claim("uecl note floor", f"keeps every five-team group at the floor of {WORDS[_fl5]}, one match below the capped draw, "
      f"which reaches {WORDS[cu5[0]]}")
claim("uecl lead", f"attains the floor of {WORDS[_fl5]} matches, one fewer than the capped draw")
claim("uecl conclusion", f"Every five-team group stays at the floor of {WORDS[_fl5]} matches, one fewer than the "
      f"capped draw reaches")                                                       # Sec. 7, recommendation 3
claim("uecl recommend eval", f"{WORDS[len(UF)]} fields and {nd} simulated draws of each")
# Table 1: the floors, and Table 6's takeaway
claim("uecl table takeaway", f"beats the capped draw by {WORDS[cu5[0] - ch['D5']]} match in the densest five-team group")
# the second half of the scope bullet (the UECL format, one design seated, 500 draws per field) was cut in the final
# polish: Sec. 6.5 and recommendation 3 state it ("uecl note", "uecl recommend eval")

# ------------------------------------------------------------------ additions (2026-11-26)
# Empirical details of the real draws (code/empirical.py: Sec. 3.1, Table 1, Sec. 3.3 and Table 3), the
# Cayley designs on all groups of order 36 (code/uecl.py groups: Sec. 3.7) and the deployment of the fixed designs
# (code/deploy.py: Sec. sec:deploy, Figure fig:cap3, Conclusion and Limitations).


def tx(s):
    """A club label as printed in the paper (data/draws labels; Atl\\'etico with a LaTeX accent, as in Table 2)."""
    return s.replace("é", "\\'e")


def _and(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]



# ---- the named densest groups (empirical.py named), Sec. 3.1
NM = load("empirical/named.json")
assert NM["mismatches"] == [] and all(c_["ok"] for c_ in NM["checks"])
_n5, _n6 = ({f: NM["draws"][f][k_] for f in NM["draws"]} for k_ in ("5", "6"))
assert all(_n5[r_["draw"]]["max_internal"] == r_["max5"] and _n6[r_["draw"]]["max_internal"] == r_["max6"] for r_ in R)
_col = {7: "n5_ge7", 8: "n5_ge8", 9: "n5_eq9"}           # the groups at the maximum: Table 1's N_{5,m}, m = D5
assert all(_n5[f]["n_tied"] == EC[f][_col[_n5[f]["max_internal"]]] for f in _n5)
_ng = {}
for f in ("ucl-24-25", "uel-24-25"):
    chk_ = next(c_ for c_ in NM["checks"] if c_["draw"] == f)
    g_ = next(x_ for x_ in _n5[f]["groups"] if sorted(x_["teams"]) == sorted(chk_["blog_group"]))
    assert g_["internal"] == _n5[f]["max_internal"] == 9 and len(g_["missing_pairs"]) == 1 and chk_["among_densest"]
    _ng[f] = g_
_ml = {f: "--".join(tx(t_) for t_ in _ng[f]["missing_pairs"][0]) for f in _ng}
claim("named 2024/25", f"In the 2024/25 Champions League, {_and(map(tx, _ng['ucl-24-25']['teams']))} met "
      f"in {WORDS[9]} of their {WORDS[10]} pairings")
# the tied nine-match groups of each 2024/25 draw lie inside its unique densest six-team group (12 of 15 matches)
for f in _ng:
    (six_,) = _n6[f]["groups"]
    assert _n6[f]["n_tied"] == 1 and all(set(x_["teams"]) <= set(six_["teams"]) for x_ in _n5[f]["groups"])
(_m6,) = {_n6[f]["max_internal"] for f in _ng}
# the tie counts (two and one further nine-match groups) left the prose in the polish phase; still checked here
assert (_n5["ucl-24-25"]["n_tied"], _n5["uel-24-25"]["n_tied"]) == (3, 2)
claim("named ties", f"the nine-match groups tie with others and all lie inside one six-team "
      f"group with {_m6} of its {math.comb(6, 2)} possible matches")
# the other two groups named in the blog (2025/26 UEL and UECL): each one of several groups at its draw's maximum
_nb5 = {c_["draw"]: c_ for c_ in NM["checks"] if c_["draw"] in ("uel-25-26", "uecl-25-26")}
assert all(c_["among_densest"] and c_["actual_internal"] == _n5[f]["max_internal"] and c_["n_tied_at_max"] ==
           _n5[f]["n_tied"] > 1 for f, c_ in _nb5.items())
claim("named 2025/26 uecl", f"in the 2025/26 draw, {_and(map(tx, _nb5['uecl-25-26']['blog_group']))} are one of "
      f"{_nb5['uecl-25-26']['n_tied_at_max']} groups with {WORDS[_nb5['uecl-25-26']['actual_internal']]} matches")  # App. A
# only the 2025/26 Champions League group is the unique densest; its one missing pair, in the order of Table 2
assert [f for f in _n5 if _n5[f]["n_tied"] == 1] == ["ucl-25-26"] and NM["ucl_25_26_confirmed"]["unique"]
(_g2c,) = _n5["ucl-25-26"]["groups"]
assert sorted(_g2c["teams"]) == sorted(_lab[t_] for t_ in G2["teams"]) and _g2c["internal"] == G2["internal"]
(_mp,) = _g2c["missing_pairs"]
_mp = sorted(_mp, key=[_lab[t_] for t_ in G2["teams"]].index)
claim("named unique", "The 2025/26 Champions League group is the only densest group not tied with another")
# Introduction: the example group, its nine pairings and the one that is missing
claim("intro example", f"met in {WORDS[G2['internal']]} of their {WORDS[math.comb(5, 2)]} possible pairings; only "
      f"{_mp[0]} and {_mp[1]} did not meet")
# Figure 1's caption: make_figures.fig_rings draws the pairs of the densest group that do not meet as dashed lines
claim("rings caption", f"the five highlighted clubs meet in {WORDS[G2['internal']]} of their {WORDS[math.comb(5, 2)]} "
      f"possible pairings (dashed: {_mp[0]}--{_mp[1]}, the pairing that did not take place)")
assert [r_["max5"] for r_ in R if r_["draw"] == "ucl-25-26"] == [G2["internal"]]            # D_5 of the 2025/26 draw is exactly 9
claim("example e(S)", f"$e(S)={G2['internal']}$ of a possible {math.comb(5, 2)}, which is maximum over $G$, so $D_5(G)={G2['internal']}$")  # Sec. 2
claim("example (2.2)", f"Five teams have $\\binom{{5}}{{2}}={math.comb(5, 2)}$ possible pairings, and the 2025/26 group of the "
      f"Introduction (Figure~\\ref{{fig:rings-a}}) played {WORDS[G2['internal']]}")
# Table 1 shows the counts the earlier sentence quoted (claim "named counts", cut in the polish phase): the 2025/26
# Champions League has the most five-team groups with eight or more matches, and six draws a four-team clique
_ge8 = max(EC.values(), key=lambda r_: r_["n5_ge8"])
assert _ge8["draw"] == "ucl-25-26" and sum(r_["n5_ge8"] == _ge8["n5_ge8"] for r_ in EC.values()) == 1
claim("table full takeaway", "the 2025/26 Champions League draw has the most five-team groups with eight or more "
      "matches")                                                                  # caption of Table realfull
assert sum(r_["n4_eq6"] > 0 for r_ in EC.values()) == 6

# ---- what became of the two groups (empirical.py outcomes), Sec. 3.3 "Real seasons"
from implications import standings, load_draw  # noqa: E402
OC = load("empirical/outcomes.json")
assert all(c_["ok"] for c_ in OC["checks"]) and sorted(OC["seasons"]) == sorted(COMPLETED)
_oc = {"ucl-24-25": OC["seasons"]["ucl-24-25"]["blog_group"], "ucl-25-26": OC["seasons"]["ucl-25-26"]["groups"][0]}
assert sorted(_oc["ucl-24-25"]["teams"]) == sorted(_ng["ucl-24-25"]["teams"])
assert sorted(_oc["ucl-25-26"]["teams"]) == sorted(_g2c["teams"]) and OC["seasons"]["ucl-25-26"]["n_tied"] == 1
_fin = {}
for f, g_ in _oc.items():
    d_ = load_draw(f)                                         # the final table, recomputed from the results
    lbl = {x_["id"]: x_["label"] for x_ in d_["nodes"]}
    rank_ = {lbl[t_]: i_ + 1 for i_, t_ in enumerate(standings(d_))}
    assert all(rank_[t_] == g_["ranks"][t_] for t_ in g_["teams"]) and len(rank_) == 36
    up_ = sorted((t_ for t_ in g_["teams"] if rank_[t_] <= th["top"]), key=rank_.get)
    out_ = sorted((t_ for t_ in g_["teams"] if rank_[t_] > th["top"]), key=rank_.get)
    assert sorted(up_) == sorted(g_["top24"]) and sorted(out_) == sorted(g_["missed"]) and 0 < len(out_) < 5
    # names only, by final rank (the ranks left the prose in the polish phase, except the last qualifier's of 2025/26)
    _fin[f] = [_and(tx(t_) for t_ in xs_) for xs_ in (up_, out_)] + [up_[-1], rank_[up_[-1]]]
assert _fin["ucl-25-26"][3] == th["top"]                     # Benfica: 24th, the last place that keeps a team in
claim("outcomes", f"Neither the 2024/25 group of Section~\\ref{{sec:typical}} ({_fin['ucl-24-25'][1]} missed the top {th['top']}; "
      f"{_fin['ucl-24-25'][0]} reached it) nor the 2025/26 group ({_fin['ucl-25-26'][1]} missed it; "
      f"{_fin['ucl-25-26'][0]} reached it) advanced together")
claim("outcomes average", f"which is the usual outcome: in every season only about {round(100 * th['top_share'])}\\% of "
      f"all five-team groups do")

# ---- the 2026/27 forward look (empirical.py predictions), Sec. 3.3 and Table tab:next
PR = load("empirical/predictions.json")
assert PR["any_2026_27_results"] is False and all(r_["scored"] == 0 for r_ in PR["results"].values())
# (no 2026/27 results yet, asserted above: Sec. 4.2 states what to watch, not a prediction to be checked; claim "next
# no results" cut in polish iteration 2)
NX = PR["draws"]
_rd6 = {r_["draw"]: r_["max6"] for r_ in R}
assert all(NX[f]["max_internal"] == _rd6[f] == 11 and NX[f]["of"] == math.comb(6, 2) for f in NX)
assert all(len(NX[f]["groups"]) == NX[f]["n_groups"] == _n6[f]["n_tied"] for f in NX)    # every group at the maximum
_bal = {f: [g_ for g_ in NX[f]["groups"] if g_["kind"] == "balanced"] for f in NX}
_wl = {f: [g_ for g_ in NX[f]["groups"] if g_["kind"] != "balanced"] for f in NX}
assert all(g_["ratio"] <= PR["balance_ratio"] for f in NX for g_ in _bal[f])
assert all(g_["ratio"] > PR["balance_ratio"] for f in NX for g_ in _wl[f])
for g_ in NX["ucl-26-27"]["groups"] + NX["uel-26-27"]["groups"] + NX["uecl-26-27"]["groups"]:
    assert abs(g_["ratio"] - max(g_["coef"].values()) / min(g_["coef"].values())) < 1e-12
    assert g_["weakest"] == min(g_["coef"], key=g_["coef"].get) and g_["internal"] == 11
UB = _bal["ucl-26-27"]
assert len(UB) == NX["ucl-26-27"]["n_balanced"] == 2
assert all(c_["ok"] for c_ in PR["draft_checks"] if "group" in c_)       # the earlier draft's two groups, re-derived
claim("next ucl", f"The 2026/27 Champions League draw has {WORDS[NX['ucl-26-27']['n_groups']]} six-team groups with "
      f"{NX['ucl-26-27']['max_internal']} of their {NX['ucl-26-27']['of']} possible matches, its maximum. "
      f"{WORDS[len(UB)].capitalize()} are balanced in strength, the strongest member's UEFA club coefficient being "
      f"at most {PR['balance_ratio']} times the weakest's: {_and(map(tx, UB[0]['teams']))}; and "
      f"{_and(map(tx, UB[1]['teams']))}")
# the anatomy of the three weakest members, checked against the draw itself
_fn, _fe = fields.load_real("ucl-26-27")
_nb = defaultdict(set)
for u_, v_ in _fe:
    _nb[_fn.names[u_]].add(_fn.names[v_])
    _nb[_fn.names[v_]].add(_fn.names[u_])
for g_ in UB:
    by_ = sorted(g_["teams"], key=lambda t_: -g_["coef"][t_])
    assert g_["strong3"] == by_[:3] and [w_["team"] for w_ in g_["weak3"]] == by_[3:]
    for w_ in g_["weak3"]:
        assert set(w_["internal_opponents"]) == _nb[w_["team"]] & set(g_["teams"])
        assert set(w_["external_opponents"]) == _nb[w_["team"]] - set(g_["teams"]) and len(_nb[w_["team"]]) == 8
        assert set(w_["internal_strong"]) == set(w_["internal_opponents"]) & set(g_["strong3"])
_ns = sorted({len(w_["internal_strong"]) for g_ in UB for w_ in g_["weak3"]})
_ni = sorted({len(w_["internal_opponents"]) for g_ in UB for w_ in g_["weak3"]})
claim("next takeaway", f"the weakest members play {WORDS[_ni[0]]} or {WORDS[_ni[-1]]} of their {WORDS[8]} matches "
      f"inside the group")                                                         # caption of Table next
# model (a) for six median-strength teams at the groups' density (mechanism.json, Figure 3)
_m11 = NX["ucl-26-27"]["max_internal"]
assert c6[_m11, 0] == _m11 and 0.45 < c6[_m11, 1] / c6[0, 1] < 0.6           # "roughly halve"
# (6.4% against 12.1% with none; the percentages left the prose in the polish phase, "roughly halve" is asserted above)
claim("next model a", f"In model (a), {_m11} internal matches roughly halve the probability that six median-strength "
      f"teams all reach the top {th['top']}")
claim("next caption", f"The {WORDS[len(UB)]} balanced six-team groups with {_m11} of {NX['ucl-26-27']['of']} possible "
      f"matches in the 2026/27 Champions League draw (coefficient ratios {UB[0]['ratio']:.2f} and "
      f"{UB[1]['ratio']:.2f}). For their {WORDS[3]} weakest members by UEFA club coefficient: the opponents inside the "
      f"group ({WORDS[3]} strongest; others) and outside it")
for i_, g_ in enumerate(UB):
    claim(f"next table group {i_}", f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{With {_and(map(tx, g_['strong3']))}:}}}}\\\\")
    for w_ in g_["weak3"]:
        claim(f"next table {w_['team']}", f"{tx(w_['team'])} & {', '.join(map(tx, w_['internal_strong']))}; "
              f"{', '.join(map(tx, w_['internal_weak']))} & {', '.join(map(tx, w_['external_opponents']))}\\\\")
EB, EW = _bal["uel-26-27"], _wl["uel-26-27"]
assert len(EB) == 2 and all(PR["balance_ratio"] - g_["ratio"] < 0.1 for g_ in EB)     # balanced "only just"
claim("next uel", f"The 2026/27 Europa League draw has {WORDS[NX['uel-26-27']['n_groups']]} six-team groups at "
      f"{NX['uel-26-27']['max_internal']} of {NX['uel-26-27']['of']}, {WORDS[len(EB)]} of them balanced only just "
      f"(coefficient ratios {EB[0]['ratio']:.2f} and {EB[1]['ratio']:.2f}) and {WORDS[len(EW)]} not "
      f"({min(g_['ratio'] for g_ in EW):.2f} to {max(g_['ratio'] for g_ in EW):.2f})")
(CG,) = NX["uecl-26-27"]["groups"]
_cs = sorted(CG["coef"].values())
assert CG["kind"] != "balanced" and _cs[1] / _cs[0] > 2                     # "by far the weakest"
claim("next uecl", f"The Conference League draw has {WORDS[NX['uecl-26-27']['n_groups']]}, "
      f"{_and(map(tx, CG['teams']))}, in which {tx(CG['weakest'])} is by far the weakest club (ratio "
      f"{CG['ratio']:.1f})")

# ---- Cayley designs on all groups of order 36 (uecl.py groups), Sec. 3.7
GR = load("uecl/groups.json")
_gs = {g_["group"]: g_ for g_ in GR["groups"]}
_su = {s_["group"]: s_ for s_ in GR["summary"]}
assert GR["criterion_verified"] and GR["invariants_distinct"] and GR["design_check"]["ok"]
assert len(GR["all_14_groups_constructed"]) == len(GR["groups_covered"]) == len(_gs) == 14
assert all(row_["criterion"] == (row_["connection_sets"] > 0) and row_["connection_sets"] ==
           row_["connection_sets_formula"] for g_ in _gs.values() for row_ in g_["per_H"])
_none6 = [g_ for g_ in _gs if _su[g_]["normal_H6"] == 0]
_single = [g_ for g_ in _gs if _gs[g_]["involutions"] == 1]
_works = [g_ for g_ in _gs if _su[g_]["connection_sets"] > 0]
assert sorted(_none6 + _single + _works) == sorted(_gs) and not set(_none6) & set(_single)
assert all(_su[g_]["normal_H6"] > 0 and _su[g_]["connection_sets"] == 0 for g_ in _single)   # fail, as argued
assert all(_su[g_]["valid_sets"] > 0 and _gs[g_]["exists_valid_design"] for g_ in _works)
_ab = [g_ for g_ in _single if _gs[g_]["invariants"]["abelian"]]
assert sorted(_ab) == ["Z12xZ3", "Z36"] and _gs["Z36"]["desc"] == "Z36"
TEXG = {"Z36": "$\\mathbb{Z}_{36}$", "Z12xZ3": "$\\mathbb{Z}_{12}\\times\\mathbb{Z}_3$",
        "Z18xZ2": "$\\mathbb{Z}_{18}\\times\\mathbb{Z}_2$", "D18": f"the dihedral group of order {un}",
        "S3xS3": "$S_3\\times S_3$", "Z6xS3": "$\\mathbb{Z}_6\\times S_3$"}
assert "dihedral of order 36" in _gs["D18"]["desc"]
claim("groups setup", f"A Cayley graph of a group $G$ of order {un} joins each element $x$ to $xs$")
claim("groups pots", f"Take as pots the {WORDS[upots]} cosets of a normal subgroup $H$ of order {WORDS[upsize]}, as "
      f"the residues mod {upots} are for $\\mathbb{{Z}}_{{{un}}}$")
claim("groups count", f"times {WORDS[upsize]} for each pair of cosets that inversion swaps. For $\\mathbb{{Z}}_{{{un}}}$ it "
      f"gives the argument above. More generally, a group with a single involution has it in every subgroup of order "
      f"{WORDS[upsize]}, hence in $H$")
claim("groups all", f"We constructed all {len(_gs)} groups of order {un} and checked every normal subgroup of order "
      f"{WORDS[upsize]}, confirming the criterion by exhaustive search. {WORDS[len(_none6)].capitalize()} groups have no "
      f"normal subgroup of order {WORDS[upsize]} and {WORDS[len(_single)]} have a single involution ("
      f"{TEXG['Z36']}, {TEXG['Z12xZ3']} and {WORDS[len(_single) - len(_ab)]} non-abelian groups), so none of these "
      f"{WORDS[len(_none6) + len(_single)]} admits a design. The other {WORDS[len(_works)]} do")
_at5 = [c_ for c_ in GR["cross_group"] if c_["D5"] == GR["best_D5_overall"]]
_g5 = sorted({x_ for c_ in _at5 for x_ in c_["groups"]}, key=list(TEXG).index)
_rest = [g_ for g_ in _works if _su[g_]["best_D5"] > GR["best_D5_overall"]]
assert GR["best_D5_overall"] == ch["D5"] == _fl5 and sorted(_g5 + _rest) == sorted(_works)
assert all(_su[g_]["best_D5"] == _fl5 + 1 for g_ in _rest)
claim("groups best", f"among these the smallest $D_5$ is {WORDS[_fl5]}, the floor of Proposition~\\ref{{prop:uecl}}, "
      f"reached by {WORDS[len(_at5)]} non-isomorphic graphs from {_and(TEXG[g_] for g_ in _g5)}, while the other "
      f"{WORDS[len(_rest)]} groups reach only {WORDS[_fl5 + 1]}")
# the chosen design is one of them (the class with 2,304 groups at five matches, in Z18 x Z2 with H = <(3,0)>), and
# the fewest five-team groups at the floor over all groups belong to a single class on Z6 x S3
_cls5 = [(g_, c_) for g_, x_ in _gs.items() for row_ in x_["per_H"] for c_ in row_["class_list"] if c_["D5"] == _fl5]
assert any(g_ == "Z18xZ2" and c_["at_D5"] == ch["at_D5"] for g_, c_ in _cls5)
_sp = min(c_["at_D5"] for _, c_ in _cls5)
assert {g_ for g_, c_ in _cls5 if c_["at_D5"] == _sp} == {"Z6xS3"} and _sp < ch["at_D5"]
claim("groups sparsest", f"Over all {WORDS[len(_works)]} groups, one design on {TEXG['Z6xS3']} has fewer still "
      f"({thou(_sp)})")
# (the abstract and the box no longer quote the group classification: claims "groups abstract" and "groups box" cut
# when the Conference League moved to Appendix A; the result is claimed above, "groups all" and "groups best")
assert "Z36" not in _works and len(_works) == 6 and len(_gs) == 14

# ---- deployment of the fixed design (deploy.py), Sec. sec:deploy
import deploy  # noqa: E402
from itertools import permutations  # noqa: E402
# the draw ceremony on C36(1,4,10,17): 1,000 draws per UCL/UEL field
CE = load("deploy/ceremony.json")
F6 = U + ["uel-24-25", "uel-25-26", "uel-26-27"]
assert sorted(CE["fields"]) == sorted(F6) and CE["deadlocks_total"] == 0
(ndr,) = {CE["fields"][f]["draws"] for f in F6}
assert ndr == CE["draws_per_field"] and met[925]["circulant"] == list(deploy.GENS)
assert deploy.design_edges() == sorted({(min(i_, (i_ + s_) % 36), max(i_, (i_ + s_) % 36))
                                        for i_ in range(36) for s_ in deploy.GENS})
assert all(CE["fields"][f]["deadlocks"] == 0 and CE["fields"][f]["solver_unknown"] == 0 and CE["fields"][f]
           ["all_pass_rules"] and CE["fields"][f]["all_pots_on_residues"] for f in F6)
assert all(CE["fields"][f]["D5_values"] == [cd5] for f in F6) and met[925]["max5"] == cd5   # any seating: D5 = 6
assert all(CE["fields"][f]["cap"] == cap_need for f in U) and all(CE["fields"][f]["cap"] == 2 for f in F6[3:])
assert all(abs(CE["fields"][f]["mean_internal_5set_values"][0] - th["mean"]) < 1e-9 for f in F6)
CU = load("deploy/ceremony_ucl_c36_1_8_10_17.json")                 # the Champions League fields on C36(1,8,10,17), cap 2
assert CU["design"].startswith("C36(1,8,10,17)") and sorted(CU["fields"]) == sorted(U) and CU["deadlocks_total"] == 0
assert CU["draws_per_field"] == ndr and all(r_["cap"] == 2 and r_["draws"] == ndr and r_["deadlocks"] == 0 and r_["solver_unknown"] == 0
                                            and r_["all_pass_rules"] and r_["all_pots_on_residues"] and r_["D5_values"] == [cd5]
                                            for r_ in CU["fields"].values())
assert met[658]["circulant"] == [1, 8, 10, 17] and met[658]["max5"] == cd5
assert all(abs(r_["mean_internal_5set_values"][0] - th["mean"]) < 1e-9 for r_ in CU["fields"].values())
_med = [CE["fields"][f]["cpu_s"]["median"] for f in F6[3:]]                       # Europa League, Apple M4
_medU = [CU["fields"][f]["cpu_s"]["median"] for f in U]                           # Champions League, cloud core
_p95U = max(CU["fields"][f]["cpu_s"]["p95"] for f in U)
assert CE["machine"]["cpu"] == ct["machine"]["processor"] and max(_med) < 0.2 and 0.3 < min(_medU) and max(_medU) < 0.4
assert "Apple" not in CU["machine"]["platform"] and CU["machine"]["cores"] == 88
claim("ceremony (6.3)", f"We ran the ceremony of Section~\\ref{{sec:fix1}} {thou(ndr)} times for each of the {WORDS[6]} real fields. "
      f"We used $C_{{36}}(1,8,10,17)$ for the {WORDS[3]} Champions League fields and $C_{{36}}(1,4,10,17)$ for the {WORDS[3]} Europa League fields")
assert max(max(_medU), max(_med)) < 0.5
claim("ceremony time (6.3)", "A complete draw of all 36 teams takes less than half a second on one core")
claim("ceremony draws (app)", f"We ran {thou(ndr)} draws of each of the {WORDS[6]} fields, {thou(ndr * 6)} in all, under the country cap of "
      f"{WORDS[2]}: the {WORDS[3]} Champions League fields on $C_{{36}}(1,8,10,17)$ and the {WORDS[3]} Europa League fields on "
      f"$C_{{36}}(1,4,10,17)$. No draw got stuck and no completion check was left undecided. Every draw obeyed the rules and had $D_5={cd5}$")
claim("ceremony time (app)", f"The median draw took {min(_medU):.2f} to {max(_medU):.2f} seconds of CPU time on one core for the "
      f"Champions League (95th percentile at most {_p95U:.2f} seconds), and {min(_med):.2f} to {max(_med):.2f} seconds for the Europa League")
# contributions: the fixed design "can be drawn live in a fraction of a second" (every median below a second; the box's
# count of ceremonies, claim "ceremony box", was cut in the polish phase)
assert max(_med) < 1
# how many seatings (deploy.py count): lower bounds, the 24 pot orders in three D4-orbits of eight
CN = load("deploy/count.json")
assert len(deploy.residue_symmetries()) == 8
assert len(CN["orbits"]) == 3 and all(len(o_) == 8 for o_ in CN["orbits"])
assert sorted(tuple(p_) for o_ in CN["orbits"] for p_ in o_) == sorted(permutations(range(4)))
_tot = {}
for f, cap_ in (("uel-25-26", cap_need - 1),):
    r_ = CN["fields"][f]
    fl_ = fields.load_real(f)[0]
    ty_ = Counter(zip(fl_.pot, fl_.assoc))
    assert r_["cap"] == cap_ and r_["types"] == len(ty_) and r_["type_sizes"] == sorted(ty_.values(), reverse=True)
    assert r_["multiplicity_prod_factorials"] == math.prod(math.factorial(c_) for c_ in ty_.values())
    assert all(not o_["complete"] and o_["status"] == "FEASIBLE" and o_["seconds"] >= CN["time_limit_per_mapping_s"]
               for o_ in r_["per_orbit"])
    _tot[f] = 8 * sum(o_["type_solutions"] for o_ in r_["per_orbit"]) * r_["multiplicity_prod_factorials"]
    assert _tot[f] == r_["all_24_mappings"]["seatings"] and r_["all_24_mappings"]["kind"] == "lower bound"


def sci(x):
    e_ = int(np.floor(np.log10(x)))
    return f"{x / 10 ** e_:.1f}\\times10^{{{e_}}}"


claim("seatings", f"CP-SAT enumeration finds at least ${sci(_tot['uel-25-26'])}$ valid assignments of the 2025/26 Europa "
      f"League field on $C_{{36}}(1,4,10,17)$ under the country cap of {WORDS[cap_need - 1]}. This count allows the "
      f"{WORDS[4]} pots on the {WORDS[4]} residue classes in any order")
# the design's own pot order (pot p on residue p, the ceremony's order) is the first orbit's representative
_own = {}
for f in ("uel-25-26",):
    r_ = CN["fields"][f]
    assert r_["per_orbit"][0]["representative"] == [0, 1, 2, 3] and r_["design_mapping"]["kind"] == "lower bound"
    _own[f] = r_["per_orbit"][0]["type_solutions"] * r_["multiplicity_prod_factorials"]
    assert _own[f] == r_["design_mapping"]["seatings"] and 8 * _own[f] <= _tot[f]
claim("seatings own order", f"with the pots in the design's order, which the ceremony uses, it is at least "
      f"${sci(_own['uel-25-26'])}$")
assert 1e8 <= _tot["uel-25-26"] < 1e9                                    # "hundreds of millions"; the count is in Appendix E
claim("seatings orbits", f"permute the residue classes like the {WORDS[8]} symmetries of a square. So the "
      f"{math.factorial(4)} orders fall into {WORDS[len(CN['orbits'])]} classes of {WORDS[8]} with equal counts. We "
      f"enumerated one order of each class for {CN['time_limit_per_mapping_s']:.0f} seconds, which does not exhaust "
      f"it, and multiplied by {WORDS[8]}")
# match days (deploy.py schedule): both fixed designs, the natural orientation, pot balance and breaks
SC = load("deploy/schedule.json")
_su8, _su6 = SC["ucl_uel"], SC["uecl"]
for s_, k_, pot_ in ((_su8, 8, lambda v_: v_ % 4), (_su6, 6, lambda v_: uecl.pot_of(uecl.ELEMS[v_]))):
    assert s_["degree"] == [k_] and s_["match_days"] == k_ and s_["teams"] == un
    assert s_["home_per_team"] == s_["away_per_team"] == [k_ // 2]
    co_ = s_["colouring"]
    assert co_["status"] in ("OPTIMAL", "FEASIBLE") and co_["matches_per_day"] == [un // 2] * k_
    days_ = defaultdict(list)                     # recheck: every match day is a perfect matching of the 36 teams
    for h_, a_, d_ in co_["day_of_match"]:
        days_[d_] += [h_, a_]
    assert sorted(days_) == list(range(k_)) and all(sorted(x_) == list(range(un)) for x_ in days_.values())
    pb_ = s_["pot_balanced_days"]
    sz_ = Counter(pot_(v_) for v_ in range(un))
    assert pb_["status"] in ("OPTIMAL", "FEASIBLE") and all(
        min(sz_.values()) // 2 <= h_ <= (max(sz_.values()) + 1) // 2 for day_ in pb_["home_teams_per_day_by_pot"]
        for h_ in day_)
    fb_ = s_["fewest_breaks"]
    assert fb_["max_run"] == 2 and fb_["teams_with_three_in_a_row"] == 0 and fb_["lower_bound"] <= fb_["breaks_total"]
assert {h_ for day_ in _su8["pot_balanced_days"]["home_teams_per_day_by_pot"] for h_ in day_} == {4, 5}
assert {h_ for day_ in _su6["pot_balanced_days"]["home_teams_per_day_by_pot"] for h_ in day_} == {3}
assert _su8["fewest_breaks"]["status"] == "FEASIBLE" and _su6["fewest_breaks"]["status"] == "OPTIMAL"
assert _su6["fewest_breaks"]["breaks_total"] == _su6["fewest_breaks"]["lower_bound"] and not _su6["bipartite"]
# the orientations: the Champions League design's position i hosts i + g for g in GENS; the Conference League rule
# for the two involutions (9,0) and (9,1), rebuilt here and compared with the stored schedule's matches
assert Counter(h_ for h_, _ in deploy.design_arcs()) == Counter({v_: 4 for v_ in range(un)})
assert sorted(map(tuple, ([h_, a_] for h_, a_, _ in _su8["colouring"]["day_of_match"]))) == sorted(deploy.design_arcs())
_ua = [(uecl.IDX[g_], uecl.IDX[uecl.add(g_, s_)]) for g_ in uecl.ELEMS for s_ in ((1, 0), (2, 1))]
_ua += [(uecl.IDX[g_], uecl.IDX[uecl.add(g_, (9, 0))]) for g_ in uecl.ELEMS if g_[0] < 9]
_ua += [(uecl.IDX[g_], uecl.IDX[uecl.add(g_, (9, 1))]) for g_ in uecl.ELEMS if g_[0] >= 9]
assert sorted(_ua) == sorted((h_, a_) for h_, a_, _ in _su6["colouring"]["day_of_match"])
assert Counter(h_ for h_, _ in _ua) == Counter({v_: 3 for v_ in range(un)}) and len(_ua) == un * 3
assert sorted({tuple(sorted(x_)) for x_ in _ua}) == uecl.cayley_edges(uecl.OLD_DRAFT_S)
assert sorted(x_ for x_ in uecl.OLD_DRAFT_S if uecl.neg(x_) == x_) == [(9, 0), (9, 1)]
_md = load("census/match_days.json")
assert len(_md) == 443 and all(v_["status"] == "FEASIBLE" for v_ in _md.values())
for _mdid, _mdv in _md.items():                                   # recheck every colouring: each team meets each of the eight colours once
    _mded = next(x_ for x_ in json.load(open(ROOT / "web/data/designs-ucl-all.json")) if x_["id"] == _mdid)["edges"]
    _mdinc = defaultdict(list)
    for _mdi, (_mda, _mdb) in enumerate(zip(_mded[0::2], _mded[1::2])):
        _mdinc[_mda].append(_mdv["colouring"][_mdi]); _mdinc[_mdb].append(_mdv["colouring"][_mdi])
    assert all(sorted(_mdinc[x_]) == list(range(8)) for x_ in range(36)) and all(_mdv["colouring"].count(k_) == 18 for k_ in range(8))
claim("match days split", f"CP-SAT splits every one of the {len(_md)} designs into {WORDS[_su8['match_days']]} match days of "
      f"{un // 2} matches, among them $C_{{36}}(1,4,10,17)$")
claim("orientation ucl", f"Every team plays {WORDS[8]} matches, an even number, so the matches can be directed to give every team {WORDS[4]} home and {WORDS[4]} away matches")
claim("orientation uecl", "In the Conference League $g$ hosts $g+(1,0)$ and $g+(2,1)$, and of the matches along the "
      "two involutions in $S$, the team $(a,b)$ with $a<9$ hosts the one along $(9,0)$ and visits along $(9,1)$, and "
      f"the team with $a\\ge 9$ does the reverse, so every team has {WORDS[3]} of each")
claim("pot balance", f"every pot has {WORDS[4]} or {WORDS[5]} teams at home on every match day")
claim("breaks", f"The fewest breaks we found are {_su8['fewest_breaks']['breaks_total']} for $C_{{36}}(1,4,10,17)$, not "
      f"proven optimal (the solver's lower bound is {_su8['fewest_breaks']['lower_bound']}). No "
      f"team plays {WORDS[3]} home or {WORDS[3]} away matches in a row")
claim("schedule conclusion", f"the schedule's {WORDS[_su8['match_days']]} match days, and {WORDS[4]} home and {WORDS[4]} away "
      f"matches per team can be fixed before the draw")                       # Sec. 7, recommendation 2
# the contributions no longer quote the match days (claim "contrib match days" cut in the final polish; Sec. 6.3 and
# recommendation 2 do: "match days split (6.3)", "schedule conclusion")
# Sec. 6.3: the split of C36(1,4,10,17) alone, and its pot balance (the full sentences are in Appendix E)
claim("match days split (6.3)", f"CP-SAT splits every one of the {len(_md)} designs into {WORDS[_su8['match_days']]} match days of "
      f"{un // 2} matches")

# ------------------------------------------------------------------ Figure tail (Sec. 6.4): the tail, not the average
# make_figures.tail_data: for the 2025/26 UCL field, UEFA's procedure (the 20,000-draw run of Sec. 3.3) and the capped
# draw (the 5,000-draw run of Sec. 6.1), summarised in out/analysis/tail.json by analyze_exposure.py --tail, and the
# fixed design C36(1,4,10,17), whose profile is the same for every seating (its ceremony draws all have D5 = 6, above)
from make_figures import tail_data  # noqa: E402
TD = tail_data()
_nu, _nc = TD["uefa"]["draws"], TD["capped"]["draws"]
assert _nu == u["ucl-25-26"]["draws"] and _nc == tf["ucl-25-26"]["draws"]
for k_, v_ in TD.items():                                       # the same mean internal matches in every draw
    assert abs(v_["profile"].sum() - math.comb(36, 5)) < 1e-6 and np.allclose(v_["mean_internal"], th["mean"])
    assert sum(v_["D5_hist"].values()) == v_["draws"]
for k_, run_ in (("uefa", u["ucl-25-26"]), ("capped", tf["ucl-25-26"])):   # agrees with exposure_summary.json
    for m_, p_ in run_["p_max5_ge"].items():
        assert abs(sum(c_ for d_, c_ in TD[k_]["D5_hist"].items() if d_ >= int(m_)) / TD[k_]["draws"] - p_) < 1e-12
    assert abs(TD[k_]["profile"][7:].sum() - run_["count57_mean"]) < 1e-6
_h = TD["uefa"]["D5_hist"]
assert (_h.get(8, 0) + _h.get(9, 0)) / _nu > 0.97                                 # "in almost every draw"
assert set(TD["capped"]["D5_hist"]) == set(TD["design"]["D5_hist"]) == {cd5}      # six in every draw, either fix
assert TD["design"]["profile"][cd5] == met[658]["at_cap5"] and TD["design"]["profile"][cd5 + 1:].sum() == 0
assert met[658]["circulant"] == [1, 8, 10, 17] and met[658]["max5"] == cd5
claim("tail (6.4)", f"Under UEFA's procedure the densest five-team group has {WORDS[8]} or {WORDS[9]} matches in almost "
      f"every draw; under the template and the baseline it has {WORDS[cd5]} in every draw")
claim("tail mean (6.4)", f"the same {th['mean']:.2f} internal matches in every draw of all three")
claim("tail caption", f"under UEFA's procedure ({thou(_nu)} draws), the capped draw ({thou(_nc)} draws) and the Cayley "
      f"template $C_{{36}}(1,8,10,17)$ (any assignment of clubs)")
claim("template groups at floor (6.2)", f"{thou(met[658]['at_cap5'])} five-team groups sit at six, against {met[925]['at_cap5']} in "
      f"$C_{{36}}(1,4,10,17)$")
claim("template groups at floor (7)", f"{thou(met[658]['at_cap5'])} five-team groups sit at the floor, against {met[925]['at_cap5']} in the sparsest "
      f"circulant")
claim("compare D6 template", f"Densest six-team group, $D_6$ & 11--12 & 9 & {met[658]['max6']}")

# ------------------------------------------------------------------ Coverage by symmetric designs (Sec. 5.3, Appendix app:seat)
# code/seat_summary.py -> out/seat_all/summary.json (stage 1 over all maximal tables, the realistic profiles, stage 2, descendants)
SS = load("seat_all/summary.json")
_mx = load("fields_all/maximal.json")
assert SS["failures_in_ucl_realistic"] == SS["failures_in_uel_realistic"] == SS["maximal_in_ucl_realistic"] == SS["maximal_in_uel_realistic"] == 0
assert SS["ucl_access_all_pass"] and SS["uel_access_all_pass"] and SS["failures_checked"] == SS["failures"]
assert SS["seated_C36_1234"] + SS["seated_6586"] + SS["failures"] == SS["maximal_tables"] == sum(v["up_to_S4"] for v in _mx["profiles"].values())
_inv = load("fields_all/invalid.json")
_m13 = lambda x: f"{x / 10 ** int(math.floor(math.log10(x))):.1f}"
claim("seat maximal (5.3)", f"there are {thou(SS['maximal_tables'])} of them, up to relabelling the pots (Appendix~\\ref{{app:fit}})")
claim("seat designs tested", f"We tested all {SS['designs_tested']} Cayley designs of the census")
claim("seat C36 share", f"fits {pct(SS['share_C36'])}\\% of the maximal fields. $H_{{6586}}$")
claim("seat 6586 share", f"fits another {pct(SS['share_6586'])}\\% (Figure~\\ref{{fig:designs}})")
claim("seat both share", f"Together they fit {pct(SS['share_both'])}\\%; the other {thou(SS['failures'])} fields, {pct(SS['share_fail'])}\\%, are fitted by neither")
claim("seat realistic counts", f"{SS['ucl_realistic_profiles']} pattern-admissible profiles for the Champions League and {SS['uel_realistic_profiles']} for the Europa League (Appendix~\\ref{{app:fit}}). They contain no maximal field")
claim("seat sparsity", f"$C_{{36}}(1,2,3,4)$ contains five teams that all play each other, $D_5={SS['C36_1234']['D5']}$, and $H_{{6586}}$ has $D_5={SS['g6586']['D5']}$")
claim("seat descendants", f"about $10^{{{int(round(math.log10(SS['descendant_pairs'])))}}}$ realistic descendants")
# Sec. 3.2 "Which fields admit a draw at all" (rewritten): the count s + n <= 9, the 4,011 / 187 / 405 profiles, the 2025/26 profile
# in labelled pots (3.7 billion fields, 2.15 billion pass, 1.57 billion fail) and the exceptions over all profiles
assert _a["labelled"] == _v["labelled"] + FC["invalid_overall"]["labelled"] and load("fields_all/counts.json")["profiles"] == 4011
assert (_inv["invalid_tables"]["labelled"], _inv["invalid_tables"]["up_to_S4"], _inv["profiles_with_invalid_tables"]) == (8400, 350, 60)
assert len(load("profiles_v2/ucl.json")) == 187 and len(load("profiles_v2/uel.json")) == 405
assert round(_a["labelled"] / 1e9, 1) == 3.7 and round(_v["labelled"] / 1e9, 2) == 2.15 and round(FC["invalid_overall"]["labelled"] / 1e9, 2) == 1.57
claim("count s+n", "A simple count is necessary: an association of $s$ clubs with $n$ of them in one pot needs $s+n\\le 9$")
claim("count profiles", f"We checked this count on every field of the {thou(4011)} profiles the draw rules allow, among them the 187 Champions "
      f"League and 405 Europa League profiles that the access lists produce")
claim("count 3.7 billion", f"of the {_a['labelled'] / 1e9:.1f} billion possible fields of the 2025/26 profile (pots labelled), "
      f"{_v['labelled'] / 1e9:.2f} billion pass the count and every one of them admits a draw; the other "
      f"{FC['invalid_overall']['labelled'] / 1e9:.2f} billion fail it, so none does")
claim("count exceptions (3.2)", f"Over all {thou(4011)} profiles, only {thou(_inv['invalid_tables']['labelled'])} fields "
      f"({_inv['invalid_tables']['up_to_S4']} up to relabelling the pots), in {_inv['profiles_with_invalid_tables']} profiles, pass the count "
      f"and still have no draw; none lies in a profile that the access lists can produce")
claim("seat app stage1", f"{thou(SS['seated_C36_1234'])} are fitted by $C_{{36}}(1,2,3,4)$ and {thou(SS['seated_6586'])} more by $H_{{6586}}$; {thou(SS['failures'])} are fitted by neither")
claim("seat app shards", f"The {thou(SS['shards'])} shards of the enumeration were each run once")
claim("seat app maximal", f"{thou(SS['maximal_tables'])} maximal tables, up to relabelling the pots, in {len(_mx['profiles'])} of the 4{{,}}011 profiles")
claim("seat app ucl patterns", f"form exactly {SS['ucl_patterns']} patterns")
claim("seat app profiles", f"They admit {SS['ucl_realistic_profiles']} of the 4{{,}}011 profiles, and all {SS['ucl_access_profiles']} access-list profiles are among them")
claim("seat app uel", f"The Europa League gives {SS['uel_patterns']} patterns and {SS['uel_realistic_profiles']} profiles, with all {SS['uel_access_profiles']} access-list profiles among them")
claim("seat app rule31", f"Of the failures, {SS['rule31_failures']} fall in profiles whose sizes of four or more form one of 31 patterns: {SS['rule31_seated_third']} are fitted by a third design, and {SS['rule31_none']} by none")
assert SS["none18_profiles"] == ["6 5^2 4^2 3^4"]
claim("seat app descendants", f"about ${_m13(SS['descendant_pairs'])}\\times10^{{{int(math.floor(math.log10(SS['descendant_pairs'])))}}}$ realistic descendants (median ${_m13(SS['descendant_median'])}\\times10^{{{int(math.floor(math.log10(SS['descendant_median'])))}}}$ per failing table)")
claim("seat app sparsity", f"$C_{{36}}(1,2,3,4)$ has $D_5={SS['C36_1234']['D5']}$ and {SS['C36_1234']['triangles']} triangles; $H_{{6586}}$ has $D_5={SS['g6586']['D5']}$ and {SS['g6586']['triangles']} triangles")

# ------------------------------------------------------------------ Sparsest design for each completed field (Table sparsest, Sec. 5.5)
# code/sparsest_per_field.py -> out/census/sparsest_per_field.json (seating: out/census/assign.json, all 443 designs, cap 2)
SP = load("census/sparsest_per_field.json")
def _tex(name):
    return f"$C_{{36}}({name[4:-1]})$" if name.startswith("C36") else f"$H_{{{name[1:]}}}$"
def _row(label, f):
    r_ = SP[f]
    return (f"{label} & {r_['seat']} ({r_['seat_tf']}) & {_tex(r_['tf']['name'])} & {thou(r_['tf']['at'])} & "
            f"{r_['tf']['D6']}\\\\")
assert len({(SP[f]["seat"], SP[f]["seat_tf"], SP[f]["tf"]["name"]) for f in ("uel-24-25", "uel-25-26", "uel-26-27")}) == 1
assert all(SP[f]["tf"]["D5"] == 6 and SP[f]["any"]["D5"] == 6 for f in SP) and SP["ucl-25-26"]["seat_tf"] == 1
for lab_, f_ in (("UCL 2024/25", "ucl-24-25"), ("UCL 2025/26", "ucl-25-26"), ("UCL 2026/27", "ucl-26-27"), ("UEL, each season", "uel-24-25")):
    claim(f"sparsest row {lab_}", _row(lab_, f_))
claim("sparsest text", f"Only {SP['ucl-25-26']['seat']} of the {SS['designs_tested']} designs fit 2025/26, and only one of them is triangle-free: "
      f"{_tex(SP['ucl-25-26']['tf']['name'])}")

# Sec. 6.2: C36(1,8,10,17) is the 9-cycle with every position replaced by four teams (quartets of identical opponents)
_g = (1, 8, 10, 17)
_nb = {i_: frozenset([(i_ + g_) % 36 for g_ in _g] + [(i_ - g_) % 36 for g_ in _g]) for i_ in range(36)}
_cls = {j_: [j_ + 9 * k_ for k_ in range(4)] for j_ in range(9)}
assert met[658]["circulant"] == list(_g) and all(_nb[i_] == _nb[(i_ + 9) % 36] for i_ in range(36))        # twins
assert all(_nb[i_] == frozenset(_cls[(i_ % 9 + 1) % 9]) | frozenset(_cls[(i_ % 9 - 1) % 9]) for i_ in range(36))
assert all(sorted(c_ % 4 for c_ in _cls[j_]) == [0, 1, 2, 3] for j_ in range(9))                         # one club per residue pot
_e8 = sum(1 for u_, v_ in combinations(_cls[0] + _cls[1], 2) if v_ in _nb[u_])
claim("quartet design (6.2)", f"This gives nine quartets, each with one club per pot, and each quartet plays both neighbouring quartets in full. The four clubs of a "
      f"quartet have the same eight opponents, and two neighbouring quartets play {_e8} matches among eight teams")
assert len(_cls) == 9 and len(_cls[0]) == 4 and len(_nb[0]) == 8

# Figure 1 caption: which Champions and Europa League fields the two circulants seat under today's country cap
_as = load("census/assign.json")
_st = lambda i_: {x_["field"]: x_["status"] for x_ in _as if x_["id"] == i_ and x_["cap"] == 2}
assert met[925]["circulant"] == [1, 4, 10, 17] and met[663]["circulant"] == [1, 4, 6, 17] and met[658]["circulant"] == [1, 8, 10, 17]
_a, _b = _st(925), _st(663)
assert all(_a[f_] == "FEASIBLE" for f_ in _a if f_.startswith("uel")) and all(_a[f_] == "INFEASIBLE" for f_ in _a if f_.startswith("ucl"))
assert _b["ucl-24-25"] == _b["ucl-26-27"] == "FEASIBLE" and _b["ucl-25-26"] == "INFEASIBLE"
_q = _st(658)
assert len(_q) == 6 and set(_q.values()) == {"FEASIBLE"}                  # C36(1,8,10,17) seats all six real fields
claim("fig1 designs", "It fits all six real fields: the Champions and Europa League fields of 2024/25, 2025/26 and 2026/27")
_c6 = _st(663)
assert _c6["ucl-24-25"] == _c6["ucl-26-27"] == "FEASIBLE" and all(_c6[f_] == "FEASIBLE" for f_ in _c6 if f_.startswith("uel")) \
    and _c6["ucl-25-26"] == "INFEASIBLE"

# Main-text summaries of the paragraphs moved to the appendix (Real seasons, 2026/27, Simulated draws, tail)
claim("seasons (main)", f"came out lower than strength-matched sparser groups in {WORDS[len(short)]} of {WORDS[len(cs)]} cases, as chance would predict")
claim("next (main)", f"The 2026/27 Champions League draw has {WORDS[NX['ucl-26-27']['n_groups']]} six-team groups with {NX['ucl-26-27']['max_internal']} of their "
      f"{NX['ucl-26-27']['of']} possible matches, {WORDS[len(UB)]} of them balanced in strength")
claim("simulated draws (main)", f"{thou(D_)} draws per real field give none without a dense five-team group or a dense six-team group")
claim("tail (main)", f"Under the template and the baseline it has {WORDS[cd5]} in every draw. The average five-team group is the same in all three, with "
      f"{th['mean']:.2f} internal matches in every draw")

# Table existence (Sec. 3.2) and the one-sentence account of the seating result (Sec. 5.3)
import make_figures as _mf  # noqa: E402
_g = _mf._existence_grid()
_gt = [sum(_g[a_][k_] for a_ in _g) for k_ in range(3)]                    # [no valid, valid but none triangle-free, triangle-free]
assert sum(_gt) == 1309 and _gt[1] == 8 and _gt[2] == 994 and sum(_gt) - _gt[0] == 1002
assert len(profk) == 748 and drawable == 642 and drawable - ntf == 613 and ntf == 29
claim("table existence rows", f"Existence set & {thou(sum(_gt))} & {thou(sum(_gt) - _gt[0])} & {_gt[2]} & {_gt[1]}\\\\ Realistic set & {len(profk)} & {drawable} & {drawable - ntf} & {ntf}")
claim("seat main", f"There are {thou(SS['maximal_tables'])} of them, up to relabelling the pots (Appendix~\\ref{{app:fit}}). Two Cayley designs, $C_{{36}}(1,2,3,4)$ and $H_{{6586}}$, fit "
      f"{pct(SS['share_both'])}\\% of them")

# Sec. 6.4: the baseline's cost in one sentence (the full table is in Appendix F)
claim("baseline cost (6.4)", f"the baseline moves opponent probabilities by {rng(100 * min(uclt), 100 * max(uclt), '{:.1f}')}\\% on average "
      f"({100 * dist[fmax]['max_abs']:.1f} percentage points for the largest pairing) and changes no club's top-24 chance by more than "
      f"{100 * cmp_['max_abs_diff']:.1f} points")

# ------------------------------------------------------------------ report

# Introduction, paragraph 5: Figure 1's template C36(1,8,10,17) fits all six real fields; for every field except the
# 2025/26 Champions League a triangle-free design has fewer five-team groups at six matches (sparsest_per_field.json)
_spf = load("census/sparsest_per_field.json")
_q_at = {f_: _spf[f_]["tf"]["at"] for f_ in _spf}
_ref = next(r_["at_D5"] for r_ in json.load(open(ROOT / "web/data/designs-ucl-all.json")) if r_["id"] == "census-658") \
    if (ROOT / "web/data/designs-ucl-all.json").exists() else 3600
assert _ref == 3600 and _q["ucl-25-26"] == "FEASIBLE"
assert all(_q_at[f_] < _ref for f_ in _spf if f_ != "ucl-25-26") and _q_at["ucl-25-26"] == _ref
claim("intro fits all six", "The template of Figure~\\ref{fig:rings-b} fits all six real fields. For every real field except the 2025/26 "
      "Champions League, there are even locally sparser triangle-free templates, with fewer five-team groups at six matches")

# Sec. 6.2 "Beyond the six real fields" and Appendix "Templates for placements that resemble real ones": the 748 fields of the
# realistic set against the 33 triangle-free designs (design_select.json) and, for the 33 left, against all designs
# (symm_vs_tf.json, run on the cloud; every verdict exact but one timeout)
_sel_ = load("census/design_select.json")
_seat_ = defaultdict(int)
for _r in _sel_:
    if _r["status"] == "FEASIBLE":
        _seat_[json.dumps(_r["field"])] += 1
_uns_ = {json.dumps(_r["field"]): _r for _r in load("checks/unseatable.json")["rows"]}
_prof_ = {json.dumps(_r["field"]) for _r in _sel_ if _r["field"][0] == "profile"}
_sv_ = load("census/symm_vs_tf.json")
_scr_ = {_r["id"]: _r for _r in load("census/screen.json")}
assert len(_prof_) == 748 and len(_sel_) == 748 * 33 + 6 * 33
_inv_ = sum(1 for k_ in _prof_ if k_ in _uns_ and _uns_[k_]["valid"] == "INFEASIBLE")
_tft_ = sum(1 for k_ in _prof_ if _seat_[k_] > 0)
assert _inv_ + _tft_ + len(_sv_["fields"]) == 748 and len(_sv_["results"]) == 33
_best_ = {}
for k_, r_ in _sv_["results"].items():
    fe_ = [int(x_) for x_, (st_, _) in r_.items() if st_ == "FEASIBLE"]
    assert fe_ and k_ in _uns_ and _seat_[k_] == 0
    _best_[k_] = min(_scr_[i_]["max5"] for i_ in fe_)
_ntfd_ = Counter(_best_[k_] for k_ in _best_ if _uns_[k_]["trifree"] == "INFEASIBLE")
_tfd_ = Counter(_best_[k_] for k_ in _best_ if _uns_[k_]["trifree"] != "INFEASIBLE")
assert (_inv_, _tft_, len(_best_)) == (106, 609, 33) and _ntfd_ == Counter({6: 22, 7: 7}) and _tfd_ == Counter({6: 2, 10: 2})
assert sum(1 for _r in _sv_["results"].values() for x_ in _r.values() if x_[0] == "UNKNOWN") == 1
_n6_ = sum(1 for v_ in _best_.values() if v_ == 6)
assert _n6_ == 24 and 748 - _inv_ == 642 and round(100 * _tft_ / 642) == 95
claim("beyond real fields (1)", f"We also test {748} placements that look like real ones, built from the 187 admissible Champions League profiles")
claim("beyond real fields (2)", f"A valid draw exists for {748 - _inv_} of them. A triangle-free design fits {_tft_} of the {748 - _inv_}, "
      f"and some Cayley design fits all {748 - _inv_}")
claim("beyond real fields (3)", f"For {_n6_} of the other {len(_best_)}, a design with triangles still holds every five-team group at six matches")
claim("realistic templates caption", f"a triangle-free template fits {_tft_}, and some Cayley design fits all {748 - _inv_}")
claim("realistic templates rows", f"No valid draw exists, so no template fits & {_inv_} & ---\\\\ A triangle-free template fits & {_tft_} & 6\\\\ "
      f"Only designs with triangles fit; no triangle-free draw exists & {sum(_ntfd_.values())} & 6 ({_ntfd_[6]}), 7 ({_ntfd_[7]})\\\\ "
      f"Only designs with triangles fit; a triangle-free draw exists & {sum(_tfd_.values())} & 6 ({_tfd_[6]}), 10 ({_tfd_[10]})")
claim("realistic sample", "we draw four pot placements. In each placement, every club copies the pot of a randomly chosen real club")
claim("realistic sample (2)", "It gives 748 fields")

# Abstract (rewritten from the Introduction): the shortfall interval and the two summary claims
claim("abstract shortfall", "(95\\% interval for the shortfall: 40--57\\%)")
claim("abstract floor", "We prove that some five teams always share six matches")
claim("abstract fits", "fits all six real Champions and Europa League fields")
assert round(100 * bt["sparse"]["lo"]) == 40 and round(100 * bt["sparse"]["hi"]) == 57

# Sec. 2 box, "Profiles and counts": access-list profiles, the profiles of the size-pattern rules and their valid fields
import glob as _glob  # noqa: E402
import size_patterns as _sp  # noqa: E402
_rows = [r_ for f_ in sorted(_glob.glob(str(ROOT / "out/fields_all/counts_part*.json"))) for r_ in json.load(open(f_))["rows"]]
_pat3 = lambda p_: tuple(sorted((x_ for x_ in p_ if x_ >= 3), reverse=True))
_ucl_pat = set(_sp.exact_patterns())
_uel_pat = {_pat3([a_ for a_, b_ in p_ for _ in range(b_)]) for p_ in load("profiles_v2/uel.json")}
_cnt = {}
for _nm, _pt in (("ucl", _ucl_pat), ("uel", _uel_pat)):
    _sel = [r_ for r_ in _rows if _pat3(r_["profile"]) in _pt]
    _cnt[_nm] = (len(_sel), sum(r_["g_tables"]["labelled"] for r_ in _sel))
_inv_prof = {tuple(sorted(r_["partition"], reverse=True)) for r_ in load("fields_all/invalid.json")["by_profile"]}
assert not any(tuple(sorted(r_["profile"], reverse=True)) in _inv_prof for r_ in _rows if _pat3(r_["profile"]) in _ucl_pat | _uel_pat)
assert _cnt["ucl"][0] == 429 and _cnt["uel"][0] == 507 and len(load("profiles_v2/ucl.json")) == 187 and len(load("profiles_v2/uel.json")) == 405
assert _cnt["ucl"][1] == 664556802015 and _cnt["uel"][1] == 144604448408 and len(_rows) == 4011
claim("profile counts", f"{thou(4011)} profiles. UEFA's access lists for the 2024--27 cycle admit 187 of them for the Champions League "
      f"and 405 for the Europa League; but the entry budgets behind the lists admit more, {_cnt['ucl'][0]} and {_cnt['uel'][0]}, with "
      f"${_cnt['ucl'][1] / 1e11:.1f}\\times10^{{11}}$ and ${_cnt['uel'][1] / 1e11:.1f}\\times10^{{11}}$ valid fields (pots labelled)")

# Coverage sentences (Introduction paragraph 5, Sec. 6.2 "Beyond the six real fields", Sec. 7 "Rule and condition")
claim("coverage intro", f"a Cayley design fits {pct(SS['share_both'])}\\% of the hardest fields (the maximal ones), though not always a sparse one, and in a sample of 748 "
      f"realistic fields a triangle-free template fits {_tft_} of the {748 - _inv_} that admit a valid draw")
claim("coverage rec", f"Almost every field has a fitting design: {pct(SS['share_both'])}\\% of the maximal fields, and all {748 - _inv_} fields of our realistic sample that admit a valid draw")

# Appendix "What these fields look like": examples of the 33 fields next to the real Champions League fields
def _prof_tex(f_):
    c_ = Counter(f_.assoc_sizes().values())
    return "$" + "\\,".join((f"{a_}^{b_}" if b_ > 1 else str(a_)) for a_, b_ in sorted(c_.items(), reverse=True)) + "$"
def _conc(f_):                                   # the association with the most clubs in one pot: (size, clubs per pot)
    sz_ = f_.assoc_sizes(); best_ = None
    for a_ in sz_:
        c_ = Counter(f_.pot[v_] for v_ in range(f_.n) if f_.assoc[v_] == a_)
        k_ = (max(c_.values()), sz_[a_])
        if best_ is None or k_ > best_[0]:
            best_ = (k_, a_, tuple(c_.get(p_, 0) for p_ in range(4)))
    return sz_[best_[1]], best_[2], best_[0][0]
import random as _rnd  # noqa: E402
_f33 = [(fl_, fields.from_profile([tuple(x_) for x_ in fl_[1]], "empirical", _rnd.Random(fl_[2]))) for fl_ in _sv_["fields"]]
_real3 = [fields.load_real(n_)[0] for n_ in ("ucl-24-25", "ucl-25-26", "ucl-26-27")]
assert all(_conc(f_)[2] == 3 for f_ in _real3)
_n4 = sum(1 for _, f_ in _f33 if _conc(f_)[2] == 4)
assert _n4 == 31 and all(_conc(f_)[2] == 4 for fl_, f_ in _f33 if _uns_[json.dumps(fl_)]["trifree"] == "INFEASIBLE")
_ex_ = {}
for fl_, f_ in _f33:
    _ex_.setdefault(_prof_tex(f_), []).append((fl_, f_))
def _row(lbl_, f_, out_):
    sz_, pc_, _m = _conc(f_)
    return f"{lbl_} & {_prof_tex(f_)} & {sz_} clubs: {', '.join(map(str, pc_))} & {out_}"
_e1 = _ex_["$6\\,5^2\\,4\\,3^2\\,2\\,1^8$"][0][1]
_e2 = _ex_["$5^2\\,4^2\\,3\\,2^4\\,1^7$"][0][1]
_e3 = _ex_["$7\\,5\\,4^3\\,3\\,1^9$"][0][1]
assert _prof_tex(_real3[2]) == _prof_tex(_e2) and _conc(_e1)[:2] == (5, (4, 1, 0, 0)) and _conc(_e2)[:2] == (5, (0, 4, 0, 1)) and _conc(_e3)[:2] == (5, (2, 3, 0, 0))
claim("33 look: text", f"Of the 33, {_n4} put four clubs of one association in a single pot, among them all {sum(_ntfd_.values())} fields without a triangle-free draw")
claim("33 look: real rows", "\\\\ ".join(_row(l_, f_, "real field") for l_, f_ in zip(("UCL 2024/25", "UCL 2025/26", "UCL 2026/27"), _real3)) + "\\\\")
claim("33 look: example rows", "\\\\ ".join((_row("Example 1", _e1, "no triangle-free draw"), _row("Example 2", _e2, "no triangle-free draw"),
      _row("Example 3", _e3, "a triangle-free draw, no triangle-free template"))) + "\\\\")
claim("33 look: example 2", "One of them has the profile of the 2026/27 field, " + _prof_tex(_real3[2]) + ", with a placement that none of the three real draws has: four clubs of a five-club association in pot 2")

# Conclusion and Limitations (added): the template summary, the sample result, the shrinking of the set of draws
claim("conclusion template", "We propose a Cayley template, a published schedule that looks the same from every position: it holds every five-team group at the floor and fits all six real fields")
claim("conclusion coverage", f"A Cayley design fits {pct(SS['share_both'])}\\% of the hardest fields, and in a realistic sample a triangle-free template fits {_tft_} of the {748 - _inv_} fields that admit a draw")

# Introduction, related work: the incomplete round robin (each team meets 8 of the other 35)
assert 8 == 2 * 4 and 36 - 1 == 35
claim("related incomplete round robin", "The problem we study is an incomplete round robin: each team meets only eight of the 35 others, and the draw chooses which")

# Appendix B funnel: every one of the 443 census designs is a Cayley graph (code/cayley_all.py, run on the cloud)
_cy = load("census/cayley_all.json")
assert _cy["pynauty"] and _cy["tested"] == 1012112 and len(_cy["designs"]) == 443 and all(v["cayley"] for v in _cy["designs"].values())
_ncirc = sum(1 for v in _cy["designs"].values() if v["name"].startswith("C36("))
assert _ncirc == 108 and all("Z36" in v["groups"] for v in _cy["designs"].values() if v["name"].startswith("C36("))
assert len({g for v in _cy["designs"].values() if not v["name"].startswith("C36(") for g in v["groups"]}) == 12
claim("cayley all 443", f"All 443 designs are Cayley graphs: an exhaustive search over the 14 groups of order 36 and all {thou(_cy['tested'])} connection sets of eight elements matches each of them to a graph of the census, {_ncirc} to the cyclic group and {443 - _ncirc} to 12 of the other 13 groups")

# Sec. 5.4 "Designs for the real fields": how the 443 and the 33 were chosen (the funnel of Appendix B in three sentences)
assert (len(screen), len(pot), len(tfc)) == (6633, 443, 33) and len(_cy["designs"]) == 443
_n21 = sum(1 for v_ in _cy["designs"].values() if v_["triangle_free"] and v_["name"].startswith("C36("))
assert _n21 == 21 and sum(1 for v_ in _cy["designs"].values() if v_["triangle_free"] and not v_["name"].startswith("C36(")) == 12

claim("funnel census", f"Of its {thou(len(screen))} graphs with eight matches per team, {len(pot)} can be split into four pots with two opponents per pot, as CP-SAT decides for each graph. All {len(pot)} turn out to be Cayley graphs")
claim("funnel candidates", f"Of these, the {len(tfc)} triangle-free ones are the sparsest, so they are our candidate designs. Of the {len(tfc)}, {_n21} are circulants")
claim("funnel 410", f"We turn to the other {len(pot) - len(tfc)} only when no triangle-free design fits a field")
claim("edge-transitive (5.3)", "It is also the only candidate in which every match looks alike (edge-transitivity)")

# Sec. 7 (what it changes) and Sec. 6.1 (sampling limits): the number of valid draws on one design, the grids' profiles
claim("recommend draws", f"there are at least ${sci(_tot['uel-25-26'])}$ valid assignments of clubs to positions")
claim("sampling limits", "the grids behind Section~\\ref{sec:possible} use the 187 Champions League profiles only")

# Table 1 (main text) caption: the simulated columns come from 20,000 draws of each field under UEFA's procedure
claim("draws per field (table 1, main)", f"Simulated: mean number of dense five-team groups in {thou(D_)} draws of the field under UEFA's procedure")

ok = sum(c[2] for c in claims)
for label, text, good in claims:
    print(f"{'OK     ' if good else 'MISSING'} {label}: {text}")
print(f"\n{ok}/{len(claims)} claims found in paper/main.tex; all assertions passed.")
(OUT / "paper_numbers.json").write_text(json.dumps([{"label": a, "text": b, "in_paper": c} for a, b, c in claims], indent=1))
sys.exit(0 if ok == len(claims) else 1)

