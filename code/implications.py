"""Implications: what dense clusters cost in points and advancement.

Three experiments:

  mechanism  k median-Elo teams placed in the 2025/26 UCL field. Only their number of internal
             matches m is varied. Outputs P(all k reach the top 24) and P(at least k-1 reach it).
  g2         the actual 2025/26 UCL draw simulated with Elo outcomes. Joint top-24 probability of
             the nine-match cluster (Napoli, Benfica, Chelsea, Ajax, Qarabag) vs strength-matched
             five-sets with at most two internal matches, and vs the closest five-sets with five or six
             (the density both fixes still allow: what a cap would buy this group).
  sensitivity  g2's nine-match group against the same member-matched controls, for draw rates
             0.15/0.20/0.25/0.30 and home advantages of 50/100 Elo points (model (b) settings).
  observed_g2  the same comparison at the observed rates: the pooled draw rate and implied home advantage
             of the completed league phases (out/implications/observed_rates.json, from `observed`).
  g2_boot    95% bootstrap intervals for g2's two member-matched reductions (close sparse controls; close
             controls with five or six internal matches), resampling seasons and controls together.
  cases      completed seasons: the densest k-set (k = 5, 6) with the highest mean UEFA
             coefficient, its realised top-24 count, and strength-matched sparser controls.
  observed   the observed draw rate and home advantage of the six completed league phases (OBSERVED: those of
             cases() and the 2024/25 Conference League, which has no club coefficients), against which the
             match models' draw rates are checked, and model (c)'s draw rate on the real 2025/26 draw.

Match model: Elo expected score with 100 points home advantage, fixed draw rate 0.25, and
Poisson goals resampled to agree with the sampled result. Ratings: ClubElo, 2025-08-01.
Ported from the earlier project (vis/scripts/sim_elo.py and analysis/02-04), with seeds fixed.

  python3 code/implications.py mechanism --sims 20000
  python3 code/implications.py g2 --sims 10000
  python3 code/implications.py sensitivity --sims 20000
  python3 code/implications.py cases
  python3 code/implications.py observed
  python3 code/implications.py observed_g2 --sims 20000
  python3 code/implications.py g2_boot --sims 10000
Output: out/implications/{mechanism,g2,g2_sensitivity,cases,observed_rates,g2_observed,g2_boot}.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out" / "implications"

HFA_ELO = 100.0
DRAW_PROB = 0.25                 # model (b), real draws: share of drawn matches
DECISIVE_A = 0.85                # model (a), stylised groups: share of decisive results (15% draws)
TOL_COARSE = 0.03                # g2's coarse controls: total Elo within 3% of the group's total
G2 = ["napoli", "benfica", "chelsea", "ajax", "qarabag"]                       # 9 internal matches
G3 = ["psv", "eintracht-frankfurt", "liverpool", "galatasaray", "atletico-madrid"]  # 8 internal matches
COMPLETED = ["ucl-24-25", "ucl-25-26", "uel-24-25", "uel-25-26", "uecl-25-26"]   # outcome test (cases): has coefs
# observed draw rate and home advantage (observed): every completed league phase, including the 2024/25 Conference
# League, which has results but no club coefficients (data/coefficients/dataset_coefs.json), so cases() skips it
OBSERVED = sorted(COMPLETED + ["uecl-24-25"])

# ClubElo name -> dataset id (2025/26 UCL field)
ELO_NAME_TO_SLUG = {
    "Ajax": "ajax", "Arsenal": "arsenal", "Atalanta": "atalanta", "Bilbao": "athletic-club",
    "Atletico": "atletico-madrid", "Barcelona": "barcelona", "Bayern": "bayern-munich",
    "Benfica": "benfica", "Bodoe Glimt": "bod-glimt", "Dortmund": "borussia-dortmund",
    "Chelsea": "chelsea", "Brugge": "club-brugge", "FC Kobenhavn": "copenhagen",
    "Frankfurt": "eintracht-frankfurt", "Galatasaray": "galatasaray", "Inter": "inter",
    "Juventus": "juventus", "Kairat": "kairat-almaty", "Leverkusen": "leverkusen",
    "Liverpool": "liverpool", "Man City": "manchester-city", "Marseille": "marseille",
    "Monaco": "monaco", "Napoli": "napoli", "Newcastle": "newcastle", "Olympiakos": "olympiacos",
    "Paphos": "pafos", "Paris SG": "paris-saint-germain", "PSV": "psv", "Karabakh Agdam": "qarabag",
    "Real Madrid": "real-madrid", "Slavia Praha": "slavia-praha", "Sporting": "sporting-cp",
    "Tottenham": "tottenham", "St Gillis": "union-sg", "Villarreal": "villarreal",
}


# --------------------------------------------------------------------------- data
def load_draw(name):
    return json.loads((DATA / "draws" / f"{name}.json").read_text())


def elo_snapshot():
    out = {}
    with (DATA / "elo" / "clubelo_2025-08-01.csv").open() as f:
        for row in csv.DictReader(f):
            if row["Club"] in ELO_NAME_TO_SLUG:
                out[ELO_NAME_TO_SLUG[row["Club"]]] = float(row["Elo"])
    return out


def standings(d):
    """Final table from the recorded scores: points, goal difference, goals for, wins, id."""
    pts, gd, gf, wins = (defaultdict(int) for _ in range(4))
    for e in d["edges"]:
        h, a, hg, ag = e["source"], e["target"], e.get("homeGoals"), e.get("awayGoals")
        if hg is None or ag is None:
            continue
        gd[h] += hg - ag
        gd[a] += ag - hg
        gf[h] += hg
        gf[a] += ag
        if hg > ag:
            pts[h] += 3
            wins[h] += 1
        elif hg < ag:
            pts[a] += 3
            wins[a] += 1
        else:
            pts[h] += 1
            pts[a] += 1
    teams = [n["id"] for n in d["nodes"]]
    return sorted(teams, key=lambda t: (-pts[t], -gd[t], -gf[t], -wins[t], t))


# --------------------------------------------------------------------------- match model
def poisson(mu, rng):
    L, k, p = math.exp(-mu), 0, 1.0
    while True:
        k += 1
        p *= rng.random()
        if p < L:
            return k - 1


def outcome_probs(elo_h, elo_a):
    E = 1.0 / (1.0 + 10 ** (-((elo_h + HFA_ELO) - elo_a) / 400.0))
    return (1.0 - DRAW_PROB) * E, DRAW_PROB, (1.0 - DRAW_PROB) * (1.0 - E)


def sample_goals(p_home, p_away, rng):
    r = rng.random()
    outcome = "H" if r < p_home else "D" if r < 1.0 - p_away else "A"
    ratio = p_home / max(p_home + p_away, 1e-9)
    mu_h = max(0.3, min(4.0, 1.6 * math.sqrt(max(ratio, 0.01) / max(1 - ratio, 0.01))))
    mu_a = max(0.3, min(4.0, 1.6 * math.sqrt(max(1 - ratio, 0.01) / max(ratio, 0.01))))
    for _ in range(20):
        h, a = poisson(mu_h, rng), poisson(mu_a, rng)
        if ("H" if h > a else "A" if a > h else "D") == outcome:
            return h, a
    if outcome == "H":
        return max(1, poisson(mu_h, rng)), 0
    if outcome == "A":
        return 0, max(1, poisson(mu_a, rng))
    g = poisson((mu_h + mu_a) / 2, rng)
    return g, g


def simulate_season(d, elo, n_sims, seed):
    """Rank orders of the 36 teams over n_sims simulated league phases of draw d."""
    teams = [n["id"] for n in d["nodes"]]
    rng = random.Random(seed)
    ranks = []
    for _ in range(n_sims):
        pts, gd, gf, wins = ({t: 0 for t in teams} for _ in range(4))
        for e in d["edges"]:
            h, a = e["source"], e["target"]
            ph, _, pa = outcome_probs(elo[h], elo[a])
            hg, ag = sample_goals(ph, pa, rng)
            gd[h] += hg - ag
            gd[a] += ag - hg
            gf[h] += hg
            gf[a] += ag
            if hg > ag:
                pts[h] += 3
                wins[h] += 1
            elif hg < ag:
                pts[a] += 3
                wins[a] += 1
            else:
                pts[h] += 1
                pts[a] += 1
        ranks.append(sorted(teams, key=lambda t: (-pts[t], -gd[t], -gf[t], -wins[t], t)))
    return ranks


def joint_top(ranks, group, k=24):
    g = set(group)
    return sum(g.issubset(r[:k]) for r in ranks) / len(ranks)


# --------------------------------------------------------------------------- experiments
def _points(elo_a, elo_b, rng):
    """Neutral-venue result of a vs b: (points a, points b), decisive results DECISIVE_A (85%) of the time."""
    pa = 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400))
    r = rng.random()
    if r < pa * DECISIVE_A:
        return 3, 0
    if r < pa * DECISIVE_A + (1 - pa) * DECISIVE_A:
        return 0, 3
    return 1, 1


def mechanism(sims, seed=42):
    rng = random.Random(seed)
    elos = sorted(elo_snapshot().values())
    median = elos[len(elos) // 2]
    pool = [e for e in elos if e != median]
    # top-24 threshold: 24th-best points total in random 8-opponent seasons of the field
    th = []
    for _ in range(1000):
        tot = []
        for te in elos:
            opps = rng.sample([e for e in elos if e != te], 8)
            tot.append(sum(_points(te, oe, rng)[0] for oe in opps))
        tot.sort(reverse=True)
        th.append(tot[23])
    threshold = sum(th) / len(th)
    curves = {}
    for k in (5, 6):
        pairs = list(combinations(range(k), 2))
        rows = []
        for m in range(len(pairs) + 1):
            hit_all = hit_km1 = 0
            for _ in range(sims):
                internal = rng.sample(pairs, m)
                deg = [0] * k
                for i, j in internal:
                    deg[i] += 1
                    deg[j] += 1
                pts = [0] * k
                for i, j in internal:
                    a, b = _points(median, median, rng)
                    pts[i] += a
                    pts[j] += b
                for i in range(k):
                    for oe in rng.sample(pool, 8 - deg[i]):
                        pts[i] += _points(median, oe, rng)[0]
                adv = sum(p >= threshold for p in pts)
                hit_all += adv == k
                hit_km1 += adv >= k - 1
            rows.append([m, hit_all / sims, hit_km1 / sims])
        curves[str(k)] = rows
        print(f"k={k}: P_all {rows[0][1]:.4f} -> {rows[-1][1]:.4f}; P_km1 {rows[0][2]:.4f} -> {rows[-1][2]:.4f}",
              flush=True)
    return {"median_elo": median, "threshold": threshold, "sims": sims, "seed": seed, "curves": curves}


def matched_controls(d, elo, grp, n_base=200, max_internal=2, min_internal=0):
    """The n_base five-sets of draw d with between min_internal and max_internal internal matches that are closest
    to grp member by member (sorted Elo vectors, L1 distance), searched over all C(36,5) sets. They depend only on
    the ratings and the draw, not on the match model. The default (0 to 2) gives the sparse controls; 5 to 6 gives
    groups at the density that both fixes still allow (at most six internal matches)."""
    teams = [n["id"] for n in d["nodes"]]
    adj = {t: set() for t in teams}
    for e in d["edges"]:
        adj[e["source"]].add(e["target"])
        adj[e["target"]].add(e["source"])
    ce = sorted(elo[t] for t in grp)
    cand = []
    for g in combinations(teams, 5):
        if min_internal <= sum(g[j] in adj[g[i]] for i in range(5) for j in range(i + 1, 5)) <= max_internal:
            cand.append((sum(abs(x - y) for x, y in zip(sorted(elo[t] for t in g), ce)), g))
    cand.sort()
    return [list(g) for _, g in cand[:n_base]]


def observed():
    """Observed results of the completed league phases (the draws in data/draws with recorded scores, OBSERVED: the
    five phases of cases() and the 2024/25 Conference League; the 2026/27 phases have none yet): matches, home wins, draws and away wins per competition and pooled; the home side's
    expected score s (win 1, draw 1/2) and the Elo home advantage it implies, 400 log10(s / (1 - s)) (every team
    plays one home and one away match against each pot, so the mean rating difference is about zero); the numbers
    of home and away matches per team in each of these phases; and, to compare, the mean draw probability of
    model (c) (team_effects.py: independent Poisson goals whose means follow the Elo difference, neutral venue)
    over the 144 matches of the real 2025/26 draw.

      python3 code/implications.py observed
    Output: out/implications/observed_rates.json
    """
    from team_effects import goal_rates                       # model (c); team_effects imports this module itself
    keys = ("matches", "home_wins", "draws", "away_wins")
    counts, venues = {}, {}
    for path in sorted((DATA / "draws").glob("*.json")):
        d = json.loads(path.read_text())
        sc = [(e["homeGoals"], e["awayGoals"]) for e in d["edges"]
              if e.get("homeGoals") is not None and e.get("awayGoals") is not None]
        if not sc:
            continue                                            # not played yet (no scores, no venues)
        assert len(sc) == len(d["edges"]), path.stem            # a completed phase has every score
        home, away = defaultdict(int), defaultdict(int)         # (home, away) matches per team; source = home
        for e in d["edges"]:
            home[e["source"]] += 1
            away[e["target"]] += 1
        venues[path.stem] = sorted({(home[t], away[t]) for t in (x["id"] for x in d["nodes"])})
        counts[path.stem] = dict(zip(keys, (len(sc), sum(h > a for h, a in sc), sum(h == a for h, a in sc),
                                            sum(h < a for h, a in sc))))
    assert sorted(counts) == OBSERVED                           # cases()'s five phases and the 2024/25 UECL

    def rates(names):
        t = {k: sum(counts[x][k] for x in names) for k in keys}
        p, s = t["draws"] / t["matches"], (t["home_wins"] + t["draws"] / 2) / t["matches"]
        return {**t, "phases": sorted(names), "draw_rate": p, "draw_rate_se": math.sqrt(p * (1 - p) / t["matches"]),
                "home_expected_score": s, "implied_hfa_elo": 400 * math.log10(s / (1 - s))}

    comps = sorted({x.split("-")[0] for x in counts})
    out = {"phases": counts, "by_competition": {c: rates([x for x in counts if x.split("-")[0] == c]) for c in comps},
           "all": rates(list(counts)), "home_away_per_team": venues}
    d = load_draw("ucl-25-26")                                  # model (c) on the real 2025/26 draw
    snap = elo_snapshot()
    ids = [x["id"] for x in d["nodes"]]
    ix = {t: i for i, t in enumerate(ids)}
    mu = goal_rates(np.array([snap[t] for t in ids]))           # expected goals of i against j
    k = np.arange(16)                                           # goals 0..15, as in team_effects.match_points
    fact = np.array([math.factorial(int(x)) for x in k], dtype=float)
    pmf = lambda m: np.exp(-m) * m ** k / fact                  # Poisson probabilities of 0..15 goals
    pd = [float((pmf(mu[ix[e["source"]], ix[e["target"]]]) * pmf(mu[ix[e["target"]], ix[e["source"]]])).sum())
          for e in d["edges"]]                                  # P(equal scores) for each of the 144 matches
    out["model_c"] = {"draw": "ucl-25-26", "matches": len(pd), "mean_draw_prob": float(np.mean(pd))}
    for name, r in [*out["by_competition"].items(), ("all", out["all"])]:
        print(f"{name:5s} {r['draws']}/{r['matches']} drawn = {r['draw_rate']:.1%} (SE {r['draw_rate_se']:.1%}), "
              f"home expected score {r['home_expected_score']:.3f} = {r['implied_hfa_elo']:.0f} Elo")
    print(f"model (c), real 2025/26 draw: mean draw probability {np.mean(pd):.1%} over {len(pd)} matches")
    return out


def sensitivity(sims=20000, seed=42, draw_probs=(0.15, 0.20, 0.25, 0.30), hfas=(50.0, 100.0), n_base=200,
                max_internal=2):
    """Model (b) sensitivity of the headline reduction (g2): the 2025/26 nine-match group against its member-matched
    sparse controls, for every draw rate x home advantage. The module constants DRAW_PROB and HFA_ELO are set for
    each run and restored afterwards; the controls are the same in every setting. With the default seed the first
    10,000 seasons of the (0.25, 100) setting are those of g2.json."""
    global DRAW_PROB, HFA_ELO
    d = load_draw("ucl-25-26")
    elo = elo_snapshot()
    near = matched_controls(d, elo, G2, n_base, max_internal)
    saved, rows = (DRAW_PROB, HFA_ELO), []
    try:
        for dp in draw_probs:
            for hfa in hfas:
                DRAW_PROB, HFA_ELO = dp, hfa
                ranks = simulate_season(d, elo, sims, seed)
                p = joint_top(ranks, G2)
                nm = statistics.mean(joint_top(ranks, g) for g in near)
                rows.append({"draw_prob": dp, "hfa_elo": hfa, "joint_top24": p, "se": math.sqrt(p * (1 - p) / sims),
                             "matched_mean": nm, "matched_reduction": (nm - p) / nm})
                print(f"draw rate {dp:.2f}, HFA {hfa:.0f}: joint {p:.4f}, controls {nm:.4f}, "
                      f"reduction {(nm - p) / nm:.1%}", flush=True)
    finally:
        DRAW_PROB, HFA_ELO = saved
    red = [r["matched_reduction"] for r in rows]
    return {"sims": sims, "seed": seed, "group": G2, "matched_n": len(near), "rows": rows,
            "reduction_min": min(red), "reduction_max": max(red)}


def observed_g2(sims=20000, seed=42):
    """The headline reduction at the observed rates: sensitivity() for the single setting of the pooled draw rate
    and implied Elo home advantage of the completed league phases (observed_rates.json, key "all"), with the same
    seed and the same 200 member-matched sparse controls as g2.json and g2_sensitivity.json.

      python3 code/implications.py observed_g2 --sims 20000
    Output: out/implications/g2_observed.json
    """
    ob = json.loads((OUT / "observed_rates.json").read_text())["all"]
    res = sensitivity(sims, seed, draw_probs=(ob["draw_rate"],), hfas=(ob["implied_hfa_elo"],))
    res["observed"] = {k: ob[k] for k in ("phases", "matches", "draw_rate", "implied_hfa_elo")}
    return res


def g2_boot(sims=10000, seed=42, n_base=200, B=2000, boot_seed=0, tol=TOL_COARSE, max_internal=2):
    """95% bootstrap intervals for g2's two member-matched reductions of the nine-match group (G2): against the close
    sparse controls (0 to max_internal internal matches) and against the close controls with five or six internal
    matches. It replays g2's seasons (simulate_season, same seed) and controls (matched_controls), and builds 0/1
    indicators over seasons (all five in the top 24) for the group and for every control. Each of the B replicates
    resamples the seasons (shared by the group and both control sets) and, for each control set, the controls, and
    gives 1 - mean(group) / mean(controls); the interval is the 2.5% and 97.5% percentiles. It also redraws g2's coarse
    controls (total Elo within tol, at most max_internal internal matches) and records their internal-match range.
    Every point estimate equals the one in g2.json (asserted).

      python3 code/implications.py g2_boot --sims 10000
    Output: out/implications/g2_boot.json
    """
    ref = json.loads((OUT / "g2.json").read_text())
    rc = ref["clusters"]["G2"]
    assert ref["sims"] == sims and ref["seed"] == seed and rc["teams"] == G2
    d = load_draw("ucl-25-26")
    elo = elo_snapshot()
    teams = [n["id"] for n in d["nodes"]]
    ix = {t: i for i, t in enumerate(teams)}
    adj = {t: set() for t in teams}
    for e in d["edges"]:
        adj[e["source"]].add(e["target"])
        adj[e["target"]].add(e["source"])
    internal = lambda g: sum(g[j] in adj[g[i]] for i in range(5) for j in range(i + 1, 5))
    ranks = simulate_season(d, elo, sims, seed)
    top = np.zeros((sims, len(teams)), dtype=bool)                 # top[s, i]: team i in the top 24 of season s
    for s_, r in enumerate(ranks):
        top[s_, [ix[t] for t in r[:24]]] = True
    ind = lambda g: top[:, [ix[t] for t in g]].all(1).astype(float)   # 0/1 over seasons
    gi = ind(G2)
    assert abs(gi.mean() - rc["joint_top24"]) < 1e-12

    # the coarse controls, drawn exactly as in g2()
    target, rng, picked, tries = sum(elo[t] for t in G2), random.Random(seed), [], 0
    while len(picked) < n_base and tries < 100000:
        tries += 1
        g = rng.sample(teams, 5)
        if target * (1 - tol) <= sum(elo[t] for t in g) <= target * (1 + tol) and internal(g) <= max_internal:
            picked.append(g)
    cm = statistics.mean(ind(g).mean() for g in picked)
    assert abs(cm - rc["baseline_mean"]) < 1e-12
    out = {"sims": sims, "seed": seed, "B": B, "boot_seed": boot_seed, "group": G2, "n_base": n_base,
           "coarse": {"n": len(picked), "tol": tol, "max_internal": max_internal, "mean": cm,
                      "reduction": 1 - gi.mean() / cm, "internal": [min(map(internal, picked)),
                                                                   max(map(internal, picked))]}}
    sets = {"sparse": (matched_controls(d, elo, G2, n_base, max_internal), "matched"),
            "c56": (matched_controls(d, elo, G2, n_base, max_internal=6, min_internal=5), "matched56")}
    mats = {k: np.array([ind(g) for g in gs]) for k, (gs, _) in sets.items()}    # controls x seasons
    for k, (gs, key) in sets.items():
        red = 1 - gi.mean() / mats[k].mean()
        assert abs(red - rc[f"{key}_reduction"]) < 1e-12, (k, red)
        out[k] = {"n": len(gs), "reduction": red, "internal": [min(map(internal, gs)), max(map(internal, gs))]}
    brng = np.random.default_rng(boot_seed)
    reps = {k: np.empty(B) for k in sets}
    gint, imats = gi.astype(np.int64), {k: M.astype(np.int64) for k, M in mats.items()}   # exact integer counts
    for b in range(B):
        s_ = brng.integers(0, sims, sims)                          # the same resampled seasons for all
        gm = int(gint[s_].sum()) / sims
        for k, M in imats.items():
            c_ = np.bincount(brng.integers(0, len(M), len(M)), minlength=len(M))   # resampled controls (counts)
            hits = int((c_ @ M)[s_].sum())                         # resampled (control, season) pairs, all five in
            reps[k][b] = 1 - gm / (hits / (len(M) * sims))         # the top 24
    for k in sets:
        lo, hi = np.percentile(reps[k], [2.5, 97.5])
        out[k].update({"lo": float(lo), "hi": float(hi), "boot_sd": float(reps[k].std(ddof=1))})
        print(f"{k}: reduction {out[k]['reduction']:.1%}, 95% bootstrap interval {lo:.1%}-{hi:.1%}", flush=True)
    return out


def g2(sims, seed=42, n_base=200, tol=TOL_COARSE, max_internal=2):
    d = load_draw("ucl-25-26")
    elo = elo_snapshot()
    teams = [n["id"] for n in d["nodes"]]
    assert all(t in elo for t in teams)
    ranks = simulate_season(d, elo, sims, seed)
    adj = {t: set() for t in teams}
    for e in d["edges"]:
        adj[e["source"]].add(e["target"])
        adj[e["target"]].add(e["source"])

    def internal(g):
        return sum(g[j] in adj[g[i]] for i in range(5) for j in range(i + 1, 5))

    res = {"sims": sims, "seed": seed, "clusters": {}}
    for name, grp in (("G2", G2), ("G3", G3)):
        p = joint_top(ranks, grp)
        target = sum(elo[t] for t in grp)
        rng = random.Random(seed)
        picked, tries = [], 0
        while len(picked) < n_base and tries < 100000:
            tries += 1
            g = rng.sample(teams, 5)
            if target * (1 - tol) <= sum(elo[t] for t in g) <= target * (1 + tol) and internal(g) <= max_internal:
                picked.append(g)
        base = [joint_top(ranks, g) for g in picked]
        bm = statistics.mean(base)
        res["clusters"][name] = {"teams": grp, "internal": internal(grp), "joint_top24": p,
                                 "baseline_n": len(picked), "baseline_mean": bm,
                                 "baseline_std": statistics.stdev(base), "relative_reduction": (bm - p) / bm}
        # tighter controls: the n_base sparse five-sets closest to the cluster member by member
        ce = sorted(elo[t] for t in grp)
        near = matched_controls(d, elo, grp, n_base, max_internal)
        nb = [joint_top(ranks, g) for g in near]
        nm = statistics.mean(nb)
        # dependence: joint probability over the product of the members' own probabilities
        marg = {t: sum(t in r[:24] for r in ranks) / len(ranks) for t in teams}
        dep = lambda g: joint_top(ranks, g) / math.prod(marg[t] for t in g)
        gap = lambda gs: max(max(abs(x - y) for x, y in zip(sorted(elo[t] for t in g), ce)) for g in gs)
        res["clusters"][name].update({
            "matched_n": len(near), "matched_mean": nm, "matched_max_member_gap": gap(near),
            "matched_reduction": (nm - p) / nm, "members_p24": {t: marg[t] for t in grp},
            "dependence_ratio": dep(grp), "dependence_ratio_matched": statistics.mean(dep(g) for g in near)})
        # what a cap buys: the closest groups at the density both fixes still allow (five or six internal matches)
        near56 = matched_controls(d, elo, grp, n_base, max_internal=6, min_internal=5)
        nm56 = statistics.mean(joint_top(ranks, g) for g in near56)
        res["clusters"][name].update({
            "matched56_n": len(near56), "matched56_mean": nm56, "matched56_max_member_gap": gap(near56),
            "matched56_reduction": (nm56 - p) / nm56,
            "dependence_ratio_matched56": statistics.mean(dep(g) for g in near56),
            "matched_internal": [min(map(internal, near)), max(map(internal, near))],       # range over controls
            "matched56_internal": [min(map(internal, near56)), max(map(internal, near56))]})
        print(f"{name} ({internal(grp)} internal) joint top-24 {p:.4f}, baseline {bm:.4f} (n={len(picked)}), "
              f"reduction {(bm - p) / bm:.1%}; close sparse controls {nm:.4f} ({(nm - p) / nm:.1%}); "
              f"close controls with 5-6 internal {nm56:.4f} ({(nm56 - p) / nm56:.1%})", flush=True)
    return res


def cases(balance=3.5, n_base=100, tol=0.10, min_gap=3):
    coefs = json.loads((DATA / "coefficients" / "dataset_coefs.json").read_text())
    rows = []
    for season in COMPLETED:
        d = load_draw(season)
        top24 = set(standings(d)[:24])
        teams = [n["id"] for n in d["nodes"]]
        label = {n["id"]: n["label"] for n in d["nodes"]}
        n = len(teams)
        ix = {t: i for i, t in enumerate(teams)}
        A = np.zeros((n, n), dtype=np.int8)
        for e in d["edges"]:
            A[ix[e["source"]], ix[e["target"]]] = A[ix[e["target"]], ix[e["source"]]] = 1
        coef = np.array([coefs[season][t]["coef"] for t in teams])
        top = np.array([t in top24 for t in teams], dtype=np.int8)
        for k in (5, 6):
            idx = np.array(list(combinations(range(n), k)), dtype=np.int32)
            m = np.zeros(len(idx), dtype=np.int32)
            for i in range(k):
                for j in range(i + 1, k):
                    m += A[idx[:, i], idx[:, j]]
            c = coef[idx]
            srt = -np.sort(-c, axis=1)
            M = int(m.max())
            at = np.nonzero(m == M)[0]
            i = int(at[np.argmax(c[at].mean(1))])                 # highest mean coefficient at max density
            ratio = float(srt[i, 0] / max(srt[i, -1], 1e-9))
            mask = m <= M - min_gap
            diff = np.abs(srt[mask] - srt[i]).sum(1)
            good = diff / srt[i].sum() <= tol
            order = np.argsort(diff[good], kind="stable")[:n_base]
            hits = top[idx[mask][good][order]].sum(1)
            actual = int(top[idx[i]].sum())
            bm, bs = float(hits.mean()), float(hits.std(ddof=1))
            rows.append({"season": season, "k": k, "M": M, "ratio": ratio,
                         "kind": "balanced" if ratio <= balance else "weak-link",
                         "cluster": [label[teams[j]] for j in idx[i]], "actual_top24": actual,
                         "baseline_n": int(len(hits)), "baseline_mean": bm, "baseline_std": bs,
                         "delta_sigma": (actual - bm) / bs if bs else None})
            r = rows[-1]
            print(f"{season} k={k} M={M} ratio={ratio:.1f} {r['kind']:<9} {actual}/{k} "
                  f"base {bm:.2f}±{bs:.2f} d/s {r['delta_sigma']:+.2f}  {', '.join(r['cluster'])}")
    return {"balance_ratio": balance, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["mechanism", "g2", "sensitivity", "cases", "observed", "observed_g2",
                                           "g2_boot"])
    ap.add_argument("--sims", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.experiment == "mechanism":
        res = mechanism(a.sims or 20000)
    elif a.experiment == "g2":
        res = g2(a.sims or 10000)
    elif a.experiment == "sensitivity":
        res = sensitivity(a.sims or 20000)
    elif a.experiment == "observed":
        res = observed()
    elif a.experiment == "observed_g2":
        res = observed_g2(a.sims or 20000)
    elif a.experiment == "g2_boot":
        res = g2_boot(a.sims or 10000)
    else:
        res = cases()
    name = {"sensitivity": "g2_sensitivity", "observed": "observed_rates",
            "observed_g2": "g2_observed"}.get(a.experiment, a.experiment)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
