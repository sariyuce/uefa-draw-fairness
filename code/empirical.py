"""Empirical facts about the eight real draws: dense-group counts, the named densest groups, what became of
them, and the forward-looking 2026/27 six-team groups.

  python3 code/empirical.py counts        five-team groups with >= 7, >= 8, = 9 internal matches; four-team
                                          groups with >= 5, = 6 (asserts >= 7 equals real_draws.json n5_dense)
  python3 code/empirical.py named         densest five- and six-team groups of every draw, with missing pairs,
                                          checked against the blog's named groups
  python3 code/empirical.py outcomes      completed seasons: top-24 finishes and final ranks of the densest
                                          five-team groups (final table from implications.standings)
  python3 code/empirical.py predictions   2026/27: six-team groups at maximum density, balanced (max/min UEFA
                                          coefficient <= 3.5) or weak-link, and the anatomy of each balanced one
  python3 code/empirical.py all           all four, in order
Output: out/empirical/{counts,named,outcomes,predictions}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import clusters  # noqa: E402
from implications import COMPLETED, load_draw, standings  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "out" / "empirical"
DRAWS = ["ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27", "uecl-24-25", "uecl-25-26", "uecl-26-27"]
NEXT = ["ucl-26-27", "uel-26-27", "uecl-26-27"]
LIST_MAX = 5            # list tied densest groups when there are at most this many
BALANCE = 3.5           # balanced: strongest coefficient at most 3.5 x the weakest (as implications.cases)

# Named groups in paper/blog.md (labels as in data/draws), with the internal-match count claimed there
BLOG5 = {
    "ucl-24-25": (["Bayer Leverkusen", "Atlético Madrid", "Feyenoord", "Red Bull Salzburg", "Sparta Prague"], 9),
    "ucl-25-26": (["Napoli", "Benfica", "Chelsea", "Ajax", "Qarabağ"], 9),
    "uel-24-25": (["Roma", "Tottenham Hotspur", "AZ", "Galatasaray", "IF Elfsborg"], 9),
    "uel-25-26": (["Feyenoord", "Braga", "Red Star Belgrade", "Celtic", "Sturm Graz"], 8),
    "uecl-25-26": (["AZ", "Slovan Bratislava", "Rayo Vallecano", "Jagiellonia Białystok", "Shkëndija"], 7),
}
UCL2526_MISSING = [["Napoli", "Ajax"]]
BLOG_OUTCOME_UCL2425 = {"top24": ["Bayer Leverkusen", "Atlético Madrid", "Feyenoord"],
                        "missed": ["Red Bull Salzburg", "Sparta Prague"]}
DRAFT6 = {   # the earlier draft's two balanced UCL 2026/27 groups at 11 of 15, with the blog's anatomy claims
    "A": {"teams": ["Paris Saint-Germain", "Manchester City", "Barcelona", "Sporting CP", "Aston Villa", "Galatasaray"],
          "claims": {"weak_internal_pairs": [["Sporting CP", "Galatasaray"], ["Aston Villa", "Galatasaray"]],
                     "weak_weak_exactly_two": True, "each_weak_plays_two_strong": True,
                     "external": {"Galatasaray": 4}}},
    "B": {"teams": ["Bayern Munich", "Arsenal", "Borussia Dortmund", "Real Betis", "Lille", "Bodø/Glimt"],
          "claims": {"internal_opponents": {"Real Betis": ["Bayern Munich", "Arsenal", "Borussia Dortmund", "Lille"]},
                     "weak_internal_pairs": [["Lille", "Real Betis"], ["Lille", "Bodø/Glimt"]],
                     "external": {"Real Betis": 4}}},
}
BLOG_WEAKEST = {"uel-26-27": "Lillestrøm", "uecl-26-27": "Kairat"}   # blog: the clearly-weakest team there


# --------------------------------------------------------------------------- helpers
class Draw:
    def __init__(self, name):
        self.name = name
        self.d = load_draw(name)
        self.teams = [x["id"] for x in self.d["nodes"]]
        self.label = {x["id"]: x["label"] for x in self.d["nodes"]}
        self.pot = {x["id"]: x["pot"] for x in self.d["nodes"]}
        self.ix = {t: i for i, t in enumerate(self.teams)}
        self.byl = {x["label"]: x["id"] for x in self.d["nodes"]}
        n = len(self.teams)
        self.adj = clusters.adjacency(n, [(self.ix[e["source"]], self.ix[e["target"]]) for e in self.d["edges"]])
        self.nbr = {t: {self.teams[j] for j in np.nonzero(self.adj[self.ix[t]])[0]} for t in self.teams}
        self.scored = sum(e.get("homeGoals") is not None and e.get("awayGoals") is not None for e in self.d["edges"])
        self.matches = len(self.d["edges"])

    def internal(self, k):
        return clusters.internal_edges(self.adj, k)

    def subsets(self, k):
        return clusters._subsets(len(self.teams), k)

    def group_info(self, ids):
        ids = sorted(ids, key=lambda t: (self.pot[t], self.teams.index(t)))
        missing = [[self.label[a], self.label[b]] for a, b in combinations(ids, 2) if b not in self.nbr[a]]
        m = len(list(combinations(ids, 2))) - len(missing)
        return {"teams": [self.label[t] for t in ids], "ids": ids, "pots": [self.pot[t] for t in ids],
                "internal": m, "missing_pairs": missing}

    def densest(self, k):
        e = self.internal(k)
        M = int(e.max())
        at = np.nonzero(e == M)[0]
        groups = [[self.teams[j] for j in self.subsets(k)[i]] for i in at]
        return M, groups

    def find(self, labels, k):
        """internal count of a labelled group."""
        ids = [self.byl[l] for l in labels]
        return self.group_info(ids)


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    print(f"wrote out/empirical/{name}.json")


# --------------------------------------------------------------------------- counts
def cmd_counts(a):
    real = {r["draw"]: r for r in json.loads((ROOT / "out" / "analysis" / "real_draws.json").read_text())}
    rows = []
    for name in DRAWS:
        D = Draw(name)
        e5, e4 = D.internal(5), D.internal(4)
        r = {"draw": name, "n5_ge7": int((e5 >= 7).sum()), "n5_ge8": int((e5 >= 8).sum()),
             "n5_eq9": int((e5 == 9).sum()), "n5_eq10": int((e5 == 10).sum()),
             "n4_ge5": int((e4 >= 5).sum()), "n4_eq6": int((e4 == 6).sum())}
        assert r["n5_ge7"] == real[name]["n5_dense"], (name, r["n5_ge7"], real[name]["n5_dense"])
        r["n5_ge7_matches_real_draws_json"] = True
        rows.append(r)
        print(r)
    dump("counts", {"rows": rows, "note": "n5_ge7 asserted equal to out/analysis/real_draws.json n5_dense"})


# --------------------------------------------------------------------------- named
def cmd_named(a):
    out = {"list_max": LIST_MAX, "draws": {}, "checks": [], "mismatches": []}
    for name in DRAWS:
        D = Draw(name)
        rec = {}
        for k in (5, 6):
            M, groups = D.densest(k)
            r = {"k": k, "max_internal": M, "of": k * (k - 1) // 2, "n_tied": len(groups)}
            if len(groups) <= LIST_MAX:
                r["groups"] = [D.group_info(g) for g in groups]
            rec[str(k)] = r
            print(name, k, M, len(groups), [", ".join(D.label[t] for t in g) for g in groups[:LIST_MAX]])
        out["draws"][name] = rec
        if name in BLOG5:
            labels, claim = BLOG5[name]
            info = D.find(labels, 5)
            M5, groups5 = D.densest(5)
            is_densest = sorted(info["ids"]) in [sorted(g) for g in groups5]
            chk = {"draw": name, "blog_group": labels, "blog_internal": claim, "actual_internal": info["internal"],
                   "missing_pairs": info["missing_pairs"], "draw_max5": M5, "among_densest": is_densest,
                   "n_tied_at_max": len(groups5),
                   "ok": info["internal"] == claim and is_densest}
            out["checks"].append(chk)
            if not chk["ok"]:
                out["mismatches"].append(chk)
            print("  blog check:", chk)
    # UCL 2025/26: the unique nine-match group and its single missing pair
    u = out["draws"]["ucl-25-26"]["5"]
    g = u["groups"][0]
    assert u["max_internal"] == 9 and u["n_tied"] == 1, u
    assert sorted(g["teams"]) == sorted(BLOG5["ucl-25-26"][0]), g
    assert sorted(map(sorted, g["missing_pairs"])) == sorted(map(sorted, UCL2526_MISSING)), g
    out["ucl_25_26_confirmed"] = {"group": g["teams"], "internal": 9, "missing_pairs": g["missing_pairs"],
                                  "unique": True}
    dump("named", out)


# --------------------------------------------------------------------------- outcomes
def cmd_outcomes(a):
    out = {"seasons": {}, "checks": []}
    for name in COMPLETED:
        D = Draw(name)
        assert D.scored == D.matches, (name, D.scored, D.matches)
        order = standings(D.d)
        rank = {t: i + 1 for i, t in enumerate(order)}
        M, groups = D.densest(5)

        def one(ids):
            info = D.group_info(ids)
            info["ranks"] = {D.label[t]: rank[t] for t in info["ids"]}
            info["top24"] = [D.label[t] for t in info["ids"] if rank[t] <= 24]
            info["missed"] = [D.label[t] for t in info["ids"] if rank[t] > 24]
            info["n_top24"] = len(info["top24"])
            return info

        rec = {"max_internal": M, "n_tied": len(groups), "final_table": [D.label[t] for t in order]}
        if len(groups) <= LIST_MAX:
            rec["groups"] = [one(g) for g in groups]
        else:          # too many to list in `named`: summarise, and give the blog's group explicitly
            dist = {}
            for g in groups:
                c = sum(rank[t] <= 24 for t in g)
                dist[c] = dist.get(c, 0) + 1
            rec["n_top24_distribution"] = {str(k): v for k, v in sorted(dist.items())}
            rec["mean_n_top24"] = float(np.mean([sum(rank[t] <= 24 for t in g) for g in groups]))
        if name in BLOG5:
            rec["blog_group"] = one([D.byl[l] for l in BLOG5[name][0]])
        out["seasons"][name] = rec
        for g in rec.get("groups", []):
            print(name, M, g["teams"], "top24:", g["top24"], "ranks:", g["ranks"])
        if "groups" not in rec:
            print(name, M, f"{len(groups)} tied; top-24 counts", rec["n_top24_distribution"],
                  "| blog group:", rec["blog_group"]["ranks"])
    b = out["seasons"]["ucl-24-25"]["blog_group"]
    chk = {"claim": "UCL 24/25: Leverkusen, Atletico, Feyenoord made the top 24; Salzburg and Sparta did not",
           "top24": b["top24"], "missed": b["missed"], "ranks": b["ranks"],
           "ok": sorted(b["top24"]) == sorted(BLOG_OUTCOME_UCL2425["top24"])
           and sorted(b["missed"]) == sorted(BLOG_OUTCOME_UCL2425["missed"])}
    out["checks"].append(chk)
    print(chk)
    dump("outcomes", out)


# --------------------------------------------------------------------------- predictions
def cmd_predictions(a):
    coefs = json.loads((ROOT / "data" / "coefficients" / "dataset_coefs.json").read_text())
    out = {"balance_ratio": BALANCE, "draws": {}, "draft_checks": [], "mismatches": [], "results": {}}
    for name in NEXT:
        D = Draw(name)
        coef = {t: coefs[name][t]["coef"] for t in D.teams}
        deg = int(D.adj.sum(1).max())
        M, groups = D.densest(6)
        rows = []
        for g in groups:
            info = D.group_info(g)
            cs = {t: coef[t] for t in info["ids"]}
            ratio = max(cs.values()) / min(cs.values())
            info["coef"] = {D.label[t]: cs[t] for t in info["ids"]}
            info["ratio"] = ratio
            info["kind"] = "balanced" if ratio <= BALANCE else "weak-link"
            weakest = min(info["ids"], key=lambda t: cs[t])
            info["weakest"] = D.label[weakest]
            if info["kind"] == "balanced":
                by = sorted(info["ids"], key=lambda t: -cs[t])
                strong, weak = by[:3], by[3:]
                info["strong3"] = [D.label[t] for t in strong]
                info["weak3"] = []
                for t in weak:
                    io = [u for u in info["ids"] if u in D.nbr[t]]
                    ex = sorted(D.nbr[t] - set(info["ids"]), key=lambda u: (D.pot[u], D.teams.index(u)))
                    info["weak3"].append({
                        "team": D.label[t], "coef": cs[t], "pot": D.pot[t],
                        "internal_opponents": [D.label[u] for u in io],
                        "internal_strong": [D.label[u] for u in io if u in strong],
                        "internal_weak": [D.label[u] for u in io if u in weak],
                        "n_external": len(ex), "external_opponents": [D.label[u] for u in ex]})
                    assert len(io) + len(ex) == deg
            rows.append(info)
            print(name, M, info["kind"], f"{ratio:.2f}", info["teams"])
        out["draws"][name] = {"max_internal": M, "of": 15, "n_groups": len(groups),
                              "n_balanced": sum(r["kind"] == "balanced" for r in rows),
                              "n_weak_link": sum(r["kind"] == "weak-link" for r in rows), "groups": rows}
        if name in BLOG_WEAKEST:
            wl = [r for r in rows if r["kind"] == "weak-link"]
            chk = {"draw": name, "blog": f"max-density six-team group(s) have one clearly weakest team: "
                                         f"{BLOG_WEAKEST[name]}",
                   "n_groups": len(rows), "n_weak_link": len(wl),
                   "weakest_per_group": [r["weakest"] for r in rows],
                   "ratios": [round(r["ratio"], 2) for r in rows],
                   "all_weak_link_with_blog_weakest": all(r["kind"] == "weak-link" and r["weakest"] == BLOG_WEAKEST[name]
                                                         for r in rows)}
            out["draft_checks"].append(chk)
            if not chk["all_weak_link_with_blog_weakest"]:
                out["mismatches"].append(chk)
        # results so far
        scored = [e for e in D.d["edges"] if e.get("homeGoals") is not None and e.get("awayGoals") is not None]
        out["results"][name] = {"matches": D.matches, "scored": len(scored), "complete": len(scored) == D.matches}
    # the earlier draft's two balanced UCL groups
    D = Draw("ucl-26-27")
    ucl = out["draws"]["ucl-26-27"]["groups"]
    for key, spec in DRAFT6.items():
        g = next((r for r in ucl if sorted(r["teams"]) == sorted(spec["teams"])), None)
        chk = {"group": key, "teams": spec["teams"], "found_at_max": g is not None}
        if g is None:
            chk["actual"] = D.find(spec["teams"], 6)
            chk["ok"] = False
        else:
            w = {x["team"]: x for x in g["weak3"]} if g["kind"] == "balanced" else {}
            c = spec["claims"]
            sub = {"internal": g["internal"], "kind": g["kind"], "ratio": g["ratio"], "strong3": g.get("strong3"),
                   "weak3": [x["team"] for x in g.get("weak3", [])]}
            ok = g["internal"] == 11 and g["kind"] == "balanced"
            for t, n in c.get("external", {}).items():
                sub[f"external[{t}]"] = w[t]["n_external"] if t in w else None
                ok &= t in w and w[t]["n_external"] == n
            for t, opp in c.get("internal_opponents", {}).items():
                sub[f"internal_opponents[{t}]"] = w[t]["internal_opponents"] if t in w else None
                ok &= t in w and sorted(w[t]["internal_opponents"]) == sorted(opp)
            for p, q in c.get("weak_internal_pairs", []):
                hit = D.byl[q] in D.nbr[D.byl[p]]
                sub[f"plays[{p}-{q}]"] = hit
                ok &= hit
            if c.get("each_weak_plays_two_strong"):
                sub["n_internal_strong_per_weak"] = {x["team"]: len(x["internal_strong"]) for x in g["weak3"]}
                ok &= all(len(x["internal_strong"]) == 2 for x in g["weak3"])
            wi = {frozenset((x["team"], y)) for x in g["weak3"] for y in x["internal_weak"]}
            sub["weak_weak_pairs"] = sorted(sorted(p) for p in wi)
            if c.get("weak_weak_exactly_two"):   # blog: the weak three "play each other twice" inside the group
                ok &= len(wi) == 2
            chk.update(sub)
            chk["ok"] = bool(ok)
        out["draft_checks"].append(chk)
        if not chk["ok"]:
            out["mismatches"].append(chk)
        print("draft check", key, chk)
    any_res = any(r["scored"] for r in out["results"].values())
    out["any_2026_27_results"] = any_res
    out["status"] = ("league phase complete" if all(r["complete"] for r in out["results"].values())
                     else "partial results" if any_res else
                     "no 2026/27 results in data/draws: every match has homeGoals/awayGoals = null; "
                     "no current standings can be reported and the league phases are not complete in the data")
    if any_res:          # current standing of the teams in the balanced groups
        stand = {}
        for name in NEXT:
            D = Draw(name)
            order = standings(D.d)
            rank = {t: i + 1 for i, t in enumerate(order)}
            for r in out["draws"][name]["groups"]:
                if r["kind"] == "balanced":
                    stand[", ".join(r["teams"])] = {D.label[t]: rank[t] for t in r["ids"]}
        out["current_standings"] = stand
    print(out["results"], out["status"])
    dump("predictions", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["counts", "named", "outcomes", "predictions", "all"])
    a = ap.parse_args()
    cmds = {"counts": cmd_counts, "named": cmd_named, "outcomes": cmd_outcomes, "predictions": cmd_predictions}
    for c in (cmds if a.cmd == "all" else [a.cmd]):
        cmds[c](a)


if __name__ == "__main__":
    main()
