"""Find the symmetric (vertex-transitive) league-phase designs that can host a given field, sparsest first.

A design is a fixed match graph on 36 positions in which every position looks the same. The draw then only
decides which team takes which position. This tool lists every candidate design, ranked by how sparse it is
locally, and decides with an exact solver (CP-SAT) which of them can seat your field under UEFA's rules:
  - pot rule:      every team meets exactly r teams of every pot (r = 2 for UCL/UEL, 1 for UECL);
  - country ban:   no two teams of the same association meet;
  - country cap:   no team meets more than `cap` teams of any one association (UEFA: 2);
  - prohibited clashes (optional): pairs of associations that may not meet.

INPUT (one of)
  --field ucl-25-26          a real field from data/draws/
  --teams teams.csv          your own field: columns name,association,pot   (pot 1..4, or 1..6 for UECL)
  --profile "6 5 4^2 3 2^3 1^8"
                             association sizes only (a^b = b associations with a clubs); the pot of every
                             club is then left free, i.e. the tool asks whether SOME pot placement works

OPTIONS
  --format ucl|uecl          36 teams in 4 pots x 9, 8 matches (ucl, also UEL) or 6 pots x 6, 6 matches (uecl);
                             inferred from the field when possible
  --cap 2                    country cap
  --banned "Kosovo:Serbia,Gibraltar:Spain"   prohibited clashes (association names as in the field)
  --uefa-banned              add UEFA's standard list of prohibited clashes
  --candidates trifree|all   ucl: the 33 triangle-free designs (default) or all 443 pot-legal ones
  --top 5                    stop after this many feasible designs (0 = test every candidate)
  --time-limit 60            seconds per design
  --procs 8
  --out result.json          full result, with one seating (team -> position, opponents) per feasible design

OUTPUT: a table, sparsest first. D5 / D6 = most matches inside any 5- / 6-team group (the format forces
D5 >= 6 for UCL/UEL and >= 5 for UECL); "groups at D5" = how many 5-team groups reach it (fewer is sparser).

Examples
  python3 code/find_designs.py --field ucl-25-26
  python3 code/find_designs.py --profile "6 5 4^2 3 2^3 1^8" --cap 3
  python3 code/find_designs.py --field uecl-26-27 --uefa-banned --top 0
  python3 code/find_designs.py --teams myfield.csv --out designs.json
Needs: out/census/screen.json, out/census/design_metrics.json, out/checks/circulants.json (UCL/UEL) and
out/uecl/groups.json (UECL); all are produced by `make light` and ship with the repository.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ortools.sat.python import cp_model  # noqa: E402

from census_assign import seat  # noqa: E402
from census_screen import graph6_edges  # noqa: E402
from core import clusters, fields, rules  # noqa: E402

OUT = HERE.parent / "out"
UEFA_BANNED = [("Armenia", "Azerbaijan"), ("Gibraltar", "Spain"), ("Kosovo", "Bosnia and Herzegovina"),
               ("Kosovo", "Serbia"), ("Kosovo", "Russia"), ("Russia", "Ukraine"), ("Belarus", "Ukraine")]
FORMATS = {"ucl": {"pots": 4, "size": 9, "r": 2, "floor": 6}, "uecl": {"pots": 6, "size": 6, "r": 1, "floor": 5}}


# ------------------------------------------------------------------------------------------- candidates
def candidates(fmt, which="trifree"):
    """List of dicts: id, name, edges, triangle_free, D5, at_D5, D6, sorted sparsest first."""
    out = []
    if fmt == "ucl":
        screen = {r["id"]: r for r in json.loads((OUT / "census" / "screen.json").read_text())}
        metrics = {r["id"]: r for r in json.loads((OUT / "census" / "design_metrics.json").read_text())}
        circ = {}
        for row in json.loads((OUT / "checks" / "circulants.json").read_text())["rows"]:
            for i in row["census_ids"]:
                circ[i] = "C36(" + ",".join(map(str, row["generators"])) + ")"
        cid = OUT / "census" / "circulant_ids.json"            # all 108 circulants among the 443 (code/circulant_ids.py)
        if cid.exists():
            for k, gens in json.loads(cid.read_text()).items():
                circ[int(k.split("-")[1])] = "C36(" + ",".join(map(str, gens)) + ")"
        for i, r in screen.items():
            if r["pots"] != "FEASIBLE" or (which == "trifree" and r["triangles"]):
                continue
            m = metrics.get(i, {})
            out.append({"id": f"census-{i}", "name": circ.get(i, f"H{i}"), "edges": graph6_edges(r["g6"])[1],
                        "triangle_free": r["triangles"] == 0, "triangles": r["triangles"], "D5": r["max5"],
                        "at_D5": r["n_max5"], "D6": m.get("max6", r.get("max6"))})
    else:
        g = json.loads((OUT / "uecl" / "groups.json").read_text())
        for k, c in enumerate(g["cross_group"]):
            if "edges" not in c:
                raise SystemExit("out/uecl/groups.json predates the edge list: run `python3 code/uecl.py groups`")
            e = [tuple(x) for x in c["edges"]]
            adj = clusters.adjacency(36, e)
            e5 = clusters.internal_edges(adj, 5)
            out.append({"id": f"uecl-{k}", "name": f"Cayley on {'/'.join(c['groups'])}", "edges": e,
                        "triangle_free": True, "triangles": 0, "D5": int(e5.max()), "at_D5": int((e5 == e5.max()).sum()),
                        "D6": int(clusters.max_density(adj, 6))})
    out.sort(key=lambda d: (d["D5"], not d["triangle_free"], d["at_D5"], d["D6"] or 99, d["id"]))
    return out


# ------------------------------------------------------------------------------------------- fields
def parse_profile(s):
    sizes = []
    for tok in s.replace(",", " ").split():
        a, _, b = tok.partition("^")
        sizes += [int(a)] * (int(b) if b else 1)
    if sum(sizes) != 36:
        raise SystemExit(f"profile sums to {sum(sizes)}, not 36")
    return sorted(sizes, reverse=True)


def field_from_csv(path, fmt):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if len(rows) != 36:
        raise SystemExit(f"{path}: need 36 teams, got {len(rows)}")
    names = sorted({r["association"].strip() for r in rows})
    f = fields.Field([r["name"].strip() for r in rows], [int(r["pot"]) - 1 for r in rows],
                     [names.index(r["association"].strip()) for r in rows], names)
    sz = Counter(f.pot)
    want = FORMATS[fmt]
    if sorted(sz) != list(range(want["pots"])) or set(sz.values()) != {want["size"]}:
        raise SystemExit(f"{path}: pots must be 1..{want['pots']} with {want['size']} teams each")
    return f


# ------------------------------------------------------------------------------------------- seating
def seat_free_pots(edges, sizes, fmt, cap, time_limit, banned_idx=()):
    """Seat associations (sizes only) on the design with the pot of every club left free."""
    F = FORMATS[fmt]
    n, A = 36, len(sizes)
    m = cp_model.CpModel()
    w = [[m.NewBoolVar(f"w{v}_{a}") for a in range(A)] for v in range(n)]      # association at vertex v
    z = [[m.NewBoolVar(f"z{v}_{p}") for p in range(F["pots"])] for v in range(n)]  # pot of vertex v
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    for v in range(n):
        m.AddExactlyOne(w[v])
        m.AddExactlyOne(z[v])
        for p in range(F["pots"]):
            m.Add(sum(z[u][p] for u in nb[v]) == F["r"])
        for a in range(A):
            if sizes[a] > cap:
                m.Add(sum(w[u][a] for u in nb[v]) <= cap)
    for a in range(A):
        m.Add(sum(w[v][a] for v in range(n)) == sizes[a])
        if sizes[a] > 1:
            for u, v in edges:
                m.Add(w[u][a] + w[v][a] <= 1)
    for p in range(F["pots"]):
        m.Add(sum(z[v][p] for v in range(n)) == F["size"])
    for a, b in banned_idx:
        for u, v in edges:
            m.Add(w[u][a] + w[v][b] <= 1)
            m.Add(w[v][a] + w[u][b] <= 1)
    m.Add(w[0][0] == 1)                                   # vertex-transitive: the largest association may sit at 0
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.max_time_in_seconds = time_limit
    st = s.Solve(m)
    if st == cp_model.INFEASIBLE:
        return "INFEASIBLE", None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "UNKNOWN", None
    assoc = [next(a for a in range(A) if s.Value(w[v][a])) for v in range(n)]
    pot = [next(p for p in range(F["pots"]) if s.Value(z[v][p])) for v in range(n)]
    return "FEASIBLE", {"assoc_of_vertex": assoc, "pot_of_vertex": pot}


def _job(args):
    cand, mode, payload, fmt, cap, tl, banned = args
    r = FORMATS[fmt]["r"]
    if mode == "field":
        f = payload
        st, team_of = seat(36, cand["edges"], f, cap=cap, time_limit=tl, r=r, banned=banned)
        sol = None
        if team_of:
            mapped = [(team_of[u], team_of[v]) for u, v in cand["edges"]]
            assert rules.violations(f, mapped, r=r, cap=cap) == [], "seating fails the rules"
            opp = {f.names[t]: [] for t in range(36)}
            for a, b in mapped:
                opp[f.names[a]].append(f.names[b])
                opp[f.names[b]].append(f.names[a])
            sol = {"position_of_team": {f.names[team_of[v]]: v for v in range(36)},
                   "opponents": {k: sorted(v) for k, v in opp.items()}}
        return cand["id"], st, sol
    sizes, names = payload
    idx = [(names.index(a), names.index(b)) for a, b in banned if a in names and b in names]
    st, sol = seat_free_pots(cand["edges"], sizes, fmt, cap, tl, idx)
    if sol:
        sol["association_of_vertex"] = [names[a] for a in sol.pop("assoc_of_vertex")]
        sol["pot_of_vertex"] = [p + 1 for p in sol["pot_of_vertex"]]
    return cand["id"], st, sol


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--field")
    src.add_argument("--teams")
    src.add_argument("--profile")
    ap.add_argument("--format", choices=["ucl", "uecl"])
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--banned", default="")
    ap.add_argument("--uefa-banned", action="store_true")
    ap.add_argument("--candidates", choices=["trifree", "all"], default="trifree")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=60)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()

    fmt = a.format or ("uecl" if a.field and a.field.startswith("uecl") else "ucl")
    banned = [tuple(x.split(":")) for x in a.banned.split(",") if x] + (UEFA_BANNED if a.uefa_banned else [])
    if a.profile:
        sizes = parse_profile(a.profile)
        names = [f"A{i + 1}({s})" for i, s in enumerate(sizes)]
        mode, payload, label = "profile", (sizes, names), f"profile {a.profile} (pots free)"
        if banned:
            print("note: --banned is ignored for --profile (associations are anonymous)", file=sys.stderr)
            banned = []
    else:
        f = fields.load_real(a.field)[0] if a.field else field_from_csv(a.teams, fmt)
        if f.n_pots != FORMATS[fmt]["pots"]:
            raise SystemExit(f"field has {f.n_pots} pots; use --format {'uecl' if f.n_pots == 6 else 'ucl'}")
        mode, payload, label = "field", f, a.field or a.teams
        unknown = {x for p in banned for x in p} - set(f.assoc_names)
        if a.banned and unknown & {x for x in a.banned.replace(":", ",").split(",") if x}:
            print(f"note: associations not in the field are ignored: {sorted(unknown)}", file=sys.stderr)

    cands = candidates(fmt, a.candidates)
    print(f"{label}: format {fmt}, cap {a.cap}, {len(cands)} candidate designs, prohibited clashes: {len(banned)}")
    results = {}
    found = 0
    batch = max(a.procs, 1)
    with Pool(a.procs) as pool:
        for k in range(0, len(cands), batch):
            chunk = cands[k:k + batch]
            for cid, st, sol in pool.map(_job, [(c, mode, payload, fmt, a.cap, a.time_limit, banned) for c in chunk]):
                results[cid] = (st, sol)
            found = sum(results[c["id"]][0] == "FEASIBLE" for c in cands if c["id"] in results)
            if a.top and found >= a.top:
                break

    floor = FORMATS[fmt]["floor"]
    print(f"\n{'rank':>4}  {'design':<20} {'tri-free':>8} {'D5':>3} {'groups at D5':>13} {'D6':>3}  status")
    rank = 0
    rows = []
    for c in cands:
        if c["id"] not in results:
            continue
        st, sol = results[c["id"]]
        if st == "FEASIBLE":
            rank += 1
        print(f"{rank if st == 'FEASIBLE' else '-':>4}  {c['name']:<20} {'yes' if c['triangle_free'] else 'no':>8} "
              f"{c['D5']:>3}{'*' if c['D5'] == floor else ' '}{c['at_D5']:>12} {c['D6'] if c['D6'] is not None else '-':>3}  {st}")
        rows.append({k: c[k] for k in ("id", "name", "triangle_free", "triangles", "D5", "at_D5", "D6")}
                    | {"status": st, "rank": rank if st == "FEASIBLE" else None, "seating": sol})
    tested = len(results)
    print(f"\n{found} feasible of {tested} tested ({len(cands)} candidates). * = at the floor D5 = {floor}.")
    if a.top and found >= a.top and tested < len(cands):
        print(f"stopped after {a.top} feasible designs; use --top 0 to test all.")
    if found == 0:
        print("no design seats this field; try --cap 3, --candidates all, or a larger --time-limit "
              "(UNKNOWN = solver ran out of time).")
    if a.out:
        Path(a.out).write_text(json.dumps({"input": label, "format": fmt, "cap": a.cap, "banned": banned,
                                           "designs": rows}, indent=1, ensure_ascii=False))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
