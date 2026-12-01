"""Export the data the web design finder (web/) needs.

  python3 code/export_web.py
Writes:
  web/data/designs-ucl.json      33 triangle-free pot-legal vertex-transitive designs (UCL/UEL format)
  web/data/designs-ucl-all.json  all 443 pot-legal designs (with triangles too)
  web/data/designs-uecl.json     20 triangle-free Cayley designs (UECL format)
  web/data/fields.json           the nine real league-phase fields (team, association, pot)
  web/data/realistic.json        which association-size profiles can occur (UCL and UEL separately): the patterns of
                                 sizes >= 3 and the exact access-list profiles (out/profiles_v2/)
Each design: id, name, triangle_free, D5, at_D5, D6, edges (flat [u0,v0,u1,v1,...], vertices 0..35).
"""
from __future__ import annotations

import json
import sys

import networkx as nx
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from find_designs import candidates  # noqa: E402

ROOT = HERE.parent
WEB = ROOT / "web" / "data"
FIELDS = ["ucl-26-27", "uel-26-27", "uecl-26-27", "ucl-25-26", "uel-25-26", "uecl-25-26", "ucl-24-25", "uel-24-25", "uecl-24-25"]
TITLE = {"ucl": "Champions League", "uel": "Europa League", "uecl": "Conference League"}


def pack(c, structure=None):
    d = {"id": c["id"], "name": c["name"], "triangle_free": c["triangle_free"], "D5": c["D5"],
         "at_D5": c["at_D5"], "D6": c["D6"], "edges": [x for e in c["edges"] for x in e]}
    if structure:
        d.update(structure)
    return d


def circulant_structure(c):
    """Relabel a circulant design in its own numbering: position i meets i +- s for s in the generators.
    The census lists the same graph with other vertex labels, so the edges are rebuilt here (isomorphic)."""
    gens = [int(x) for x in c["name"][4:-1].split(",")]
    edges = sorted({(min(i, (i + s) % 36), max(i, (i + s) % 36)) for i in range(36) for s in gens})
    G1, G2 = nx.Graph(edges), nx.Graph([tuple(e) for e in c["edges"]])
    assert nx.is_isomorphic(G1, G2), c["name"]
    lab = [gens.index(min((v - u) % 36, (u - v) % 36)) for u, v in edges]
    return {"edges": edges, "gen_of_edge": lab, "gens": [f"\u00b1{s}" for s in gens], "layout": "ring",
            "structure": "position i plays " + ", ".join(f"i\u00b1{g}" for g in gens) + " (mod 36)"}


def cayley_structure(c, k, groups):
    """UECL Cayley design: label every match by its generator {s, s^-1}. Designs that are Cayley graphs of
    Z18 x Z2 are relabelled as such (two rings: (a,0) outside, (a,1) inside)."""
    import uecl
    G1 = nx.Graph([tuple(e) for e in c["edges"]])
    if "Z18xZ2" in groups["cross_group"][k]["groups"]:
        d = json.loads((ROOT / "out" / "uecl" / "design.json").read_text())
        for row in d["classes"]:
            S = [tuple(x) for x in row["S"]]
            e = uecl.cayley_edges(S)
            if nx.is_isomorphic(G1, nx.Graph(e)):
                gl, lab = [], []
                for u, v in e:
                    g, h = uecl.ELEMS[u], uecl.ELEMS[v]
                    s_ = ((h[0] - g[0]) % 18, (h[1] - g[1]) % 2)
                    key = min(s_, uecl.neg(s_))
                    if key not in gl:
                        gl.append(key)
                    lab.append(gl.index(key))
                return {"edges": e, "gen_of_edge": lab, "gens": [f"\u00b1({a},{b})" for a, b in gl], "layout": "tworing",
                        "structure": "Cayley graph of Z18\u00d7Z2: position (a,b) plays (a,b)+s for s in "
                                     + "{" + ", ".join(f"({a},{b})" for a, b in S) + "}"}
    entry = groups["cross_group"][k]
    G = next(x for x in uecl.groups36() if x.name == entry["S_group"])
    names = [str(x) for x in G.elems]
    S = [names.index(x) for x in entry["S"]]
    lab, gl = [], []
    for u, v in c["edges"]:
        s_ = int(G.T[G.inv[u], v])
        key = min(s_, int(G.inv[s_]))
        assert s_ in S
        if key not in gl:
            gl.append(key)
        lab.append(gl.index(key))
    return {"gen_of_edge": lab, "gens": [names[x] for x in gl], "layout": None,
            "structure": f"Cayley graph of {entry['S_group']} (connection set {', '.join(entry['S'])})"}


def add_rings():
    """Add the ring layout (code/design_rings.py -> out/census/design_rings.json) to the UCL/UEL design files:
    d["rings"] = {"k": rings, "L": positions per ring} and d["pos"] = [[x, y], ...] in [-1, 1]. Designs without an
    automorphism with equal cycles get no ring layout. Run `python3 code/design_rings.py` first."""
    rp = ROOT / "out" / "census" / "design_rings.json"
    if not rp.exists():
        print("no design_rings.json: ring layouts skipped")
        return
    rings = json.loads(rp.read_text())
    import design_rings
    for fname in ("designs-ucl.json", "designs-ucl-all.json"):
        ds = json.loads((WEB / fname).read_text())
        n = 0
        for d in ds:
            r = rings.get(d["id"])
            if d.get("layout") == "ring":          # circulant, positions relabelled i ~ i+-s: shifting by 3 has three 12-cycles
                cyc = [[r_ + 3 * j for j in range(12)] for r_ in range(3)]
                e = d["edges"]
                off, pos = design_rings.positions(list(zip(e[0::2], e[1::2])), cyc, 12)
                r = {"k": 3, "L": 12, "pos": pos}
            if r and r.get("k"):
                d["rings"] = {"k": r["k"], "L": r["L"]}
                d["pos"] = r["pos"]
                n += 1
            else:
                d.pop("rings", None); d.pop("pos", None)
        (WEB / fname).write_text(json.dumps(ds, separators=(",", ":")))
        print(fname, "ring layouts:", n, "of", len(ds))


def write_realistic():
    """Realistic profiles for the flag in the tool: per competition, the 3+ patterns and the exact access-list profiles."""
    pat3 = lambda s: sorted((x for x in s if x >= 3), reverse=True)
    out = {}
    for comp in ("ucl", "uel"):
        profs = json.loads((ROOT / "out" / "profiles_v2" / f"{comp}.json").read_text())
        sizes = [sorted([a for a, b in p for _ in range(b)], reverse=True) for p in profs]
        pats = sorted({tuple(pat3(s)) for s in sizes}, key=lambda t: (len(t), t))
        out[comp] = {"name": TITLE[comp], "patterns": [list(p) for p in pats],
                     "profiles": sorted(["-".join(map(str, s)) for s in sizes])}
        print(comp, "patterns", len(pats), "profiles", len(sizes))
    (WEB / "realistic.json").write_text(json.dumps(out, separators=(",", ":")))


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    for fname, fmt, which in (("designs-ucl.json", "ucl", "trifree"), ("designs-ucl-all.json", "ucl", "all"),
                              ("designs-uecl.json", "uecl", "trifree")):
        cs = candidates(fmt, which)
        if fmt == "ucl":
            ds = [pack(c, circulant_structure(c) if c["name"].startswith("C36(") else None) for c in cs]
        else:
            groups = json.loads((ROOT / "out" / "uecl" / "groups.json").read_text())
            ds = [pack(c, cayley_structure(c, int(c["id"].split("-")[1]), groups)) for c in cs]
        for d in ds:
            if isinstance(d["edges"][0], (list, tuple)):
                d["edges"] = [x for e in d["edges"] for x in e]
        assert all(len(d["edges"]) == (288 if fmt == "ucl" else 216) for d in ds)
        (WEB / fname).write_text(json.dumps(ds, separators=(",", ":")))
        print(fname, len(ds))
    out = []
    for f in FIELDS:
        d = json.loads((ROOT / "data" / "draws" / f"{f}.json").read_text())
        comp, y1, y2 = f.split("-")
        out.append({"id": f, "name": f"{TITLE[comp]} 20{y1}/{y2}", "format": "uecl" if comp == "uecl" else "ucl",
                    "teams": [{"name": n["label"], "association": n["country"], "pot": n["pot"]}
                              for n in sorted(d["nodes"], key=lambda n: (n["pot"], n["label"]))]})
    (WEB / "fields.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print("fields.json", len(out))
    write_realistic()
    add_rings()


if __name__ == "__main__":
    main()
