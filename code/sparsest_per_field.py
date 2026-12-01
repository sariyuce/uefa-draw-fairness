"""The sparsest symmetric design for each completed Champions and Europa League field, under today's country cap (2).

  python3 code/sparsest_per_field.py   ->  out/census/sparsest_per_field.json
Seating: out/census/assign.json (CP-SAT, every one of the 443 pot-legal census designs on each real field, cap 2, no timeouts).
Sparsity, as in the design finder: the densest five-team group D5 first, then the number of five-team groups that reach it
(fewer is sparser), then D6. 'tf' is the best triangle-free design; 'any' the best design of all (it can have triangles)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import find_designs as fd  # noqa: E402

ROOT = HERE.parent
FIELDS = ["ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27"]


def main():
    cands = fd.candidates("ucl", "all")
    assign = json.loads((ROOT / "out/census/assign.json").read_text())
    out = {}
    for f in FIELDS:
        rows = [x for x in assign if x["field"] == f and x["cap"] == 2]
        assert len(rows) == 443 and all(x["status"] in ("FEASIBLE", "INFEASIBLE") for x in rows)
        seat = {x["id"] for x in rows if x["status"] == "FEASIBLE"}
        S = [c for c in cands if int(c["id"].split("-")[1]) in seat]
        S.sort(key=lambda c: (c["D5"], c["at_D5"], c["D6"] or 99, not c["triangle_free"]))
        tf = [c for c in S if c["triangle_free"]]
        b, t = S[0], tf[0]
        circ = [c for c in S if c["name"].startswith("C36")][0]
        out[f] = {"seat": len(S), "seat_tf": len(tf),
                  "any": {"name": b["name"], "D5": b["D5"], "at": b["at_D5"], "D6": b["D6"], "triangles": b.get("triangles", 0)},
                  "tf": {"name": t["name"], "D5": t["D5"], "at": t["at_D5"], "D6": t["D6"]},
                  "circulant": {"name": circ["name"], "D5": circ["D5"], "at": circ["at_D5"], "D6": circ["D6"]}}
    (ROOT / "out/census/sparsest_per_field.json").write_text(json.dumps(out, indent=1))
    for f, r in out.items():
        print(f, json.dumps(r))


if __name__ == "__main__":
    main()
