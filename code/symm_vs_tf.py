"""For the realistic-set fields that no triangle-free design seats, does ANY of the 443 symmetric designs seat them?

  python3 code/symm_vs_tf.py --procs 88 --time-limit 120 --out out/census/symm_vs_tf.json [--limit k]
Fields: the realistic-set fields (out/census/design_select.json, 'profile' keys) that have a valid draw
(out/checks/unseatable.json) and that no triangle-free design seats. Candidate designs: all 443 with capacity c(G) >=
largest association, ordered by D5; the first FEASIBLE one wins (census_assign.seat, strict rules).
"""
from __future__ import annotations
import argparse, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_assign as ca  # noqa: E402
from census_screen import graph6_edges  # noqa: E402
from core import fields  # noqa: E402

ROOT = HERE.parent
S = json.load(open(ROOT / "out/census/screen.json"))
CAP = {r[0]: r[1] for r in json.load(open(ROOT / "out/census/c_invariant.json"))}
DES = sorted((r for r in S if r["pots"] == "FEASIBLE"), key=lambda r: (r["max5"], r["id"]))


def todo():
    sel = json.load(open(ROOT / "out/census/design_select.json"))
    seated = {json.dumps(r["field"]) for r in sel if r["status"] == "FEASIBLE"}
    uns = {json.dumps(r["field"]): r for r in json.load(open(ROOT / "out/checks/unseatable.json"))["rows"]}
    out = []
    for k, r in uns.items():
        if r["valid"] == "FEASIBLE" and k not in seated:
            out.append(r["field"])
    return out


def job(a):
    fld, did, tl = a
    f = fields.from_profile([tuple(x) for x in fld[1]], "empirical", random.Random(fld[2]))
    d = next(x for x in DES if x["id"] == did)
    n, e = graph6_edges(d["g6"])
    t0 = time.time()
    st, _ = ca.seat(n, e, f, time_limit=tl)
    return json.dumps(fld), did, st, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--limit", type=int, default=0, help="test only the first k designs per field")
    ap.add_argument("--out", default=str(ROOT / "out/census/symm_vs_tf.json"))
    a = ap.parse_args()
    flds = todo()
    jobs = []
    for fld in flds:
        big = max(x for x, _ in fld[1])
        ds = [d for d in DES if CAP.get(d["id"], 0) >= big]
        if a.limit:
            ds = ds[:a.limit]
        jobs += [(fld, d["id"], a.time_limit) for d in ds]
    print(len(flds), "fields,", len(jobs), "seatings", flush=True)
    res = {json.dumps(f): {} for f in flds}
    t0 = time.time()
    with Pool(a.procs) as p:
        for i, (k, did, st, sec) in enumerate(p.imap_unordered(job, jobs, chunksize=4)):
            res[k][str(did)] = [st, sec]
            if i % 500 == 0:
                print(i, len(jobs), round(time.time() - t0), flush=True)
    Path(a.out).write_text(json.dumps({"fields": flds, "results": res, "designs": len(DES), "seconds": round(time.time() - t0)}))
    for k, r in res.items():
        fe = [d for d, (s, _) in r.items() if s == "FEASIBLE"]
        un = [d for d, (s, _) in r.items() if s == "UNKNOWN"]
        print(k[:60], "tested", len(r), "feasible", len(fe), "unknown", len(un))


if __name__ == "__main__":
    main()
