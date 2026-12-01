"""Seat maximal tables on the 443 pot-legal designs (merge lemma: a design seating a table seats all its splits).

  python3 code/seat_all.py pilot --part i --nparts n --procs k --tables 300 --out out/seat_all/pilot
For each sampled maximal table: candidate designs = those with capacity c(G) >= largest association, ordered by
D5 (densest five-club group, ascending); stop at the first design that seats it (CP-SAT, census_assign.seat).
Records the status, the designs tried, seconds. INFEASIBLE on every design -> table needs downward closure.
"""
from __future__ import annotations
import argparse, json, random, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields_all as fa, count_fields as cf, census_assign as ca  # noqa: E402
from census_screen import graph6_edges  # noqa: E402

ROOT = HERE.parent
S = json.load(open(ROOT / "out/census/screen.json"))
CAP = {r[0]: r[1] for r in json.load(open(ROOT / "out/census/c_invariant.json"))}
DES = sorted((r for r in S if r["pots"] == "FEASIBLE"), key=lambda r: (r["max5"], r["id"]))


class _Stop(Exception):
    pass


def sample_tables(nparts, part, ntab, seed=1):
    pre = fa.prefixes2()
    rnd = random.Random(seed)
    rnd.shuffle(pre)
    out = []
    for p in pre[part::nparts]:
        got = []
        def em(t, s):
            got.append(t)
            if len(got) >= 3:
                raise _Stop
        try:
            fa.dfs_maximal(p, emit=em)
        except _Stop:
            pass
        out += got
        if len(out) >= ntab:
            break
    return out[:ntab]


def run_table(args):
    t, tl = args
    rows = [fa.ROWS[j] for j in t]
    f = cf.table_field(rows)
    big = max(sum(r) for r in rows)
    cands = [d for d in DES if CAP.get(d["id"], 0) >= big]
    t0 = time.time(); tried = 0; status = "INFEASIBLE"; unk = 0
    for d in cands:
        n, e = graph6_edges(d["g6"])
        st, _ = ca.seat(n, e, f, time_limit=tl)
        tried += 1
        if st == "FEASIBLE":
            status = "FEASIBLE"; did = d["id"]; break
        if st == "UNKNOWN":
            unk += 1
    return {"table": list(t), "big": big, "cands": len(cands), "status": status if status == "FEASIBLE" or not unk else "UNKNOWN",
            "design": did if status == "FEASIBLE" else None, "tried": tried, "unknown": unk, "sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot"])
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--tables", type=int, default=300)
    ap.add_argument("--tl", type=float, default=20); ap.add_argument("--out", default="out/seat_all/pilot")
    a = ap.parse_args()
    tabs = sample_tables(a.nparts, a.part, a.tables)
    print(len(tabs), "tables", flush=True)
    with Pool(a.procs) as P:
        res = P.map(run_table, [(t, a.tl) for t in tabs], chunksize=1)
    o = ROOT / a.out; o.mkdir(parents=True, exist_ok=True)
    (o / f"part{a.part:03d}.json").write_text(json.dumps(res))
    from collections import Counter
    print(Counter(r["status"] for r in res), "mean tried", sum(r["tried"] for r in res) / len(res), "total sec", sum(r["sec"] for r in res))




# ---- pilot 2: how well do a few popular designs cover the tables, and how fast are the solves?
def run_cover(args):
    t, ids, tl = args
    rows = [fa.ROWS[j] for j in t]
    f = cf.table_field(rows)
    out = {}
    byid = {d["id"]: d for d in DES}
    for i in ids:
        n, e = graph6_edges(byid[i]["g6"])
        t0 = time.time()
        st, _ = ca.seat(n, e, f, time_limit=tl)
        out[i] = (st, round(time.time() - t0, 2))
    return {"table": list(t), "big": max(sum(r) for r in rows), "res": out}


def cover_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=88); ap.add_argument("--tables", type=int, default=440)
    ap.add_argument("--tl", type=float, default=5); ap.add_argument("--top", type=int, default=16)
    a = ap.parse_args(argv)
    prev = json.load(open(ROOT / "out/seat_all/pilot/part000.json"))
    from collections import Counter
    ids = [d for d, _ in Counter(x["design"] for x in prev if x["design"]).most_common(a.top)]
    if 6325 not in ids:
        ids.append(6325)
    tabs = [tuple(x["table"]) for x in prev]
    with Pool(a.procs) as P:
        res = P.map(run_cover, [(t, ids, a.tl) for t in tabs], chunksize=1)
    (ROOT / "out/seat_all/pilot/cover.json").write_text(json.dumps({"ids": ids, "res": res}))
    print("done", len(res), flush=True)


# ---- full run: every maximal table (45.6M up to S4) against a short ordered design list; failures kept for stage 2
def seat_job(job):
    """Enumerate the maximal tables of each shard (prefix) and seat each on the designs in order (first FEASIBLE wins).
    Returns per-shard counts, a histogram of the seating design, and every table with no FEASIBLE design (with the
    status on each design tried)."""
    prefixes, ids, tl, limit = job
    byid = {d["id"]: d for d in DES}
    g = {i: graph6_edges(byid[i]["g6"]) for i in ids}
    t0 = time.time()
    shards, hist, fails = [], Counter(), []
    for pre in prefixes:
        tabs = []
        def em(t, s):
            if limit and len(tabs) >= limit:
                raise _Stop
            tabs.append(t)
        try:
            fa.dfs_maximal(tuple(pre), em)
        except _Stop:
            pass
        c = Counter()
        for t in tabs:
            f = cf.table_field([fa.ROWS[j] for j in t])
            big = max(fa.SIZE[j] for j in t)
            sts = {}
            for i in ids:
                if CAP.get(i, 0) < big:
                    sts[i] = "CAP"
                    continue
                st, _ = ca.seat(g[i][0], g[i][1], f, time_limit=tl)
                sts[i] = st
                if st == "FEASIBLE":
                    break
            ok = next((i for i in ids if sts.get(i) == "FEASIBLE"), None)
            c[ok if ok is not None else "FAIL"] += 1
            if ok is None:
                fails.append([list(t), sts])
        hist.update(c)
        shards.append([list(pre), len(tabs), {str(k): v for k, v in c.items()}])
    return {"shards": shards, "hist": {str(k): v for k, v in hist.items()}, "fails": fails, "seconds": round(time.time() - t0, 1)}


def full_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=str(ROOT / "out/fields_all/shards.json"))
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--procs", type=int, default=88); ap.add_argument("--designs", default="6325,6586")
    ap.add_argument("--tl", type=float, default=10); ap.add_argument("--batch", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0, help="max tables per shard (test only)")
    ap.add_argument("--maxshards", type=int, default=0, help="only the first n shards of this part (test only)")
    ap.add_argument("--out", default="out/seat_all/full")
    a = ap.parse_args(argv)
    sh = json.loads(Path(a.shards).read_text())["shards"]
    mine, load = fa.shard_part(sh, a.part, a.nparts)
    if a.maxshards:
        mine = mine[:a.maxshards]
    o = ROOT / a.out; o.mkdir(parents=True, exist_ok=True)
    ck = o / f"seat_part{a.part}of{a.nparts}.jsonl"
    done = set(); recs = []
    if ck.exists():
        for line in ck.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if any(tuple(x[0]) in done for x in r["shards"]):
                continue
            recs.append(r); done.update(tuple(x[0]) for x in r["shards"])
        ck.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs))
    todo = [i for i in mine if tuple(sh[i][0]) not in done]
    ids = [int(x) for x in a.designs.split(",")]
    batches, cur, n = [], [], 0
    for i in todo:
        cur.append(sh[i][0]); n += sh[i][1]
        if n >= a.batch:
            batches.append(cur); cur, n = [], 0
    if cur:
        batches.append(cur)
    print(f"part {a.part}/{a.nparts}: {len(mine)} shards, {len(done)} done, {len(batches)} batches", flush=True)
    t0 = time.time(); ntab = sum(sum(x[1] for x in r["shards"]) for r in recs)
    with Pool(a.procs) as P, open(ck, "a") as fh:
        for r in P.imap_unordered(seat_job, [(b, ids, a.tl, a.limit) for b in batches], chunksize=1):
            fh.write(json.dumps(r, separators=(",", ":")) + "\n"); fh.flush()
            ntab += sum(x[1] for x in r["shards"]); recs.append(r)
            print(f"{ntab} tables {time.time()-t0:.0f}s", flush=True)
    tot = Counter()
    for r in recs:
        tot.update(r["hist"])
    print("DONE", dict(tot), "fails", sum(len(r["fails"]) for r in recs), flush=True)


# ---- stage 2: the tables that neither C36(1,2,3,4) nor census 6586 seats: try every other design with the right capacity
def stage2_job(job):
    t, order, tl = job
    f = cf.table_field([fa.ROWS[j] for j in t])
    big = max(fa.SIZE[j] for j in t)
    byid = {d["id"]: d for d in DES}
    sts = {}
    for i in order:
        if CAP.get(i, 0) < big:
            continue
        n, e = graph6_edges(byid[i]["g6"])
        st, _ = ca.seat(n, e, f, time_limit=tl)
        sts[i] = st
        if st == "FEASIBLE":
            return {"table": list(t), "big": big, "design": i, "tried": len(sts), "sts": {k: v for k, v in sts.items() if v != "INFEASIBLE"}}
    return {"table": list(t), "big": big, "design": None, "tried": len(sts), "sts": {k: v for k, v in sts.items() if v != "INFEASIBLE"},
            "n_infeasible": sum(v == "INFEASIBLE" for v in sts.values()), "n_unknown": sum(v == "UNKNOWN" for v in sts.values())}


def stage2_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="seat_part*.jsonl of stage 1")
    ap.add_argument("--procs", type=int, default=88); ap.add_argument("--tl", type=float, default=20)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--out", default="out/seat_all/stage2")
    a = ap.parse_args(argv)
    fails = []
    for fn in a.inputs:
        if fn.endswith(".json"):                       # a plain list of {"table": [...]} (e.g. the failures in allowed profiles)
            fails += [tuple(x["table"]) for x in json.load(open(fn))]
            continue
        for line in open(fn):
            try: r = json.loads(line)
            except ValueError: continue
            fails += [tuple(t) for t, _ in r["fails"]]
    fails = sorted(set(fails))
    fails = fails[a.part::a.nparts]
    if a.limit:
        import random
        random.Random(1).shuffle(fails); fails = fails[:a.limit]
    prev = json.load(open(ROOT / "out/seat_all/pilot/part000.json"))
    pop = [d for d, _ in Counter(x["design"] for x in prev if x["design"]).most_common()]
    rest = [d["id"] for d in DES if d["id"] not in pop]
    order = [i for i in pop + rest if i not in (6325, 6586)]
    o = ROOT / a.out; o.mkdir(parents=True, exist_ok=True)
    out = o / f"stage2_part{a.part}of{a.nparts}.jsonl"
    done = set()
    if out.exists():
        for line in open(out):
            try: done.add(tuple(json.loads(line)["table"]))
            except ValueError: pass
    todo = [t for t in fails if t not in done]
    print(len(fails), "failing tables,", len(done), "done,", len(todo), "to do", flush=True)
    t0 = time.time(); k = 0
    with Pool(a.procs) as P, open(out, "a") as fh:
        for r in P.imap_unordered(stage2_job, [(t, order, a.tl) for t in todo], chunksize=4):
            fh.write(json.dumps(r, separators=(",", ":")) + "\n"); fh.flush(); k += 1
            if k % 500 == 0: print(k, f"{time.time()-t0:.0f}s", flush=True)
    rs = [json.loads(l) for l in open(out)]
    print("DONE", Counter("seated" if r["design"] is not None else "NONE" for r in rs), flush=True)


if __name__ == "__main__":
    {"cover": cover_main, "full": full_main, "stage2": stage2_main}.get(sys.argv[1], lambda _: main())(sys.argv[2:])
