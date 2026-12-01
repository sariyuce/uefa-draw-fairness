"""Exact coverage closure: which tables have no seated maximal ancestor and no design of their own?

A table is COVERED if some design seats it, or some one-step merge of it is covered (seating passes down to splits).
Maximal tables are covered iff seated (stage 1/2). So the UNCOVERED tables R_k with k rows satisfy
    R_(k+1) = F_(k+1)  U  { c in splits(R_k) : every G-passing merge of c is in R_k, and no design seats c },
F = the failing maximal tables. Levels run upward in the number of rows; everything not in R is covered.
A table of R with a realistic profile (sizes >= 3 form one of the 68 patterns, size_patterns.py) that is feasible and
seated by no design is an EXCEPTION to 'every realistic field has a symmetric design'.

Per level:  generate (parallel) -> filter by merges (parallel) -> seat candidates (parallel, resumable) -> R_(k+1).
  python3 code/closure_seat.py --level 6 --procs 88 --tl 8 --designs 6325,6586,3622,6361
Files (out/seat_all/closure/): R_k.json (uncovered tables with k rows), cand_k.json.gz, seated_k.jsonl (resume), log.
Seating uses only the listed designs (cheap); a table they miss stays in R, which is conservative (R can only be too big).
"""
import argparse, gzip, json, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields_all as fa, count_fields as cf, census_assign as ca  # noqa: E402
from census_screen import graph6_edges  # noqa: E402
import seat_all as sa  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "out/seat_all/closure"
G_R = set()          # R_k, shared with forked workers


def _splits(chunk):
    out = set()
    for t in chunk:
        out |= fa.splits(tuple(t))
    return out


def _filter(chunk):
    return [c for c in chunk if fa.merges(c) <= G_R]


def _seat(job):
    t, ids, tl = job
    f = cf.table_field([fa.ROWS[j] for j in t])
    big = max(fa.SIZE[j] for j in t)
    byid = {d["id"]: d for d in sa.DES}
    for i in ids:
        if sa.CAP.get(i, 0) < big:
            continue
        n, e = graph6_edges(byid[i]["g6"])
        st, _ = ca.seat(n, e, f, time_limit=tl)
        if st == "FEASIBLE":
            return list(t), i
    return list(t), None


def load_F():
    F = set()
    for fn in sorted((ROOT / "out/seat_all/fails").glob("seat_part*of5.jsonl")):
        for line in open(fn):
            F |= {tuple(t) for t, _ in json.loads(line)["fails"]}
    return F


def chunks(xs, n):
    xs = list(xs)
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def main():
    global G_R
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True, help="k: compute R_(k+1) from R_k (R_k.json must exist, or k is the first level)")
    ap.add_argument("--procs", type=int, default=88); ap.add_argument("--tl", type=float, default=8)
    ap.add_argument("--designs", default="6325,6586,3622,6361"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--maxcand", type=int, default=4000000, help="stop (exit 3) before seating if there are more candidates than this: shard the level across VMs instead")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    k = a.level
    F = load_F()
    Fk = {t for t in F if len(t) == k}
    rk = OUT / f"R_{k}.json"
    Rk = {tuple(t) for t in json.load(open(rk))} if rk.exists() else set(Fk)
    if not rk.exists():
        rk.write_text(json.dumps([list(t) for t in sorted(Rk)]))
    G_R = Rk
    t0 = time.time(); log = open(OUT / "log", "a")
    def say(m):
        print(m, flush=True); log.write(m + "\n"); log.flush()
    src = sorted(Rk)[:a.limit] if a.limit else sorted(Rk)
    with Pool(a.procs) as P:
        cands = set()
        for s in P.imap_unordered(_splits, chunks(src, 200)):
            cands |= s
        say(f"level {k}->{k+1}: |R_{k}|={len(Rk)} splits={len(cands)} ({time.time()-t0:.0f}s)")
        kept = []
        for r in P.imap_unordered(_filter, chunks(sorted(cands), 2000)):
            kept += r
        say(f"  candidates with all merges uncovered: {len(kept)} ({time.time()-t0:.0f}s)")
        if len(kept) > a.maxcand:
            say(f"  STOP: {len(kept)} candidates > maxcand {a.maxcand}"); (OUT / f"cand_{k+1}.json.gz").write_bytes(gzip.compress(json.dumps(kept).encode())); sys.exit(3)
        ids = [int(x) for x in a.designs.split(",")]
        done = {}
        ck = OUT / f"seated_{k+1}.jsonl"
        if ck.exists():
            for line in open(ck):
                try: t, d = json.loads(line)
                except ValueError: continue
                done[tuple(t)] = d
        todo = [c for c in kept if c not in done]
        say(f"  to seat: {len(todo)} (resumed {len(done)})")
        with open(ck, "a") as fh:
            for i, (t, d) in enumerate(P.imap_unordered(_seat, [(c, ids, a.tl) for c in todo], chunksize=8)):
                done[tuple(t)] = d; fh.write(json.dumps([t, d]) + "\n")
                if (i + 1) % 20000 == 0:
                    fh.flush(); say(f"    seated {i+1}/{len(todo)} ({time.time()-t0:.0f}s)")
    unseated = [c for c in kept if done.get(c) is None]
    Rn = set(F_k1 for F_k1 in F if len(F_k1) == k + 1) | set(unseated)
    (OUT / f"R_{k+1}.json").write_text(json.dumps([list(t) for t in sorted(Rn)]))
    by = Counter(d for d in done.values() if d is not None)
    say(f"  seated {len(kept)-len(unseated)} (by design {dict(by)}) | unseated {len(unseated)} | R_{k+1}={len(Rn)} (maximal failures {len([t for t in F if len(t)==k+1])}) | {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
