"""How many descendants in the realistic profiles do the failing maximal tables have? (feasibility of the exact at-risk check)

A descendant of a table t splits every association row of t into smaller rows (pot-count vectors). Its profile depends only
on the sizes of the parts; it is realistic if its sizes >= 3, sorted, form one of the 68 patterns (size_patterns.py), parts of
size 1 and 2 being free. So per row r we count the splits of r by histogram (parts of size 3..7), combine the rows of t by
convolution, and keep only histograms that can still reach a pattern. The number of (t, d) pairs is an upper bound on the
number of distinct descendants (the same d can come from several t, or from one t in several ways; counted up to pot
relabelling it can only shrink).

  python3 code/descendants.py --part i --nparts n --procs k [--limit N] -> out/seat_all/desc/part{i}of{n}.json
"""
import argparse, json, sys, time
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields_all as fa  # noqa: E402

ROOT = HERE.parent
SIZES = (3, 4, 5, 6, 7)


def load_patterns():
    return {tuple(x["pattern"]) for x in json.loads((ROOT / "out/profiles_v2/ucl_patterns3.json").read_text())}


def hist_of(pattern):
    c = Counter(pattern)
    return tuple(c[s] for s in SIZES)


def allowed_partial(patterns):
    """every histogram that is componentwise <= the histogram of some pattern."""
    out = set()
    import itertools
    for p in patterns:
        h = hist_of(p)
        out.update(itertools.product(*[range(x + 1) for x in h]))
    return out


PATTERNS = load_patterns()
FINAL = {hist_of(p) for p in PATTERNS}
ALLOWED = allowed_partial(PATTERNS)


@lru_cache(maxsize=None)
def split_hists(r):
    """{histogram of parts of size >= 3: number of multisets of nonzero vectors summing to r}."""
    r = tuple(r)
    res = Counter()
    def vecs_le(rem):
        import itertools
        for v in itertools.product(*[range(x + 1) for x in rem]):
            if any(v):
                yield v
    def rec(rem, last, h):
        if not any(rem):
            res[tuple(h)] += 1
            return
        for v in vecs_le(rem):
            if v > last:                       # nonincreasing order of the chosen parts -> each multiset once
                continue
            s = sum(v)
            hh = list(h)
            if s >= 3:
                hh[s - 3] += 1
            rec(tuple(a - b for a, b in zip(rem, v)), v, hh)
    rec(r, tuple([99] * 4), [0] * 5)
    return dict(res)


def count_table(t):
    """Number of (t, descendant) pairs with a realistic profile."""
    dp = {(0, 0, 0, 0, 0): 1}
    for j in t:
        sp = split_hists(tuple(fa.ROWS[j]))
        new = Counter()
        for h1, c1 in dp.items():
            for h2, c2 in sp.items():
                h = tuple(a + b for a, b in zip(h1, h2))
                if h in ALLOWED:
                    new[h] += c1 * c2
        dp = new
        if not dp:
            return 0
    return sum(c for h, c in dp.items() if h in FINAL)


def job(batch):
    return [(list(t), count_table(tuple(t))) for t in batch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fails", default=str(ROOT / "out/seat_all/fails"))
    ap.add_argument("--out", default="out/seat_all/desc")
    a = ap.parse_args()
    fails = []
    for f in sorted(Path(a.fails).glob("seat_part*of5.jsonl")):
        for line in open(f):
            fails += [tuple(t) for t, _ in json.loads(line)["fails"]]
    fails = sorted(set(fails))
    if a.limit:
        import random
        random.Random(1).shuffle(fails); fails = fails[:a.limit]
    mine = fails[a.part::a.nparts]
    batches = [mine[i:i + 20] for i in range(0, len(mine), 20)]
    t0 = time.time(); res = []
    with Pool(a.procs) as P:
        for r in P.imap_unordered(job, batches, chunksize=1):
            res += r
    o = ROOT / a.out; o.mkdir(parents=True, exist_ok=True)
    (o / f"part{a.part}of{a.nparts}.json").write_text(json.dumps(res))
    cnt = [c for _, c in res]
    print(f"{len(res)} tables in {time.time()-t0:.0f}s | with a realistic descendant: {sum(1 for c in cnt if c)} | pairs total {sum(cnt):.4g} | max {max(cnt) if cnt else 0:.4g}", flush=True)


if __name__ == "__main__":
    main()
