"""Monte Carlo over random valid draws of one field.

For every draw: histogram of internal matches over all k-sets (k = 5, 6), and for
each team the number of (k, m)-clusters it belongs to, for every m.

  python3 code/run_exposure.py --field ucl-25-26 --draws 2000 --procs 10 --sampler uefa
  python3 code/run_exposure.py --profile 6x1,5x1,4x2,3x1,2x3,1x8 --placement random --pseed 3

Output: out/exposure/<tag>.npz with
  hist{k}   [draws, C(k,2)+1]      k-sets with exactly m internal matches
  team{k}   [draws, n, C(k,2)+1]   k-sets containing team v with exactly m internal matches
  tri       [draws]                triangles
  pairfreq  [n, n]                 fraction of draws in which u plays v
plus field metadata. Counts for ">= m" are suffix sums over the last axis.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import clusters, fields, sampler, uefa  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "out" / "exposure"
KS = (5, 6)


def one(args):
    field, seed, cap, no_triangle, which = args
    rng = random.Random(seed)
    draw = uefa.uefa_draw if which == "uefa" else sampler.heuristic_draw
    edges = draw(field, rng, cap=cap, no_triangle=no_triangle)
    if edges is None:
        return None
    adj = clusters.adjacency(field.n, edges)
    res = {"tri": clusters.triangles(adj), "adj": adj}
    for k in KS:
        e = clusters.internal_edges(adj, k)
        M = k * (k - 1) // 2 + 1
        s = clusters._subsets(field.n, k)
        team = np.zeros((field.n, M), dtype=np.int32)
        for m in range(clusters.turan(k), M):      # only the dense tail is kept per team
            team[:, m] = np.bincount(s[e == m].ravel(), minlength=field.n)
        res[f"hist{k}"] = np.bincount(e, minlength=M)
        res[f"team{k}"] = team
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field")
    ap.add_argument("--profile", help="association profile, e.g. 6x1,5x1,4x2,3x1,2x3,1x8")
    ap.add_argument("--placement", default="spread", help="spread | top | random (uses --pseed)")
    ap.add_argument("--pseed", type=int, default=0)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--no-triangle", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampler", choices=("heuristic", "uefa"), default="heuristic")
    a = ap.parse_args()

    if a.field:
        field, _ = fields.load_real(a.field)
        tag = a.field
    else:
        pairs = [tuple(int(v) for v in t.split("x")) for t in a.profile.split(",")]
        field = fields.from_profile(pairs, a.placement, random.Random(a.pseed))
        tag = "prof-" + a.profile.replace(",", "_") + f"-{a.placement}"
        tag += f"{a.pseed}" if a.placement == "random" else ""
    tag += f"-{a.sampler}-cap{a.cap}" + ("-trifree" if a.no_triangle else "") + f"-s{a.seed}"

    if (OUT / f"{tag}.npz").exists():       # lets a batch resume after a spot preemption
        print(f"{tag}: already done")
        return
    t0 = time.time()
    jobs =[(field, a.seed * 10_000_019 + i, a.cap, a.no_triangle, a.sampler) for i in range(a.draws)]
    with Pool(a.procs) as pool:
        res = [r for r in pool.imap_unordered(one, jobs, chunksize=8)]
    failed = sum(r is None for r in res)
    res = [r for r in res if r is not None]
    OUT.mkdir(parents=True, exist_ok=True)
    out = {key: np.array([r[key] for r in res]) for key in (res[0] if res else []) if key != "adj"}
    out["pairfreq"] = sum(r["adj"].astype(np.int64) for r in res) / max(len(res), 1)
    np.savez_compressed(OUT / f"{tag}.npz", pot=field.pot, assoc=field.assoc,
                        names=np.array(field.names), failed=failed, **out)
    print(f"{tag}: {len(res)} draws, {failed} failed, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
