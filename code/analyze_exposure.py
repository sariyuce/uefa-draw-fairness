"""Summaries of the Monte Carlo runs (out/exposure) and the existence grid (out/grid).

  python3 code/analyze_exposure.py          # -> out/analysis/exposure_summary.json (and a printed digest)
  python3 code/analyze_exposure.py --tail   # -> out/analysis/tail.json only (seconds; Figure tail, Sec. 6.4)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REAL = ["ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27"]


def team_stats(d, k=5, m=7):
    t = d[f"team{k}"][:, :, m:].sum(-1).astype(float)        # draws x teams
    sizes = np.bincount(d["assoc"])[d["assoc"]]
    return t, sizes, d["pot"]


def by_group(t, keys):
    out = {}
    for g in sorted(set(keys.tolist())):
        sel = keys == g
        x = t[:, sel]
        out[int(g)] = {"teams": int(sel.sum()), "mean": float(x.mean()),
                       "p_any": float((x > 0).mean()),
                       "se": float(x.mean(1).std() / np.sqrt(len(x)))}
    return out


def pot_adjusted(t, sizes, pots):
    """Mean exposure by association size after subtracting each pot's mean (within-pot contrast)."""
    tm = t.mean(0)
    resid = tm.copy()
    for p in set(pots.tolist()):
        resid[pots == p] -= tm[pots == p].mean()
    return {int(s): float(resid[sizes == s].mean()) for s in sorted(set(sizes.tolist()))}, \
        float(np.corrcoef(sizes, resid)[0, 1]) if sizes.std() > 0 else None


def pot_adjusted_se(t, sizes, pots):
    """Monte Carlo standard error of pot_adjusted's means: the same contrast in every draw, SE over draws."""
    r = t.copy()
    for p in set(pots.tolist()):
        r[:, pots == p] -= t[:, pots == p].mean(1, keepdims=True)
    return {int(s): float(r[:, sizes == s].mean(1).std() / np.sqrt(len(r))) for s in sorted(set(sizes.tolist()))}


TAIL_RUNS = (("uefa", "ucl-25-26-uefa-cap2-s0"), ("capped", "ucl-25-26-uefa-cap2-trifree-s0"))


def tail(root):
    """The small summary behind Figure tail (Sec. 6.4), so that the figure and the paper's checks need no Monte Carlo
    archive: for the 2025/26 Champions League field under UEFA's procedure and under the capped draw, the distribution
    of the densest five-team group over the draws and the mean number of five-team groups with m = 0..10 internal
    matches per draw (from the per-draw hist5 arrays), and the range over draws of the mean internal matches of a
    five-team group (the same in every draw: Sec. 4.1)."""
    res = {}
    for key, tag in TAIL_RUNS:
        h5 = np.load(root / "exposure" / f"{tag}.npz")["hist5"]
        mx5 = np.array([np.nonzero(r)[0].max() for r in h5])
        groups = h5.sum(1)
        mean_int = (h5 * np.arange(h5.shape[1])).sum(1) / groups
        assert len(set(groups.tolist())) == 1
        res[key] = {"source": f"out/exposure/{tag}.npz", "draws": int(len(h5)), "groups_per_draw": int(groups[0]),
                    "D5_hist": {str(int(m)): int((mx5 == m).sum()) for m in sorted(set(mx5.tolist()))},
                    "mean_groups_by_m": h5.mean(0).tolist(),
                    "mean_internal_range": [float(mean_int.min()), float(mean_int.max())]}
    out = HERE.parent / "out" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tail.json").write_text(json.dumps(res, indent=1))
    print({k: (v["draws"], v["D5_hist"]) for k, v in res.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent / "out"))
    ap.add_argument("--tail", action="store_true", help="write out/analysis/tail.json only")
    a = ap.parse_args()
    root = Path(a.root)
    if a.tail:
        return tail(root)
    res = {"real": {}, "profiles": [], "existence": None}

    for f in REAL:
        rec = {}
        for tag in ("uefa", "heuristic", "uefa-trifree"):
            p = root / "exposure" / f"{f}-{tag.replace('-trifree', '')}-cap2{'-trifree' if 'trifree' in tag else ''}-s0.npz"
            if not p.exists():
                continue
            d = np.load(p, allow_pickle=True)
            h5 = d["hist5"]
            mx5 = np.array([np.nonzero(r)[0].max() for r in h5])
            rec[tag] = {"draws": int(len(h5)), "failed": int(d["failed"]),
                        "tri_mean": float(d["tri"].mean()),
                        "count57_mean": float(h5[:, 7:].sum(1).mean()),
                        "p_max5_ge": {m: float((mx5 >= m).mean()) for m in range(6, 11)}}
            if "hist6" in d.files:
                mx6 = np.array([np.nonzero(r)[0].max() for r in d["hist6"]])
                rec[tag]["p_max6_ge"] = {m: float((mx6 >= m).mean()) for m in range(9, 16)}
            if tag != "uefa-trifree":
                t, sizes, pots = team_stats(d)
                rec[tag]["by_size"] = by_group(t, sizes)
                rec[tag]["by_pot"] = by_group(t, pots + 1)
                adj, r = pot_adjusted(t, sizes, pots)
                rec[tag]["by_size_within_pot"] = adj
                rec[tag]["by_size_within_pot_se"] = pot_adjusted_se(t, sizes, pots)
                rec[tag]["corr_size_within_pot"] = r
                rec[tag]["team_min_max"] = [float(t.mean(0).min()), float(t.mean(0).max())]
            rec[tag]["_pairfreq"] = d["pairfreq"]
            rec[tag]["_names"] = d["names"]
        if "uefa" in rec and "uefa-trifree" in rec:
            P, Q = rec["uefa"]["_pairfreq"], rec["uefa-trifree"]["_pairfreq"]
            names = rec["uefa"]["_names"]
            assert (rec["uefa-trifree"]["_names"] == names).all()      # the same team order in both runs
            iu = np.triu_indices(len(P), 1)
            diff = (Q - P)[iu]
            # per-team total variation distance between opponent distributions (each sums to 8)
            tv = 0.5 * np.abs(Q - P).sum(1) / 8
            # the pairing whose probability of meeting changes most: its clubs, without and with the cap
            k = int(np.abs(diff).argmax())
            i, j = int(iu[0][k]), int(iu[1][k])
            # the pairings that can occur (drawn at least once by either procedure) and the share of them whose
            # probability moves by more than 2 percentage points under the cap (Sec. 3.6)
            possible = (P[iu] > 0) | (Q[iu] > 0)
            rec["distortion_trifree_vs_uefa"] = {"max_abs": float(np.abs(diff).max()),
                                                 "mean_abs": float(np.abs(diff).mean()),
                                                 "team_tv_mean": float(tv.mean()),
                                                 "team_tv_max": float(tv.max()),
                                                 "max_pair": [str(names[i]), str(names[j])],
                                                 "max_pair_p": [float(P[i, j]), float(Q[i, j])],
                                                 "pairs_possible": int(possible.sum()),
                                                 "share_pairs_gt2pp": float((np.abs(diff)[possible] > 0.02).mean())}
            # sampling noise of the same statistic if both runs came from one law (normal approximation)
            n1, n2 = rec["uefa"]["draws"], rec["uefa-trifree"]["draws"]
            pm = (P * n1 + Q * n2) / (n1 + n2)
            sig = np.sqrt(pm * (1 - pm) * (1 / n1 + 1 / n2))
            rec["distortion_trifree_vs_uefa"]["team_tv_noise"] = float((0.5 * np.sqrt(2 / np.pi) * sig.sum(1) / 8).mean())
            rec["distortion_trifree_vs_uefa"]["max_abs_z"] = float((np.abs(Q - P)[iu] / np.maximum(sig[iu], 1e-12)).max())
            rec["distortion_trifree_vs_uefa"]["max_abs_sd"] = float(sig[iu][np.abs(diff).argmax()])
        if "uefa" in rec and "heuristic" in rec:
            P, Q = rec["uefa"]["_pairfreq"], rec["heuristic"]["_pairfreq"]
            rec["distortion_heuristic_vs_uefa"] = {"team_tv_mean": float((0.5 * np.abs(Q - P).sum(1) / 8).mean())}
        for v in rec.values():
            if isinstance(v, dict):
                v.pop("_pairfreq", None)
                v.pop("_names", None)
        res["real"][f] = rec

    # profile runs: exposure vs association size, pooled within pot
    pooled = defaultdict(list)
    for p in sorted((root / "exposure").glob("prof-*.npz")):
        d = np.load(p, allow_pickle=True)
        if "team5" not in d.files:                 # every draw deadlocked: no valid draw for this field
            sizes = np.bincount(d["assoc"])[d["assoc"]]
            res["profiles"].append({"tag": p.stem, "amax": int(sizes.max()), "failed": int(d["failed"]),
                                    "no_draws": True})
            continue
        t, sizes, pots = team_stats(d)
        tm = t.mean(0)
        resid = tm.copy()
        for q in set(pots.tolist()):
            resid[pots == q] -= tm[pots == q].mean()
        for s, r in zip(sizes.tolist(), resid.tolist()):
            pooled[s].append(r)
        h5 = d["hist5"]
        mx5 = np.array([np.nonzero(r)[0].max() for r in h5])
        res["profiles"].append({"tag": p.stem, "amax": int(sizes.max()), "failed": int(d["failed"]),
                                "count57_mean": float(h5[:, 7:].sum(1).mean()),
                                "p_max5_ge8": float((mx5 >= 8).mean()),
                                "p_max5_ge9": float((mx5 >= 9).mean()),
                                "tri_mean": float(d["tri"].mean())})
    res["profiles_pooled_within_pot"] = {int(s): {"teams": len(v), "mean_resid": float(np.mean(v)),
                                                  "se": float(np.std(v) / np.sqrt(len(v)))}
                                         for s, v in sorted(pooled.items())}

    ex = root / "grid" / "existence.json"
    if ex.exists():
        res["existence"] = json.loads(ex.read_text())

    out = HERE.parent / "out" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "exposure_summary.json").write_text(json.dumps(res, indent=1, default=float))

    for f, rec in res["real"].items():
        u = rec.get("uefa", {})
        print(f"\n{f}: uefa count(5,>=7)={u.get('count57_mean', 0):.1f} tri={u.get('tri_mean', 0):.1f} "
              f"P(max5>=k)={ {k: round(v, 3) for k, v in u.get('p_max5_ge', {}).items()} }")
        print("  by size :", {s: round(g['mean'], 1) for s, g in u.get("by_size", {}).items()})
        print("  by pot  :", {s: round(g['mean'], 1) for s, g in u.get("by_pot", {}).items()})
        print("  within-pot by size:", {s: round(v, 2) for s, v in u.get("by_size_within_pot", {}).items()},
              "corr", u.get("corr_size_within_pot"))
        print("  heuristic count:", round(rec.get("heuristic", {}).get("count57_mean", 0), 1),
              " trifree failed:", rec.get("uefa-trifree", {}).get("failed"),
              " distortion:", rec.get("distortion_trifree_vs_uefa"),
              " heur-vs-uefa:", rec.get("distortion_heuristic_vs_uefa"))
    print("\nprofiles run:", len(res["profiles"]), "failed draws total:",
          sum(r["failed"] for r in res["profiles"]))
    print("pooled within-pot exposure residual by association size:",
          {s: (round(v["mean_resid"], 2), round(v["se"], 2), v["teams"])
           for s, v in res["profiles_pooled_within_pot"].items()})
    byA = defaultdict(list)
    print("fields with no draws, by largest association:",
          dict(Counter(r["amax"] for r in res["profiles"] if r.get("no_draws"))))
    for r in res["profiles"]:
        if r.get("no_draws"):
            continue
        byA[r["amax"]].append(r["count57_mean"])
    print("count(5,>=7) by largest association:", {k: (len(v), round(np.mean(v), 1), round(min(v), 1), round(max(v), 1))
                                                    for k, v in sorted(byA.items())})


if __name__ == "__main__":
    main()
