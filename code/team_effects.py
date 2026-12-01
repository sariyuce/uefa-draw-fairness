"""Team-level effects of the draw structure: does a team's place in dense groups change its own chances?

A team's points depend only on its own opponents, so the structure of the rest of the draw can affect a team
only through its rank (who it competes with for the same places). This script measures that effect.

For the 2025/26 Champions League field (ClubElo ratings, 2025-08-01) it samples draws, simulates full league
phases for each draw (independent Poisson goals from Elo, neutral venue, ties broken by goal difference,
goals scored, then at random) and records, per team and draw:
  p24, p8      probability of a top-24 / top-8 finish
  opp_elo      mean Elo of the team's eight opponents (schedule strength)
  x57          number of (5,7)-clusters containing the team
  x57_weak     ... of which the team is one of the two weakest members (by Elo)
  x57_strong   ... of which the team is one of the two strongest members
  x57_sh       ... in which at least three of the other four members are from pots 1-2
                   and the team is from pot 3 or 4 (a weak team inside a strong-heavy cluster)
Then it fits, within team (team fixed effects), p24 on schedule strength and the cluster features.

Samplers: the heuristic generator (default, run sequentially) or UEFA's procedure (--sampler uefa, run in a
pool of --procs processes). --no-triangle adds the cap (no three teams all play each other), so every draw is
at the floor and has no (5,7)-cluster; the within-pot spread of top-24 probabilities then shows how much of
the draw lottery the cap leaves in place.

  python3 code/team_effects.py --draws 4000 --seasons 4000                        # paper, Sec. 3.4
  python3 code/team_effects.py --sampler uefa --no-triangle --draws 1000 --seasons 4000 --procs 8   # capped
  python3 code/team_effects.py --sampler uefa --draws 1000 --seasons 4000 --procs 8                 # control
  python3 code/team_effects.py --curves            # binned curves of Figure 4, from team_effects.npz
  python3 code/team_effects.py --compare           # per-team mean top-24 probability, capped vs uncapped
  python3 code/team_effects.py --opponents         # matches among a team's opponents vs schedule strength
  python3 code/team_effects.py --potmix            # pot composition of the dense five-team groups
Output: out/implications/<name>.npz and <name>.json, <name> = team_effects (heuristic), team_effects_capped
(UEFA procedure with the cap), team_effects_uefa (UEFA procedure without it), team_effects_capped_heuristic;
--curves writes out/implications/team_curves.json, --compare out/implications/capped_vs_uefa.json,
--opponents out/implications/opp_matches.json, --potmix out/implications/pot_mix.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import clusters, fields  # noqa: E402
from core.sampler import heuristic_draw  # noqa: E402
from core.uefa import uefa_draw  # noqa: E402
from implications import elo_snapshot, load_draw  # noqa: E402

OUT = HERE.parent / "out" / "implications"
FIELD = "ucl-25-26"
NAMES = {("heuristic", False): "team_effects", ("uefa", True): "team_effects_capped",
         ("uefa", False): "team_effects_uefa", ("heuristic", True): "team_effects_capped_heuristic"}


def _uefa_job(job):
    """One draw of the 2025/26 field under UEFA's procedure (for the process pool)."""
    seed, no_triangle = job
    f, _ = fields.load_real(FIELD)
    return uefa_draw(f, random.Random(seed), no_triangle=no_triangle)


def goal_rates(elo):
    """Expected goals for each ordered pair (i scoring against j), neutral venue."""
    E = 1.0 / (1.0 + 10 ** ((elo[None, :] - elo[:, None]) / 400.0))
    r = np.clip(E, 0.01, 0.99)
    return np.clip(1.35 * np.sqrt(r / (1 - r)), 0.2, 4.0)


def match_points(mu, gmax=15):
    """Exact (expected points, variance of points) of i against j under independent Poisson goals."""
    from math import exp, factorial
    k = np.arange(gmax + 1)
    fact = np.array([factorial(int(x)) for x in k], dtype=float)
    pmf = np.exp(-mu[..., None]) * mu[..., None] ** k / fact            # P(i scores k against j)
    n = mu.shape[0]
    win = np.zeros((n, n))
    draw = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            M = np.outer(pmf[i, j], pmf[j, i])
            win[i, j] = np.tril(M, -1).sum()
            draw[i, j] = np.trace(M)
    ep = 3 * win + draw
    vp = 9 * win + draw - ep ** 2
    return ep, vp


def simulate(edges, mu, seasons, rng):
    """Return (p24, p8, mean points) per team over `seasons` league phases."""
    e = np.asarray(edges)
    a, b = e[:, 0], e[:, 1]
    ga = rng.poisson(mu[a, b], size=(seasons, len(e)))
    gb = rng.poisson(mu[b, a], size=(seasons, len(e)))
    pa = np.where(ga > gb, 3, np.where(ga == gb, 1, 0))
    pb = np.where(gb > ga, 3, np.where(ga == gb, 1, 0))
    n = mu.shape[0]
    pts, gd, gf = (np.zeros((seasons, n)) for _ in range(3))
    for M, idx, val in ((pts, a, pa), (pts, b, pb), (gd, a, ga - gb), (gd, b, gb - ga), (gf, a, ga), (gf, b, gb)):
        np.add.at(M.T, idx, val.T)
    key = pts * 1e6 + (gd + 200) * 1e3 + gf + rng.random((seasons, n))
    rank = (-key).argsort(axis=1).argsort(axis=1)
    return (rank < 24).mean(0), (rank < 8).mean(0), pts.mean(0)


def features(edges, elo, pot, ep, vp):
    n = len(elo)
    adj = clusters.adjacency(n, edges)
    s = clusters._subsets(n, 5)[clusters.internal_edges(adj, 5) >= 7]
    x = np.bincount(s.ravel(), minlength=n)
    order = np.argsort(np.argsort(elo[s], axis=1), axis=1)       # 0 = weakest member of the set
    weak = np.bincount(s[order <= 1], minlength=n)
    strong = np.bincount(s[order >= 3], minlength=n)
    top = (pot[s] <= 1)                                          # pots 1-2 (0-based 0, 1)
    ntop = top.sum(1, keepdims=True)
    sh = (~top) & ((ntop - top) >= 3)
    shv = np.bincount(s[sh], minlength=n)
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    opp = np.array([elo[l].mean() for l in nb])
    exp_pts = np.array([ep[v, l].sum() for v, l in enumerate(nb)])
    var_pts = np.array([vp[v, l].sum() for v, l in enumerate(nb)])
    return opp, exp_pts, var_pts, x, weak, strong, shv


def within(y, X, team):
    """OLS with team fixed effects (demean within team). Returns coefficients and draw-clustered SEs."""
    yd, Xd = y.copy(), X.copy()
    for t in np.unique(team):
        m = team == t
        yd[m] -= yd[m].mean()
        Xd[m] -= Xd[m].mean(0)
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    res = yd - Xd @ beta
    XtX = np.linalg.inv(Xd.T @ Xd)
    return beta, res, XtX, Xd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seasons", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sampler", choices=("heuristic", "uefa"), default="heuristic")
    ap.add_argument("--no-triangle", action="store_true", help="capped draw: forbid three teams that all meet")
    ap.add_argument("--procs", type=int, default=8, help="processes for --sampler uefa")
    a = ap.parse_args()
    name = NAMES[(a.sampler, a.no_triangle)]
    f, real_edges = fields.load_real(FIELD)
    nodes = sorted(load_draw(FIELD)["nodes"], key=lambda x: (x["pot"], x["id"]))
    snap = elo_snapshot()
    elo = np.array([snap[x["id"]] for x in nodes])
    pot = np.array(f.pot)
    mu = goal_rates(elo)
    ep, vp = match_points(mu)
    all_edges = []
    rng, prng = np.random.default_rng(a.seed), random.Random(a.seed)
    pre = None
    if a.sampler == "uefa":                                      # draws first, in parallel; seeded per draw
        with Pool(a.procs) as pool:
            pre = pool.map(_uefa_job, [(a.seed * 10_000_019 + d, a.no_triangle) for d in range(1, a.draws + 1)],
                           chunksize=4)

    rows, failed = [], 0
    for d in range(a.draws + 1):
        if d == 0:
            edges = real_edges
        elif pre is None:
            edges = heuristic_draw(f, prng, no_triangle=a.no_triangle)
        else:
            edges = pre[d - 1]
        if edges is None:                                        # the sampler gave up on this draw
            failed += 1
            continue
        p24, p8, pts = simulate(edges, mu, a.seasons, rng)
        all_edges.append(np.array(sorted(tuple(sorted(e)) for e in edges), dtype=np.uint8))
        rows.append(np.column_stack([np.full(36, d), np.arange(36), p24, p8, pts, *features(edges, elo, pot, ep, vp)]))
        if d % 200 == 0:
            print(d, flush=True)
    R = np.vstack(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["draw", "team", "p24", "p8", "pts", "opp_elo", "exp_pts", "var_pts", "x57", "x57_weak", "x57_strong",
            "x57_sh"]
    np.savez_compressed(OUT / f"{name}.npz", R=R, cols=cols, names=[x["id"] for x in nodes], elo=elo, pot=pot,
                        edges=np.stack(all_edges))

    S = R[R[:, 0] > 0]                                           # simulated draws only
    team, draw = S[:, 1].astype(int), S[:, 0].astype(int)
    c = {k: i for i, k in enumerate(cols)}
    out = {"field": FIELD, "draws": a.draws, "seasons": a.seasons, "models": {}}
    if (a.sampler, a.no_triangle) != ("heuristic", False):
        out.update(sampler=a.sampler, no_triangle=a.no_triangle, failed=failed, seed=a.seed)
    specs = {
        "schedule": ["opp_elo"],
        "schedule+x57": ["opp_elo", "x57"],
        "schedule+roles": ["opp_elo", "x57_weak", "x57_strong", "x57_sh"],
        "points": ["exp_pts", "var_pts"],
        "points+x57": ["exp_pts", "var_pts", "x57"],
        "points+roles": ["exp_pts", "var_pts", "x57_weak", "x57_strong", "x57_sh"],
    }
    const = {k for k in cols[5:] if S[:, c[k]].std() == 0}       # capped draws: no cluster features at all
    specs = {k: v for k, v in specs.items() if not const & set(v)}
    for yname in ("p24", "pts"):
        for name_, xs in specs.items():
            X = S[:, [c[k] for k in xs]]
            beta, res, XtX, Xd = within(S[:, c[yname]], X, team)
            meat = np.zeros((len(xs), len(xs)))                  # cluster-robust by draw
            for g in np.unique(draw):
                m = draw == g
                sc = Xd[m].T @ res[m]
                meat += np.outer(sc, sc)
            se = np.sqrt(np.diag(XtX @ meat @ XtX))
            sd = X.std(0)
            out["models"][f"{yname}|{name_}"] = {k: {"beta": float(b), "se": float(s_), "sd_within": float(
                np.sqrt(np.mean([X[team == t, i].var() for t in range(36)]))), "sd": float(sd[i])}
                for i, (k, b, s_) in enumerate(zip(xs, beta, se))}
    # real draw: each team's p24 against its own average over simulated draws, and what schedule explains
    real = R[R[:, 0] == 0]
    mean_sim = np.array([S[team == t, c["p24"]].mean() for t in range(36)])
    bp = out["models"]["p24|points"]
    def sched(t, rowv):
        return sum(bp[k]["beta"] * (rowv[c[k]] - S[team == t, c[k]].mean()) for k in ("exp_pts", "var_pts"))
    out["real"] = [{"team": nodes[t]["id"], "pot": int(pot[t]) + 1, "elo": float(elo[t]),
                    "p24_real": float(real[t, c["p24"]]), "p24_sim_mean": float(mean_sim[t]),
                    "schedule_part": float(sched(t, real[t])), "exp_pts": float(real[t, c["exp_pts"]]),
                    "x57": int(real[t, c["x57"]]), "x57_weak": int(real[t, c["x57_weak"]]),
                    "x57_sh": int(real[t, c["x57_sh"]])} for t in range(36)]
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["models"], indent=1))
    return name


def summarise(name="team_effects"):
    """Headline numbers for the paper, from the saved per-team, per-draw table."""
    z = np.load(OUT / f"{name}.npz")
    js = json.loads((OUT / f"{name}.json").read_text())
    R, cols, pot = z["R"], list(z["cols"]), z["pot"]
    c = {k: i for i, k in enumerate(cols)}
    S = R[R[:, 0] > 0]
    team, draw = S[:, 1].astype(int), S[:, 0].astype(int)
    y = S[:, c["p24"]]

    def basis(t):
        m = team == t
        cols_ = []
        for k in ("exp_pts", "var_pts"):
            v = S[m, c[k]]
            cols_.append((v - v.mean()) / (v.std() + 1e-12))
        e, v = cols_
        return m, np.column_stack([np.ones(m.sum()), e, e ** 2, e ** 3, v, v * e])

    feats = ["x57", "x57_weak", "x57_strong", "x57_sh"]
    ry = np.zeros_like(y)
    rx = {k: np.zeros_like(y) for k in feats}
    for t in range(36):                                       # team-specific flexible control for own schedule
        m, B = basis(t)
        P = B @ np.linalg.pinv(B)
        ry[m] = y[m] - P @ y[m]
        for k in feats:
            rx[k][m] = S[m, c[k]] - P @ S[m, c[k]]
    within_var = np.mean([y[team == t].var() for t in range(36)])
    out = {"draws": int(len(np.unique(draw))), "share_own_schedule": float(1 - ry.var() / within_var),
           "resid_sd": float(ry.std()), "noise_sd": float(np.sqrt(y * (1 - y) / js["seasons"]).mean()),
           "within_sd_by_pot": {int(p) + 1: float(np.mean([y[team == t].std() for t in np.where(pot == p)[0]]))
                                for p in range(4)}}
    X = np.column_stack([rx[k] for k in feats])
    beta = np.linalg.lstsq(X, ry, rcond=None)[0]
    res = ry - X @ beta
    out["cluster_r2_after_schedule"] = float(1 - res.var() / ry.var())
    out["cluster_effect_pp_per_sd"] = {k: float(100 * b * rx[k].std()) for k, b in zip(feats, beta)}
    rows = []                                                 # pots 3-4: weakest-member role, top vs bottom quartile
    for t in np.where(pot >= 2)[0]:
        m = team == t
        x = S[m, c["x57_weak"]]
        q1, q3 = np.quantile(x, [0.25, 0.75])
        hi, lo = x >= q3, x <= q1
        rows.append((S[m, c["p24"]][hi].mean() - S[m, c["p24"]][lo].mean(),
                     S[m, c["exp_pts"]][hi].mean() - S[m, c["exp_pts"]][lo].mean()))
    out["weak_member_pots34"] = {"p24_diff": float(np.mean([r[0] for r in rows])),
                                 "exp_pts_diff": float(np.mean([r[1] for r in rows])), "teams": len(rows)}
    out["x57_max"] = int(S[:, c["x57"]].max())                # 0 for capped draws: no (5,7)-cluster anywhere
    js["summary"] = out
    (OUT / f"{name}.json").write_text(json.dumps(js, indent=1))
    print(json.dumps(out, indent=1))


def curves(name="team_effects", nbins=10, min_n=50):
    """Cluster role against schedule strength, binned (Figure fig:whopays). For each team of pots 3-4 and each
    simulated draw: the team's top-24 probability and its own schedule, both as deviations from the team's mean
    over all draws, pooled over the teams and cut into `nbins` quantile bins of the schedule measure. Draws are
    split as in summarise(): the team's top quarter of x57_weak (it is one of the two weakest members of many
    (5,7)-clusters) and its bottom quarter. Two schedule measures, both oriented so that larger = harder:
    expected points lost to the team's own eight opponents (exp_pts, the schedule of summarise(); the figure
    plots it) and the mean Elo of the opponents.
    `gap` is the mean absolute difference between the two groups' binned means over the bins in which both groups
    have at least `min_n` draws.

      python3 code/team_effects.py --curves
    Output: out/implications/team_curves.json
    """
    z = np.load(OUT / f"{name}.npz")
    R, cols, pot = z["R"], list(z["cols"]), z["pot"]
    c = {k: i for i, k in enumerate(cols)}
    S = R[R[:, 0] > 0]                                        # simulated draws only
    team = S[:, 1].astype(int)
    teams = np.where(pot >= 2)[0]
    out = {"source": f"{name}.npz", "draws": int(len(np.unique(S[:, 0]))), "teams": int(len(teams)),
           "bins": nbins, "min_n": min_n, "plotted": "exp_pts_lost", "measures": {}}
    for meas, col, sign in (("exp_pts_lost", "exp_pts", -1.0), ("opp_elo", "opp_elo", 1.0)):
        xs, ys, gs = [], [], []
        for t in teams:
            m = team == t
            x, y, w = sign * S[m, c[col]], S[m, c["p24"]], S[m, c["x57_weak"]]
            q1, q3 = np.quantile(w, [0.25, 0.75])
            xs.append(x - x.mean())
            ys.append(y - y.mean())
            gs.append(np.where(w >= q3, 1, np.where(w <= q1, -1, 0)))
        X, Y, G = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
        edges = np.quantile(X, np.linspace(0, 1, nbins + 1))
        b = np.clip(np.searchsorted(edges, X, side="right") - 1, 0, nbins - 1)
        rows, gaps = [], []
        for i in range(nbins):
            row = {"lo_edge": float(edges[i]), "hi_edge": float(edges[i + 1])}
            for key, sel in (("all", b == i), ("top", (b == i) & (G == 1)), ("bottom", (b == i) & (G == -1))):
                row[key] = {"n": int(sel.sum()), "x": float(X[sel].mean()), "y": float(Y[sel].mean())}
            if row["top"]["n"] >= min_n and row["bottom"]["n"] >= min_n:
                gaps.append(abs(row["top"]["y"] - row["bottom"]["y"]))
            rows.append(row)
        out["measures"][meas] = {
            "bins": rows, "gap": float(np.mean(gaps)), "gap_max": float(np.max(gaps)), "gap_bins": len(gaps),
            "group_mean": {k: {"n": int((G == v).sum()), "x": float(X[G == v].mean()), "y": float(Y[G == v].mean())}
                           for k, v in (("top", 1), ("bottom", -1))}}
    (OUT / "team_curves.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("gap", "gap_max", "gap_bins", "group_mean")}
                      for k, v in out["measures"].items()}, indent=1))


def compare(base="team_effects_uefa", capped="team_effects_capped"):
    """Does the cap move a team's average chances? Per team, the mean top-24 probability over the draws of UEFA's
    procedure without (base) and with the cap (capped), 1,000 draws each of the 2025/26 field; the real draw
    (draw 0) is excluded, as in summarise(). The standard error of each difference combines the two standard
    errors of the mean over draws (each draw's probability already includes its season-to-season noise).

      python3 code/team_effects.py --compare
    Output: out/implications/capped_vs_uefa.json
    """
    zb, zc = np.load(OUT / f"{base}.npz"), np.load(OUT / f"{capped}.npz")
    assert list(zb["names"]) == list(zc["names"]) and list(zb["cols"]) == list(zc["cols"])
    c = {k: i for i, k in enumerate(zb["cols"])}
    stats = []
    for z in (zb, zc):
        S = z["R"][z["R"][:, 0] > 0]                          # simulated draws only
        team, y = S[:, 1].astype(int), S[:, c["p24"]]
        stats.append([(y[team == t].mean(), y[team == t].std(ddof=1) / np.sqrt((team == t).sum()),
                       int((team == t).sum())) for t in range(36)])
    rows = []
    for t in range(36):
        (mb, sb, nb), (mc, sc, nc) = stats[0][t], stats[1][t]
        se = float(np.hypot(sb, sc))
        rows.append({"team": str(zb["names"][t]), "pot": int(zb["pot"][t]) + 1, "p24_uefa": float(mb),
                     "p24_capped": float(mc), "diff": float(mc - mb), "se": se, "z": float((mc - mb) / se),
                     "draws_uefa": nb, "draws_capped": nc})
    d = np.array([r["diff"] for r in rows])
    z_ = np.array([r["z"] for r in rows])
    out = {"base": base, "capped": capped, "field": FIELD, "teams": rows,
           "max_abs_diff": float(np.abs(d).max()), "max_abs_team": rows[int(np.abs(d).argmax())]["team"],
           "max_abs_z": float(np.abs(z_).max()), "n_abs_z_gt2": int((np.abs(z_) > 2).sum()),
           "mean_abs_diff": float(np.abs(d).mean()), "mean_se": float(np.mean([r["se"] for r in rows]))}
    (OUT / "capped_vs_uefa.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "teams"}, indent=1))


def opponents(names=("team_effects", "team_effects_uefa")):
    """Do strong opponents play each other more often? For every simulated draw of each run in `names` (the real
    draw, draw 0, is excluded, as in summarise()) it counts the matches among each team's eight opponents, which is
    the number of triangles through the team, diag(A^3)/2 for the draw's adjacency matrix A. Then, for each team of
    pots 3-4, it compares the team's top and bottom quarters of draws as summarise() does, and averages over the
    teams:
      tri_by_oppelo         matches among the opponents, quarters by the opponents' mean Elo (strongest - weakest)
      weak_by_oppelo        x57_weak (times one of the two weakest members of a (5,7)-cluster), same quarters
      x57_by_oppelo         x57 (all (5,7)-clusters containing the team), same quarters
      weak_share_by_oppelo  share of those clusters in which the team is one of the two weakest, same quarters
      p24_by_oppelo         top-24 probability, same quarters
      p24_by_tri            top-24 probability, quarters by the matches among the opponents (most - fewest)
      p24_by_weak, oppelo_by_weak   quarters by x57_weak, as in summarise() (p24_by_weak is its p24_diff)
    It also reports each team's means and the within-team correlations (each variable centred on the team's mean,
    pooled over the teams) of x57_weak with the matches among the opponents and with their mean Elo, and of those
    two with each other. Team-effects run first (team_effects = Sec. 3.4, team_effects_uefa = robustness).

      python3 code/team_effects.py --opponents
    Output: out/implications/opp_matches.json
    """
    def quarters(v):
        q1, q3 = np.quantile(v, [0.25, 0.75])
        return v >= q3, v <= q1

    out = {"field": FIELD, "runs": {}}
    for name in names:
        z = np.load(OUT / f"{name}.npz")
        R, E, elo, pot = z["R"], z["edges"].astype(np.int64), z["elo"], z["pot"]
        c = {k: i for i, k in enumerate(z["cols"])}
        n = len(elo)
        assert len(R) == n * len(E) and (R[:, 1] == np.tile(np.arange(n), len(E))).all()   # 36 rows per draw
        tri = np.zeros(len(R))
        for j, e in enumerate(E):                                # edges[j] is the draw of rows 36j .. 36j + 35
            A = np.zeros((n, n), dtype=np.int64)
            A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = 1
            rows = slice(n * j, n * (j + 1))
            assert (A.sum(1) == 8).all() and np.allclose((A * elo).sum(1) / 8, R[rows, c["opp_elo"]])
            tri[rows] = np.diag(A @ A @ A) // 2
        S = R[:, 0] > 0                                          # simulated draws only
        team = R[:, 1].astype(int)
        teams = np.where(pot >= 2)[0]
        diffs, means, cen, per_team = {}, {}, {}, []
        for t in teams:
            m = S & (team == t)
            o, w, x, p = (R[m, c[col]] for col in ("opp_elo", "x57_weak", "x57", "p24"))
            k = tri[m]
            row = {}
            hi, lo = quarters(o)
            row.update(tri_by_oppelo=k[hi].mean() - k[lo].mean(), weak_by_oppelo=w[hi].mean() - w[lo].mean(),
                       x57_by_oppelo=x[hi].mean() - x[lo].mean(),
                       weak_share_by_oppelo=w[hi].sum() / x[hi].sum() - w[lo].sum() / x[lo].sum(),
                       p24_by_oppelo=p[hi].mean() - p[lo].mean())
            hi, lo = quarters(k)
            row.update(p24_by_tri=p[hi].mean() - p[lo].mean())
            hi, lo = quarters(w)
            row.update(p24_by_weak=p[hi].mean() - p[lo].mean(), oppelo_by_weak=o[hi].mean() - o[lo].mean())
            for key, v in row.items():
                diffs.setdefault(key, []).append(float(v))
            for key, v in (("tri", k), ("x57_weak", w), ("x57", x), ("opp_elo", o)):
                means.setdefault(key, []).append(float(v.mean()))
                cen.setdefault(key, []).append(v - v.mean())
            per_team.append({"team": str(z["names"][t]), "pot": int(pot[t]) + 1, "draws": int(m.sum()),
                             "mean_tri": float(k.mean()), **{key: float(v) for key, v in row.items()}})
        C = {k: np.concatenate(v) for k, v in cen.items()}
        corr = {f"{a}|{b}": float(np.corrcoef(C[a], C[b])[0, 1])
                for a, b in (("x57_weak", "tri"), ("x57_weak", "opp_elo"), ("tri", "opp_elo"))}
        out["runs"][name] = {"draws": int(len(np.unique(R[S, 0]))), "teams": len(teams),
                             **{k: float(np.mean(v)) for k, v in diffs.items()},
                             "mean": {k: float(np.mean(v)) for k, v in means.items()},
                             "corr_within": corr, "per_team": per_team}
    (OUT / "opp_matches.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_team"} for k, v in out["runs"].items()},
                     indent=1))


def potmix(names=("team_effects", "team_effects_uefa")):
    """Pot composition of the dense five-team groups. For every simulated draw of each run in `names` (the real draw,
    draw 0, is excluded, as in summarise()) it finds the five-sets with at least seven internal matches, the
    (5,7)-clusters, as features() does, and records:
      patterns           share of the dense groups with each sorted pot-count pattern ("2-1-1-1": two members from
                         one pot and one from each other pot), pooled over all dense groups of the run
      top_ge3            share of the dense groups with at least three members from pots 1-2, pooled
      top_ge3_draw_mean, top_ge3_draw_sd   mean and standard deviation over the draws of each draw's share
      dense_per_draw     mean number of dense groups per draw
    The pot of every five-set is fixed by the field, so its pattern is computed once. Baselines for a five-set
    drawn uniformly from the 36 teams (nine per pot), in closed form and checked against all C(36,5) five-sets:
    P(at least three from pots 1-2) = sum_{k>=3} C(18,k) C(18,5-k) / C(36,5) = 1/2 (by symmetry, since 5 is odd),
    and P(2-1-1-1) = 4 C(9,2) 9^3 / C(36,5). Team-effects runs first (team_effects = Sec. 3.4, heuristic sampler;
    team_effects_uefa = UEFA's procedure).

      python3 code/team_effects.py --potmix
    Output: out/implications/pot_mix.json
    """
    from math import comb

    pots = {name: np.asarray(np.load(OUT / f"{name}.npz")["pot"]) for name in names}
    pot = pots[names[0]]
    assert all((p == pot).all() for p in pots.values()) and np.bincount(pot).tolist() == [9, 9, 9, 9]
    s = clusters._subsets(36, 5)
    cnt = np.stack([(pot[s] == q).sum(1) for q in range(4)], axis=1)              # members per pot, per five-set
    pat = -np.sort(-cnt, axis=1)                                                 # sorted pot-count pattern
    keys, pid = np.unique(pat @ np.array([1000, 100, 10, 1]), return_inverse=True)
    labels = ["-".join(str(k)) for k in keys]                                    # e.g. 2111 -> "2-1-1-1"
    top3 = (cnt[:, 0] + cnt[:, 1]) >= 3                                          # pots 1-2 are 0, 1 (0-based)
    total = comb(36, 5)
    p_top = sum(comb(18, k) * comb(18, 5 - k) for k in range(3, 6)) / total
    p_2111 = 4 * comb(9, 2) * 9 ** 3 / total
    enum = np.bincount(pid, minlength=len(labels)) / len(pid)                    # all C(36,5) five-sets
    assert abs(enum[labels.index("2-1-1-1")] - p_2111) < 1e-12 and abs(top3.mean() - p_top) < 1e-12
    out = {"field": FIELD, "baseline": {"top_ge3": p_top, "pattern_2111": p_2111,
                                        "patterns": {l_: float(x) for l_, x in zip(labels, enum)}}, "runs": {}}
    for name in names:
        E = np.load(OUT / f"{name}.npz")["edges"].astype(np.int64)
        hist, ntop, per_draw, nd = np.zeros(len(labels)), 0, [], []
        for j, e in enumerate(E):
            if j == 0:
                continue                                           # the real draw
            adj = clusters.adjacency(36, e)
            dense = clusters.internal_edges(adj, 5) >= 7
            hist += np.bincount(pid[dense], minlength=len(labels))
            k = int(top3[dense].sum())
            ntop += k
            per_draw.append(k / dense.sum())
            nd.append(int(dense.sum()))
        n = hist.sum()
        out["runs"][name] = {"draws": len(nd), "dense_per_draw": float(np.mean(nd)), "dense_groups": int(n),
                             "patterns": {l_: float(h / n) for l_, h in zip(labels, hist) if h},
                             "top_ge3": ntop / n, "top_ge3_draw_mean": float(np.mean(per_draw)),
                             "top_ge3_draw_sd": float(np.std(per_draw, ddof=1))}
    (OUT / "pot_mix.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if "--summarise-only" in sys.argv:                       # e.g. --summarise-only team_effects_capped
        i = sys.argv.index("--summarise-only")
        summarise(sys.argv[i + 1] if len(sys.argv) > i + 1 else "team_effects")
    elif "--curves" in sys.argv:                             # binned curves for Figure fig:whopays
        curves()
    elif "--compare" in sys.argv:                            # per-team effect of the cap (Sec. evaluation)
        compare()
    elif "--opponents" in sys.argv:                          # matches among a team's opponents (Sec. 3.4)
        opponents()
    elif "--potmix" in sys.argv:                             # pot composition of the dense groups (Sec. 3.4)
        potmix()
    else:
        summarise(main())
