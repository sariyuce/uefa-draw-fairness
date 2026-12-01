"""(k, m) structure of the eight real league-phase draws, and where each sits in the simulated law.

  python3 code/real_draws.py
Output: out/analysis/real_draws.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import clusters, fields  # noqa: E402

DRAWS = ["ucl-24-25", "ucl-25-26", "ucl-26-27", "uel-24-25", "uel-25-26", "uel-26-27", "uecl-24-25", "uecl-25-26", "uecl-26-27"]
SIM = HERE.parent / "out" / "exposure"

rows = []
for name in DRAWS:
    f, edges = fields.load_real(name)
    adj = clusters.adjacency(f.n, edges)
    h5, h6 = clusters.histogram(adj, 5), clusters.histogram(adj, 6)
    deg = int(adj.sum(1).max())
    t5, t6 = clusters.turan(5), clusters.turan(6)
    r = {"draw": name, "degree": deg, "triangles": int(clusters.triangles(adj)),
         "max5": int(np.nonzero(h5)[0].max()), "max6": int(np.nonzero(h6)[0].max()),
         "n5_dense": int(h5[t5 + 1:].sum()), "n6_dense": int(h6[t6 + 1:].sum()),
         "hist5_tail": {m: int(h5[m]) for m in range(t5 + 1, len(h5)) if h5[m]},
         "hist6_tail": {m: int(h6[m]) for m in range(t6 + 1, len(h6)) if h6[m]}}
    p = SIM / f"{name}-uefa-cap2-s0.npz"
    if p.exists():
        s = np.load(p)
        cnt = s["hist5"][:, t5 + 1:].sum(1)
        r["sim_n5_dense_mean"] = float(cnt.mean())
        r["sim_pct_le"] = float((cnt <= r["n5_dense"]).mean())
        r["sim_tri_mean"] = float(s["tri"].mean())
    rows.append(r)
    print(r["draw"], {k: v for k, v in r.items() if k not in ("draw", "hist5_tail", "hist6_tail")})
out = HERE.parent / "out" / "analysis"
out.mkdir(parents=True, exist_ok=True)
(out / "real_draws.json").write_text(json.dumps(rows, indent=1))
