"""Compute end-of-league-phase standings from match scores in each
completed-season dataset. Output: data/standings/all_standings.json.
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "vis" / "datasets"
OUT = Path(__file__).resolve().parent / "data" / "standings"
OUT.mkdir(parents=True, exist_ok=True)

COMPLETED = ["ucl-24-25", "ucl-25-26", "uel-24-25", "uel-25-26", "uecl-25-26"]


def standings(d: dict):
    pts = defaultdict(int); gd = defaultdict(int); gf = defaultdict(int); wins = defaultdict(int)
    for e in d["edges"]:
        h, a = e["source"], e["target"]
        hg, ag = e.get("homeGoals"), e.get("awayGoals")
        if hg is None or ag is None:
            continue
        gd[h] += hg - ag; gd[a] += ag - hg
        gf[h] += hg;      gf[a] += ag
        if hg > ag:   pts[h] += 3; wins[h] += 1
        elif hg < ag: pts[a] += 3; wins[a] += 1
        else:         pts[h] += 1; pts[a] += 1
    teams = [n["id"] for n in d["nodes"]]
    ranked = sorted(teams, key=lambda t: (-pts[t], -gd[t], -gf[t], -wins[t], t))
    return ranked, {t: {"pts": pts[t], "gd": gd[t], "gf": gf[t], "wins": wins[t]} for t in teams}


def main() -> None:
    all_standings = {}
    for f in COMPLETED:
        d = json.loads((DS_DIR / f"{f}.json").read_text())
        ranked, table = standings(d)
        all_standings[f] = {"ranked": ranked, "top24": ranked[:24], "top8": ranked[:8], "table": table}
        labels = {n["id"]: n["label"] for n in d["nodes"]}
        print(f"{f}: top-24 cutoff {table[ranked[23]]['pts']} pts (24th = {labels[ranked[23]]})")
    (OUT / "all_standings.json").write_text(json.dumps(all_standings, indent=2, ensure_ascii=False))
    print(f"wrote {OUT / 'all_standings.json'}")


if __name__ == "__main__":
    main()
