# Hidden Clusters in UEFA's League-Phase Draw

Code, data, and interactive visualisation for the paper **"Hidden Clusters in
UEFA's League-Phase Draw: A Structural Fairness Analysis and a Cayley Graph
Fix"** (A. Erdem Sarıyüce, University at Buffalo).

> *When many of your opponents also play each other, your fates are no longer
> independent. We measure how dense sub-tuples of teams in UEFA's new 36-team
> league-phase format depress their joint-advancement probability, and we
> propose a fixed vertex-transitive match graph that eliminates the risk.*

**Interactive visualisation of all 8 real draws + highlighted clusters:**
https://sariyuce.github.io/assets/uefa-draws/

---

## Repository layout

```
vis/              The interactive visualisation (static HTML/JS/Cytoscape).
   datasets/     JSON files for all 8 draws (3 competitions × 2024–26).
   logos/        Local copies of 158 team crests.
   scripts/      Core analysis scripts imported by the reproducibility pipeline.
analysis/        Reproducibility pipeline. One script per headline result
                 from the SSAC 2027 abstract.
```

## Reproducing every headline number

Prerequisites: Python 3.9+, `ortools` (for CP-SAT), `numpy`. Install:

```bash
pip install -r requirements.txt
```

Run the pipeline from the repository root. Each script writes a JSON file
with its numeric output under `analysis/out/`.

| # | Script | Headline number(s) |
|---|--------|---|
| 0a | `python3 analysis/fetch_coefficients.py` | Fetches UEFA 5-year club coefficient tables from kassiesa.net (one-time; cached under `analysis/data/coefficients/`). |
| 0b | `python3 analysis/build_coef_lookup.py` | Maps each dataset's 36 team-ids to the correct 5-year coefficient (covers 288 team-season pairs across the 8 draws). |
| 0c | `python3 analysis/compute_standings.py` | Computes final league-phase standings from the match scores already in the dataset JSONs (for the 5 completed seasons). |
| 1 | `python3 analysis/01_dense_clusters.py` | *"Dense clusters recur in every one of the eight completed draws."* Prints the max 5-tuple and 6-tuple density per draw. |
| 2 | `python3 analysis/02_mechanism_monte_carlo.py --sims 20000` | *"joint P(all k top-24) falls monotonically with m (57% end-to-end at k=6, 39% at k=5)."* |
| 3 | `python3 analysis/03_empirical_case_studies.py` | *"four of five underperform their coefficient-matched baselines by -0.4 to -1.0 standard deviations."* |
| 4 | `python3 analysis/04_g2_joint_prob.py --sims 10000` | *"joint P(all 5 top-24) is 1.4% versus 4.2% ... a 68% reduction."* (UCL 25/26 G2 cluster.) |
| 5 | `python3 analysis/05_sparta_cluster_check.py` | *"Salzburg (pre-season rank 23) missed, the extra failure the cluster predicts."* |
| 6 | `python3 analysis/06_cayley_search.py` | *"we isolate 21 triangle-free isomorphism classes and identify a single configuration with the sparsest clusters."* |
| 7 | `python3 analysis/07_winner_properties.py` | *"it is triangle-free, no 5-tuple exceeds 6 internal matches, every team sits in a structurally identical neighborhood."* |
| 8 | `python3 analysis/08_cpsat_assignment.py` | *"One assignment of the 26/27 UCL field needs the country-rule relaxation on 14 of 144 matches."* (Deterministic, seed = 42.) |
| 9 | `python3 analysis/09_scheduling.py` | *"the 8-matchday schedule is feasible by construction"* (class-1 edge-colouring, proved by CP-SAT). |

### Full pipeline in one go

```bash
python3 analysis/fetch_coefficients.py && \
python3 analysis/build_coef_lookup.py && \
python3 analysis/compute_standings.py && \
for i in 01 02 03 04 05 06 07 08 09; do
  echo "=== $i ==="
  python3 analysis/$i_*.py 2>&1 | tail -10
done
```

Runtime: roughly 5–10 minutes end-to-end on a laptop (dominated by Monte
Carlo and CP-SAT in scripts 2, 4, 8, 9).

## Datasets

Each of the 8 league-phase draws is stored as a single JSON file under
`vis/datasets/`:

- `ucl-24-25.json`, `ucl-25-26.json`, `ucl-26-27.json`
- `uel-24-25.json`, `uel-25-26.json`, `uel-26-27.json`
- `uecl-25-26.json`, `uecl-26-27.json`

Fields:

- `nodes` — the 36 teams: id, label, country, countryCode, pot, logo path
- `edges` — the 144 fixtures (108 for UECL): source, target, round, `homeGoals`, `awayGoals` (null for the 26/27 datasets whose seasons have not yet played)
- `clusters` — a list of highlighted dense sub-tuples per draw

## Citation

If you use this work, please cite:

```
Sarıyüce, A. Erdem. "Hidden Clusters in UEFA's League-Phase Draw: A Structural
Fairness Analysis and a Cayley Graph Fix." Working paper, 2026.
https://github.com/sariyuce/uefa-draw-fairness
```

## License

Code: MIT. Datasets: CC-BY 4.0 (compiled from publicly available
Wikipedia match data).
