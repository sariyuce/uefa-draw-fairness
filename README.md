# Hidden clusters in UEFA's league-phase draw

Code and data for the SSAC 2027 paper *Hidden Clusters in UEFA's League-Phase Draw: A Structural
Fairness Analysis and a Cayley Graph Fix*. Every number, table and figure in `paper/main.tex` is produced
by the scripts here, and `make verify` checks that the paper quotes them correctly.

The Conference League analysis (`code/uecl.py`, `out/uecl/`) is not part of the paper's appendices; its write-up will be released separately.

## Quick start

```bash
pip install -r requirements.txt
make test         # unit tests, a few seconds
make verify       # recompute every number quoted in the paper from out/ and check the text (264 checks)
make paper-only   # redraw every figure from the stored outputs and build paper/main.pdf
```

The repository holds every stored output that `make test`, `make verify` and the figures read: about 80 MB in
`out/`, `data/` and `web/data/`. It does not hold the raw outputs of the long runs: the Monte Carlo draws
(`out/exposure/`, 330 MB, apart from the twelve small files the tests read), the logs and shards of the cloud runs
(`out/logs/`, the raw B1 shards `out/fields_all/b1/certify_part*`), and the Holt--Royle census (download it with
`bash scripts/fetch_census.sh`). `make heavy` regenerates the Monte Carlo draws. A deposit of the raw outputs on
Zenodo is planned; the link will be added here. `make paper` and `make figures` also check whether any output is out
of date and would rerun the long steps on a fresh clone, so use `make paper-only` unless you want to recompute.

Earlier material from the abstract stage stays in `analysis/` (one script per abstract-era result) and `vis/` (the
interactive viewer of the nine real draws, https://sariyuce.github.io/assets/uefa-draws/). The full paper's code is in
`code/`.

## Design finder: which Cayley designs fit my field?

`code/find_designs.py` lists the Cayley designs (all vertex-transitive) of the league phase that fit a given field, sparsest
first. For each one it decides exactly, with CP-SAT, whether the teams can be placed on it under the draw rules:
- the pot rule;
- no same-association matches;
- at most `--cap` opponents from any one association;
- optionally, prohibited clashes.

```bash
python3 code/find_designs.py --field ucl-25-26                       # a real field (data/draws/)
python3 code/find_designs.py --teams myfield.csv --out designs.json  # your own field: name,association,pot
python3 code/find_designs.py --profile "6 5 4^2 3 2^3 1^8"           # association sizes only; pots left free
python3 code/find_designs.py --field uecl-26-27 --uefa-banned        # Conference League (6 pots of 6)
```

**Candidates.**
- UCL/UEL format: the 33 triangle-free designs from the Holt–Royle census, or all 443 pot-legal designs with `--candidates all`.
- UECL format: the triangle-free Cayley designs over all 14 groups of order 36.

**Ranking.** Designs are ranked by D5, the most matches inside any five-team group (the format forces at least 6 for the UCL/UEL and at least 5 for the UECL), then by how many five-team groups reach D5. D6 is also shown.

**Output.** `--out` writes one valid placement per feasible design: each team's position and opponents. In `--profile` mode the output is instead the association and pot of every position.

**When no design fits.** Try `--cap 3`, `--candidates all`, or a longer `--time-limit`. `UNKNOWN` means the solver ran out of time.

### Web version

`web/` is a static page that does the same in the browser: a field editor (associations × pots, presets for the
nine real fields, CSV import/export, "pots unknown" mode), a ranked list of designs solved exactly with MiniZinc
(WebAssembly), and a match-graph view of any fitting design (densest five-club group highlighted, opponents per
club, CSV download). Host the folder as is (e.g. GitHub Pages); to try it locally run
`cd web && python3 -m http.server` and open http://localhost:8000 (opening the file directly does not work).
`python3 code/export_web.py` (or `make web`) regenerates `web/data/` from `out/`.

## Reproducing from scratch

| Step | Command | Time | Output |
|---|---|---|---|
| Inputs | `bash scripts/fetch_census.sh` | 1 min | `data/census/` (Holt–Royle census, checksummed) |
| Admissible profiles | `python3 code/make_profiles.py` | 4 min | `out/profiles.json` |
| Census screen | `make out/census/screen.json` | 10 min | pot splits, triangles, densest sets of all 6,633 graphs |
| Strict seating, capacity, metrics, design selection, team-level study, Conference League, the real draws in detail, deploying the fixed design | `make light` | ~4 h on 8 cores | `out/census/`, `out/checks/`, `out/implications/`, `out/uecl/`, `out/empirical/`, `out/deploy/`, `out/analysis/`, figures |
| Long runs | `make heavy PROCS=88` | ~23 h on 88 cores | `out/exposure/`, `out/grid/existence.json` |
| Exact counts of valid fields, the rules-only universe, the hard fields | `make fields` (the short runs) | ~30 min on 8 cores | `out/fields/`, `out/rules_profiles/`, `out/fields_all/{lp_invalid,example}.json`, `out/universal/` |
| Cloud runs behind the exact results: Phase A/B0 counts, B1 certification of 45.6 million maximal tables, Phase C | `make fields-heavy` (prints the commands) | B1: 5 VMs of 88 cores, about 1 h each; Phase C: 1 VM, about 3 min | `out/fields_all/` |
| Cayley check, match days, the realistic fields no triangle-free design fits | `make cayley matchdays symm_vs_tf` | 5 min, 10 s, ~1 h on 8 cores | `out/census/{cayley_all,cayley_check,match_days,symm_vs_tf}.json` |
| Paper | `make paper` | 1 min | `paper/main.pdf` |

`make all` runs everything in order (the cloud runs of the exact field counts are only listed, by `make fields-heavy`). Steps are file targets, so finished steps are skipped. The long runs
were done on a Google Cloud c3-highcpu-88 VM; `scripts/run_exposure_real.sh` and
`scripts/run_grid_and_profiles.sh` are the exact job scripts. The exact field counts were also run on gcloud, sharded on
spot c3-highcpu-88 VMs (88 processes each): B1 on 5 VMs, about an hour each, and Phase C on one VM, about three minutes;
`make fields-heavy` lists the commands.

## Where each result comes from

Rows follow the paper. Every number quoted in the text has a check in `code/paper_numbers.py` (`make verify`).

| Paper | Script | Output |
|---|---|---|
| Figure 1 (the real 2025/26 draw and the circulant $C_{36}(1,8,10,17)$) | `code/make_figures.py` (`fig_rings`) | `paper/figures/fig_rings_{a,b,leg}.pdf` |
| Section 2 box: the 4,011 profiles, the 187 and 405 access-list profiles, the 429 and 507 pattern profiles, valid fields in them; the existence, realistic and random sets | `code/make_profiles.py`, `code/rules_profiles.py`, `code/size_patterns.py`, `code/fields_all.py`, `code/run_grid.py` | `out/profiles.json`, `out/profiles_v2/`, `out/rules_profiles/`, `out/fields_all/`, `out/grid/` |
| Section 3.1: the floor theorem, the Mantel bound, the averaging lemma | proofs in Appendix A; `tests/test_core.py` checks them on random graphs and on the stored draws | `out/exposure/*.npz` (twelve files) |
| Section 3.2, Table 1: dense groups in the six real draws, UEFA's simulated range, the random baseline | `code/real_draws.py`, `code/run_exposure.py`, `code/analyze_exposure.py`, `code/checks.py random_baseline`, `code/empirical.py counts` | `out/analysis/{real_draws,exposure_summary}.json`, `out/checks/random_baseline.json`, `out/empirical/counts.json` |
| Section 3.3: the exact test for which fields admit a draw (2,152,182,456 of 3,720,036,368 fields of the 2025/26 profile, the 350 exceptions), Table 2 and the existence figure, the 748-field realistic set | `code/count_fields.py`, `code/fields_all.py`, `code/run_grid.py`, `code/design_select.py`, `code/checks.py` | `out/fields/`, `out/fields_all/`, `out/grid/existence.json`, `out/census/design_select.json`, `out/checks/unseatable.json` |
| Section 4.1, Figure 2: the joint-advancement penalty (model a) | `code/implications.py mechanism`, `code/make_figures.py` (`fig_penalty`) | `out/implications/mechanism.json`, `paper/figures/fig_penalty_{5,6}.pdf` |
| Section 4.2, Figure 3 and Tables of Appendix D: the 2025/26 group against matched controls (model b), its bootstrap intervals, sensitivity to draw rates and home advantage, completed seasons | `code/implications.py` (`g2`, `g2_boot`, `sensitivity`, `observed_g2`, `cases`) | `out/implications/` |
| Section 4.2, Appendix F: real seasons, the 2026/27 six-team groups | `code/empirical.py` (`outcomes`, `predictions`, `named`) | `out/empirical/` |
| Section 4.3, Figure of Appendix D: a club's chance is its own schedule (model c) | `code/team_effects.py` | `out/implications/team_effects*.json`, `team_curves.json`, `pot_mix.json` |
| Section 4.3 (zero-sum): invariants of internal matches and of the top 24 | `code/checks.py zerosum` | `out/checks/zerosum.json` |
| Section 5.2, Figure 4: four Cayley designs | `code/fig_designs4.py` | `paper/figures/fig_designs4.pdf` |
| Section 5.3, Table 3 and Appendix A: the census funnel (6,633 → 443 → 33), local sparsity, the sparsest design per real field | `code/census_screen.py`, `code/census_assign.py`, `code/design_metrics.py`, `code/design_select.py`, `code/sparsest_per_field.py`, `code/circulant_ids.py` | `out/census/` |
| Section 5.3: all 443 designs are Cayley graphs | `code/cayley_all.py` (all 1,012,112 pairs of group and connection set, `make cayley`), `code/cayley_check.py` (the 12 non-circulant triangle-free designs) | `out/census/cayley_all.json`, `out/census/cayley_check.json` |
| Section 5.4 and the fitting figure of Appendix C: two designs fit 99.6% of the 45,644,261 hardest fields | `code/seat_all.py`, `code/seat_summary.py`, `code/descendants.py`, `code/closure_seat.py`, `code/fig_designs.py` | `out/seat_all/summary.json`, `paper/figures/fig_designs.pdf` |
| Section 5.4: the number of valid draws on one design | `code/deploy.py count` | `out/deploy/count.json` |
| Section 6.1 and Appendix C (Tables of the 748 fields and of the 33): a triangle-free design fits 609 of 642, some Cayley design fits all 642 | `code/symm_vs_tf.py` (`make symm_vs_tf`) | `out/census/symm_vs_tf.json` |
| Section 6.2: 1,000 ceremonies per field, timing, match days for all 443 designs, home and away | `code/deploy.py` (`ceremony`, `schedule`), `code/match_days.py` (`make matchdays`) | `out/deploy/`, `out/census/match_days.json` |
| Section 6.3, Table 4, Figure of Appendix E: the capped draw and the comparison | `code/run_exposure.py`, `code/analyze_exposure.py --tail`, `code/team_effects.py --compare`, `code/checks.py capped_timing`, `code/deploy.py ensemble`, `code/make_figures.py` (`fig_tail`) | `out/analysis/tail.json`, `out/implications/capped_vs_uefa.json`, `out/checks/capped_timing.json`, `out/deploy/ensemble.json` |
| Appendix C: the test, the counts and the exceptions | `code/count_fields.py`, `code/fields_all.py`, `code/rules_profiles.py`, `code/universal.py` | `out/fields/`, `out/fields_all/`, `out/rules_profiles/`, `out/universal/` |
| Every number in the text | `code/paper_numbers.py` | `out/paper_numbers.json` |

## Layout

```
code/core/     fields and profiles, (k,m) counter, rule checker, CP-SAT model, UEFA-style sampler, metrics
code/          one script per experiment (see table above)
data/draws/    the nine league-phase draws (UCL/UEL/UECL 2024/25-2026/27) with results, from the English Wikipedia
               league-phase articles ("20XX-YY UEFA {Champions,Europa,Conference} League league phase")
data/elo/      ClubElo ratings on 2025-08-01
data/coefficients/  UEFA club coefficients matched to the draws (5-year club ranking, kassiesa.net/uefa/data/method5/
               trank2024-2026.html); none for UECL 2024/25
scripts/       data download and the two long cloud jobs
tests/         unit tests (python3 tests/test_core.py)
paper/         LaTeX source, figures and the built PDF
out/           stored outputs of the experiments (those that `make verify`, the tests and the figures read)
web/           the design finder, a static page; web/data/ is written by code/export_web.py
analysis/, vis/  material from the abstract stage (see above)
```

## Notes

- The draw procedure follows Guyon et al. (sequential drawing with a CP-SAT feasibility look-ahead). A faster
  heuristic sampler (`code/core/sampler.py`) serves as a robustness check. The simulator draws a team's opponents
  from a pot as one set and ignores home/away and the match-day schedule (`code/core/uefa.py`).
- UEFA's prohibited clashes (pairs of associations that may not meet) are modelled only in the Conference League
  seating (`uecl.BANNED`, `uecl.py seat`). No draw simulation, Champions/Europa League seating or capped draw models
  them.
- CP-SAT statuses (feasible / infeasible) are reproducible. Individual witnesses can differ between runs and
  machines because the solver is multi-threaded.
- The capped-draw timing (`out/checks/capped_timing.json`) and the ceremony timing (`out/deploy/ceremony.json`) are
  machine-dependent; the files record the machine.
- Three results come from solver runs stopped at a time limit and so depend on the machine: the fewest breaks found for
  C36(1,4,10,17) (28 within 120 s, solver lower bound 16; the Conference League value, 16, is proven optimal) and the
  two lower bounds on the number of valid seatings (`deploy.py count`, 120 s per enumeration). The paper reports them
  as a best value found and as lower bounds.
- Monte Carlo runs are seeded (`--seed`, `--pseed`); the Elo simulations use fixed seeds.
