# Reproduces every result, table and figure in paper/main.tex.
#
#   make test        unit tests (seconds)
#   make light       everything except the two long Monte Carlo / existence runs (~4 h on 8 cores)
#   make heavy       the long runs (~23 h on 88 cores; see scripts/)
#   make fields      the exact counts of valid fields from the stored outputs plus the short runs (see below)
#   make fields-heavy  the cloud runs behind them (B1 on 5 VMs, Phase C on 1 VM); prints the commands, does not run them
#   make all         heavy + light + figures
#   make verify      check that every number quoted in the paper matches the outputs
#   make paper       build paper/main.pdf (rebuilds the file targets it depends on)
#   make paper-only  figures from the stored outputs, then paper/main.pdf (no recomputation of outputs)
#   make cayley matchdays symm_vs_tf   the three short runs added for Sections 5 and 6 (see README)
#
# Targets are files, so finished steps are not recomputed. PROCS sets the number of processes.

PY     ?= python3
PROCS  ?= 8
CEN    := data/census/alltrans36_k=08.gz
C      := out/census

.PHONY: all light heavy test verify paper paper-only figures-only cayley matchdays symm_vs_tf figures checks implications team summaries clean-light uecl web empirical deploy fields fields-heavy

all: heavy light paper verify

light: $(C)/design_select.json $(C)/capacity_cap2.json $(C)/c_invariant.json checks implications team uecl empirical \
	deploy fields summaries cayley matchdays symm_vs_tf figures

# ---------------------------------------------------------------- inputs
$(CEN):
	bash scripts/fetch_census.sh

out/profiles.json:
	$(PY) code/make_profiles.py

# ---------------------------------------------------------------- vertex-transitive census
$(C)/screen.json: $(CEN)
	$(PY) -I code/census_screen.py $(CEN) --procs $(PROCS)

$(C)/assign.json: $(C)/screen.json
	$(PY) code/census_assign.py --procs $(PROCS) --time-limit 60

$(C)/c_invariant.json: $(C)/screen.json
	$(PY) code/census_capacity_invariant.py

$(C)/capacity_cap2.json: $(C)/screen.json out/profiles.json
	$(PY) code/census_profiles.py --ids 658,1003,925,977 --procs $(PROCS)

$(C)/design_metrics.json: $(C)/screen.json
	$(PY) code/design_metrics.py

$(C)/design_select.json: $(C)/design_metrics.json $(C)/assign.json out/profiles.json
	$(PY) code/design_select.py --procs $(PROCS) --placements 4

# ---------------------------------------------------------------- solver checks
CHECKS := model cliques circulants potcount potsplits orbits unseatable cap3 cap3min capped_timing zerosum \
	random_baseline
# long solver checks (hours; run sharded with --part/--nparts and merged with `checks.py merge`)
HEAVY_CHECKS := densek densek_vt forced
checks: $(foreach n,$(CHECKS),out/checks/$(n).json)
out/checks/%.json: $(C)/design_select.json
	$(PY) code/checks.py $* --workers $(PROCS)
# the zero-sum invariants also enumerate the simulated draws of the team-level study (~30 s)
out/checks/zerosum.json: out/implications/team_effects_uefa.json out/implications/team_effects_capped.json
# cap3 seats the sparsest circulant C36(1,4,10,17) and the non-circulant census graph 977 on the three UCL fields
# under the association caps 2 and 3 (~15 s); it reads the graph from the census screen
out/checks/cap3.json: $(C)/screen.json
# cap3min: for the same two graphs and fields, the fewest teams that face three clubs of one association under the
# cap 3 (CP-SAT, proven optimal, ~35 s on 8 workers); it also reads the graph from the census screen
out/checks/cap3min.json: $(C)/screen.json
# random_baseline: 2,000 schedules that obey only the pot rule, each pot and each pair of pots wired at random, and
# their triangles and dense five-team groups, the baseline for UEFA's procedure in Sec. 3.2 (~30 s, one core). It
# reads no inputs, so this explicit rule replaces the pattern rule above.
out/checks/random_baseline.json:
	$(PY) code/checks.py random_baseline


# ---------------------------------------------------------------- Cayley check, match days, templates for realistic fields
# every one of the 443 pot-legal designs is a Cayley graph: all 1,012,112 (group of order 36, connection set) pairs,
# matched to the designs by a canonical form (needs pynauty; seconds on 88 cores, minutes on 8)
cayley: $(C)/cayley_all.json $(C)/cayley_check.json
$(C)/cayley_all.json: $(C)/screen.json web/data/designs-ucl-all.json
	$(PY) code/cayley_all.py --procs $(PROCS)
# the 12 non-circulant triangle-free designs by their automorphism groups (VF2, ~1 min)
$(C)/cayley_check.json: web/data/designs-ucl-all.json
	$(PY) code/cayley_check.py
# every design splits into eight match days (CP-SAT edge colouring, seconds)
matchdays: $(C)/match_days.json
$(C)/match_days.json: web/data/designs-ucl-all.json
	$(PY) code/match_days.py --procs $(PROCS)
# the realistic-set fields that no triangle-free design fits, tried on all designs (~1 h on 8 cores, 5 min on 88)
symm_vs_tf: $(C)/symm_vs_tf.json
$(C)/symm_vs_tf.json: $(C)/design_select.json out/checks/unseatable.json
	$(PY) code/symm_vs_tf.py --procs $(PROCS) --time-limit 120
web/data/designs-ucl-all.json: $(C)/screen.json
	$(PY) code/export_web.py

# ---------------------------------------------------------------- implications (Elo simulation)
implications: out/implications/mechanism.json out/implications/g2.json out/implications/g2_sensitivity.json \
	out/implications/cases.json out/implications/observed_rates.json out/implications/g2_observed.json \
	out/implications/g2_boot.json
out/implications/mechanism.json:
	$(PY) code/implications.py mechanism --sims 20000
out/implications/g2.json:
	$(PY) code/implications.py g2 --sims 10000
# 95% bootstrap intervals of g2's two member-matched reductions, resampling seasons and controls together; it replays
# g2's seasons and controls and checks its point estimates against g2.json (~10 s)
out/implications/g2_boot.json: out/implications/g2.json
	$(PY) code/implications.py g2_boot --sims 10000
# the reduction of g2 under draw rates 0.15-0.30 and home advantages 50-100 (~2 min)
out/implications/g2_sensitivity.json:
	$(PY) code/implications.py sensitivity --sims 20000
out/implications/cases.json:
	$(PY) code/implications.py cases
# observed draw rate and home advantage of the completed league phases; model (c)'s draw rate (seconds)
out/implications/observed_rates.json:
	$(PY) code/implications.py observed
# the reduction of g2 at the observed pooled draw rate and home advantage of observed_rates.json (~15 s)
out/implications/g2_observed.json: out/implications/observed_rates.json
	$(PY) code/implications.py observed_g2 --sims 20000

# ---------------------------------------------------------------- team-level study (model (c))
# the team-level study of Sec. 3.4 (heuristic draws, ~18 min on 1 core; also writes team_effects.npz); the binned
# curves of Figure 4 (seconds); the lottery under the capped draw and its uncapped control (UEFA's procedure, ~9
# and ~4 min on 8 processes); the per-team change of the mean top-24 probability under the cap (seconds); the
# matches among a team's opponents against its schedule strength, in the Sec. 3.4 run and its UEFA-procedure
# control (seconds); the pot composition of the dense five-team groups in the same two runs (~70 s)
team: out/implications/team_effects.json out/implications/team_curves.json out/implications/team_effects_capped.json \
	out/implications/team_effects_uefa.json out/implications/capped_vs_uefa.json out/implications/opp_matches.json \
	out/implications/pot_mix.json
out/implications/team_effects.json:
	$(PY) code/team_effects.py --draws 4000 --seasons 4000
out/implications/team_curves.json: out/implications/team_effects.json
	$(PY) code/team_effects.py --curves
out/implications/team_effects_capped.json:
	$(PY) code/team_effects.py --sampler uefa --no-triangle --draws 1000 --seasons 4000 --procs $(PROCS)
out/implications/team_effects_uefa.json:
	$(PY) code/team_effects.py --sampler uefa --draws 1000 --seasons 4000 --procs $(PROCS)
out/implications/capped_vs_uefa.json: out/implications/team_effects_capped.json out/implications/team_effects_uefa.json
	$(PY) code/team_effects.py --compare
out/implications/opp_matches.json: out/implications/team_effects.json out/implications/team_effects_uefa.json
	$(PY) code/team_effects.py --opponents
# reads the draws stored in team_effects.npz and team_effects_uefa.npz, which the recipes of the two .json targets
# write (the .npz files have no rule of their own, so the .json files stand for them)
out/implications/pot_mix.json: out/implications/team_effects.json out/implications/team_effects_uefa.json
	$(PY) code/team_effects.py --potmix

# ---------------------------------------------------------------- long runs
heavy: out/exposure/uel-26-27-uefa-cap2-trifree-s0.npz out/grid/existence.json $(foreach n,$(HEAVY_CHECKS),out/checks/$(n).json)
out/exposure/uel-26-27-uefa-cap2-trifree-s0.npz:
	bash scripts/run_exposure_real.sh $(PROCS)
out/grid/existence.json: out/profiles.json
	bash scripts/run_grid_and_profiles.sh $(PROCS)

# ---------------------------------------------------------------- summaries, figures, paper
summaries: out/analysis/exposure_summary.json out/analysis/real_draws.json out/analysis/tail.json
out/analysis/exposure_summary.json: out/grid/existence.json
	$(PY) code/analyze_exposure.py
# Figure tail (Sec. 6.4): the densest five-team group per draw and the profile of all five-team groups, 2025/26 UCL
# field, UEFA's procedure and the capped draw, summarised from the per-draw arrays of out/exposure (seconds)
out/analysis/tail.json: out/exposure/uel-26-27-uefa-cap2-trifree-s0.npz
	$(PY) code/analyze_exposure.py --tail
out/analysis/real_draws.json:
	$(PY) code/real_draws.py

# fig_cap3 (Sec. 6.3) reads the ceremony's counts and the proven minima of checks.py cap3min; fig_tail (Sec. 6.4)
# reads out/analysis/tail.json (summaries) and the ceremony; fig_group (Sec. 4.2) reads g2 and g2_boot (implications)
# (fig_tradeoff, which also reads $(C)/design_select.json and out/checks/unseatable.json, is no longer in the paper and
# not drawn by default: `python3 code/make_figures.py tradeoff`)
figures: summaries implications out/implications/team_curves.json out/deploy/ceremony.json out/checks/cap3min.json
	$(PY) code/make_figures.py
	$(PY) code/fig_designs.py
	$(PY) code/fig_designs4.py

# the same figures from the stored outputs, without checking whether any output is out of date
figures-only:
	$(PY) code/make_figures.py
	$(PY) code/fig_designs.py
	$(PY) code/fig_designs4.py

paper-only: figures-only
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

verify:
	$(PY) code/paper_numbers.py

paper: figures
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

test:
	$(PY) tests/test_core.py

# ---------------------------------------------------------------- Conference League (6 pots of 6, one opponent per pot)
# Sec. 3.7 and Table 7, and the Conference League rows of Table 1. design: no circulant on Z36 with residue pots, and
# the Cayley designs on Z18 x Z2 with coset pots (isomorphism classes and their local sparsity); seat: the two real
# fields on the chosen design under (R1)-(R3) with cap 2 and UEFA's prohibited clashes (uecl.BANNED); draws: 500 draws
# per field under UEFA's procedure and the capped draw, with where the real draw sits (it reads real_draws.json);
# groups: Cayley designs with one opponent per pot, pots the cosets of a normal subgroup of order 6, on all 14 groups of
# order 36 (the existence criterion, checked by exhaustive search; isomorphism classes and their D5; ~7 min on 8
# processes; it checks its Z18 x Z2 case against design.json).
uecl: out/uecl/design.json out/uecl/seat.json out/uecl/draws.json out/uecl/groups.json
out/uecl/design.json:
	$(PY) code/uecl.py design
out/uecl/seat.json: out/uecl/design.json
	$(PY) code/uecl.py seat
out/uecl/draws.json: out/analysis/real_draws.json
	$(PY) code/uecl.py draws --draws 500 --procs $(PROCS)
out/uecl/groups.json: out/uecl/design.json
	$(PY) code/uecl.py groups --procs $(PROCS)

# ---------------------------------------------------------------- the real draws in detail (code/empirical.py)
# Table 1 and Sec. 3.1: four- and five-team groups with at least m internal matches in every real draw (counts; it
# checks N_{5,7} against real_draws.json) and the densest five- and six-team groups with their missing pairs (named);
# Sec. 3.3: the final ranks of the densest groups of the completed seasons (outcomes) and the 2026/27 six-team groups at
# the maximum, with the opponents of the three weakest members of the balanced ones, Table 3 (predictions). About 30 s
# in all, one core.
empirical: out/empirical/counts.json out/empirical/named.json out/empirical/outcomes.json \
	out/empirical/predictions.json
out/empirical/counts.json: out/analysis/real_draws.json
	$(PY) code/empirical.py counts
out/empirical/named.json:
	$(PY) code/empirical.py named
out/empirical/outcomes.json:
	$(PY) code/empirical.py outcomes
out/empirical/predictions.json:
	$(PY) code/empirical.py predictions

# ---------------------------------------------------------------- deploying the fixed design (code/deploy.py, Sec. 3.8)
# schedule: match days of C36(1,4,10,17) and of the Conference League design, the natural home/away orientation, pot
# balance and the fewest breaks (~3 min on 8 CP-SAT workers; the fewest-breaks solves stop at their 120 s limit or
# earlier, so the best value found for C36(1,4,10,17) depends on the machine). ceremony: 1,000 ball-by-ball draws per
# Champions and Europa League field (~2.5 min on 8 processes; also writes ceremony_edges.npz). count: lower bounds on
# the number of valid seatings (~12 min, one core: six enumerations stopped at 120 s, so the bounds depend on the
# machine). ensemble: the design draw against UEFA's procedure on the 2025/26 UCL field, 2,000 seasons of model (c)
# per draw (~6 min, one core); it reads the ceremony's match lists and the UEFA-procedure draws of the team-level study
# (team_effects_uefa.npz, written with team_effects_uefa.json).
deploy: out/deploy/schedule.json out/deploy/ceremony.json out/deploy/count.json out/deploy/ensemble.json
out/deploy/schedule.json:
	$(PY) code/deploy.py schedule --workers 8 --time-limit 120
out/deploy/ceremony.json:
	$(PY) code/deploy.py ceremony --draws 1000 --procs $(PROCS)
out/deploy/count.json:
	$(PY) code/deploy.py count --time-limit 120
out/deploy/ensemble.json: out/deploy/ceremony.json out/implications/team_effects_uefa.json
	$(PY) code/deploy.py ensemble --seasons 2000

# ---------------------------------------------------------------- exact counts of valid fields (Sec. 3.2, Appendix "Valid fields")
# code/count_fields.py: the 2025/26 profile 6 5 4^2 3 2^3 1^8 (Appendix C of the paper). cores (every core orbit, the
# free relaxation, ~25 min on 8 processes, out/fields/cores.log), residual (the remaining tables, exact type model,
# minutes), summary (the counts, with a Burnside cross-check, seconds), validate (the type model against the
# club-level CP-SAT model on 10,000 random tables, ~2 min).
# code/rules_profiles.py: the rules-only universe, the 4,011 partitions of 36 with parts at most 7, each decided
# (minutes; run, then merge).
# code/fields_all.py: every profile (Appendix C of the paper). counts, maximal, certify (B1) and the merges are
# the sharded long runs of `make fields-heavy`; `lp` (the LP relaxation of the 350 invalid tables, seconds) and
# `example` (the worked example of the appendix and its splits, seconds) read their outputs.
# code/universal.py: the 33 drawable realistic fields that no triangle-free design seats, tried on all 443 pot-legal
# designs (14,619 CP-SAT seatings, 60 s limit each; not timed, minutes on 8 processes). Its result is no longer quoted
# in the paper (the realistic set was cut); the output stays in out/universal/.
fields: out/fields/count.json out/fields/validate.json out/rules_profiles/summary.json out/fields_all/lp_invalid.json \
	out/fields_all/example.json out/universal/hard.json
out/fields/count.json:
	$(PY) code/count_fields.py cores --procs $(PROCS)
	$(PY) code/count_fields.py residual --procs $(PROCS)
	$(PY) code/count_fields.py summary
out/fields/validate.json: out/fields/count.json
	$(PY) code/count_fields.py validate --tables 10000 --procs $(PROCS)
out/rules_profiles/summary.json:
	$(PY) code/rules_profiles.py run --procs $(PROCS)
	$(PY) code/rules_profiles.py merge
# these two read out/fields_all/invalid.json and b1/nonvalid.json, which come from `make fields-heavy`
out/fields_all/lp_invalid.json: out/fields_all/invalid.json
	$(PY) code/fields_all.py lp
out/fields_all/example.json: out/fields_all/b1/nonvalid.json
	$(PY) code/fields_all.py example
out/universal/hard.json: out/checks/unseatable.json
	$(PY) code/universal.py hard --procs $(PROCS)

# The long runs were done on gcloud (c3-highcpu-88 spot VMs, 88 processes each), sharded:
#   counts  (Phase A, exact counts of every profile)   2 shards, seconds each
#   maximal (Phase B0, the 45,644,261 maximal tables)   one VM, 37 s
#   certify (Phase B1, every maximal table)             5 VMs, about an hour each (55-58 min)
#   decide  (Phase C, the 601,406 candidates)           1 VM, about 3 minutes (172 s)
# The commands are those below, run with --procs 88 on the VMs; the part files are copied back and merged locally.
# On one machine the same commands run, only much more slowly (B1 is about 4.7 VM-hours of 88 cores).
fields-heavy:
	@echo 'Phase A:  for i in 0 1; do python3 code/fields_all.py counts --part $$i --nparts 2 --procs 88; done; python3 code/fields_all.py merge --what counts'
	@echo 'Phase B0: python3 code/fields_all.py maximal --procs 88; python3 code/fields_all.py merge --what maximal'
	@echo 'Phase B1 (one part per VM): for i in 0 1 2 3 4; do python3 code/fields_all.py certify --out out/fields_all/b1 --shards out/fields_all/b1/shards.json --part $$i --nparts 5 --procs 88; done'
	@echo '          python3 code/fields_all.py merge --what certify --out out/fields_all/b1    (writes b1/certify.json)'
	@echo 'Phase C:  python3 code/fields_all.py candidates; python3 code/fields_all.py decide --part 0 --nparts 1 --procs 88'
	@echo '          python3 code/fields_all.py merge --what invalid                             (writes invalid.json)'
	@echo 'The stored outputs are in out/fields_all/ (the raw B1 shards are not in the repository; see README).'

# ---------------------------------------------------------------- web design finder (static page in web/)
web: out/census/screen.json out/census/design_metrics.json out/checks/circulants.json out/uecl/groups.json
	$(PY) code/export_web.py
