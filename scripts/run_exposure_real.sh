#!/bin/bash
# Monte Carlo on the six real UCL/UEL fields (Tables 1-2, Sections on typical draws, exposure and the
# capped draw). About 9 hours on 88 cores.   Usage: bash scripts/run_exposure_real.sh <procs>
set -u
P=${1:-8}
cd "$(dirname "$0")/.."
run() { echo "== $*"; python3 code/run_exposure.py --procs $P "$@" 2>&1 | tail -1; }
for f in ucl-24-25 ucl-25-26 ucl-26-27 uel-24-25 uel-25-26 uel-26-27; do
  run --field $f --sampler uefa --draws 20000                 # UEFA's procedure
  run --field $f --sampler heuristic --draws 20000            # robustness check
  run --field $f --sampler uefa --no-triangle --draws 5000    # the capped draw
done
echo ALL DONE
