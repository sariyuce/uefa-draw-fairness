#!/bin/bash
# The 187 admissible association profiles: existence grid (7 pot placements each) and Monte Carlo
# under UEFA's procedure (2 random placements each, 2,000 draws). About 14 hours on 88 cores.
# Usage: bash scripts/run_grid_and_profiles.sh <procs>
set -u
P=${1:-8}
cd "$(dirname "$0")/.."
mkdir -p out/logs
python3 code/run_grid.py --procs $P --time-limit 300 --random 5 > out/logs/grid.log 2>&1
echo "grid done"
python3 - <<'PY' > out/logs/profile_list.txt
import json
for pr in json.load(open("out/profiles.json")):
    print(",".join(f"{a}x{b}" for a, b in pr))
PY
for seed in 0 1; do
  while read prof; do
    python3 code/run_exposure.py --procs $P --profile $prof --placement random --pseed $seed \
        --sampler uefa --draws 2000 2>&1 | tail -1
  done < out/logs/profile_list.txt
done
echo ALL DONE
