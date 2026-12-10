#!/usr/bin/env bash
# Reproduce every experiment, table and figure of the MO-ADE paper.
set -euo pipefail
cd "$(dirname "$0")"
WORKERS=${WORKERS:-2}

echo "== main benchmark (300 instances) with $WORKERS workers"
for ((w=0; w<WORKERS; w++)); do python experiments/run_grid.py "$w" "$WORKERS" & done; wait

echo "== supplementary experiments"
python experiments/run_extra.py families 0 1
python experiments/run_extra.py const 0 1
python experiments/run_extra.py large 0 1
python experiments/locality.py
for N in 200 1000 2000; do python experiments/rob_front.py "$N"; done

echo "== statistics, tables and figures"
python analysis/report.py
python analysis/tables.py > /dev/null
python analysis/extra_tables.py > /dev/null
python analysis/fig_results.py
python analysis/fig_v3.py
echo "done: see results/ and figures/"
