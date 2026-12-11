#!/usr/bin/env bash
# Reproduce every experiment, figure and table.
#   ./run_all.sh            full grids (about 2-3 h on 2 cores; scales with --jobs)
#   ./run_all.sh --quick    smoke test (a few minutes)
# Extra arguments are passed to every script (e.g. --jobs 8).
set -euo pipefail
cd "$(dirname "$0")/scripts"
ARGS="$*"
for NET in insurance survey; do
  echo "=== $NET ==="
  python3 s00_select_hypotheses.py --network $NET
  python3 s01_typeI.py             --network $NET $ARGS   # E1, E2
  python3 s02_power.py             --network $NET $ARGS   # E3
  python3 s03_variants.py          --network $NET $ARGS   # E4, E5, E8
  python3 s04_nsweep_theory.py     --network $NET $ARGS   # E6
  python3 s05_pc_structure.py      --network $NET $ARGS   # E7
done
python3 s06_figures.py $ARGS
python3 s07_tables.py $ARGS
echo "All done. Results in results/, figures in figs/, LaTeX tables in tables/."
