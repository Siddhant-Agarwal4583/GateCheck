#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=a_star_research/src
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q a_star_research/tests
for script in gatecheck sequence_gatebench real_fault_pilot cross_framework_check analyze_gatebench analyze_extended; do
  echo "Running $script"
  python "a_star_research/src/$script.py"
done
