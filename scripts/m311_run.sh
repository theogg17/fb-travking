#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-full}" in
 full) steps="paths patches evidence residual select export" ;;
 cached) steps="select export" ;;
 *) echo 'Expected full or cached' >&2; exit 2 ;;
esac
for m in 118578 128058 132831 117092 117093 132877 128057 118577; do
  for step in $steps; do
    python -m "scripts.m311_$step" "$m"
  done
done
python -m scripts.m311_report
python -m scripts.m311_audit
python -m scripts.m311_view runs/m311
