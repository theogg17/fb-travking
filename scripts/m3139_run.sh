#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ${1:-} == --videos ]]; then
  for stage in m312_fetch m313_fetch m3138_fetch m3139_fetch; do python -m "scripts.$stage"; done
  sha256sum -c docs/m312.sha256 docs/m313.sha256 docs/m3138-extra.sha256 docs/m3139-extra.sha256
  for video in data/test139/F*.mp4; do
    baseline="runs/m3138/M3138_$(basename "$video" .mp4).csv"
    if [[ ! -f "$baseline" ]]; then python -m scripts.m3138_portable "$video" "$baseline"; fi
  done
  awk '/mp4$/ {print $2}' docs/m312.sha256 docs/m313.sha256 docs/m3138-extra.sha256 docs/m3139-extra.sha256 | xargs -P 2 -I@ python -m scripts.m3139_extract @
fi
python -m scripts.m3139
python -m scripts.m3139_score
python -m unittest discover -s tests
if [[ ${1:-} == --videos ]]; then python -m scripts.m3139_view runs/m3139; fi
