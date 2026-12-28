#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/m3138
for stage in m312_fetch m313_fetch m3138_fetch; do python -m "scripts.$stage"; done
sha256sum -c docs/m312.sha256 docs/m313.sha256 docs/m3138-extra.sha256 docs/m313-predictions.sha256
for stage in regions slow; do
  awk '/mp4$/ {print $2}' docs/m312.sha256 docs/m313.sha256 | sed 's|.*/||;s/\.mp4$//' | xargs -P 3 -I@ python -m "scripts.m3138_$stage" @
done
python -m scripts.m3138_fit
python -m scripts.m3138_report
for video in data/fresh/F*.mp4; do
  m=$(basename "$video" .mp4)
  if [[ ! -f "runs/m3138/base-$m.csv" ]]; then
    python -m scripts.m313_portable runs/m313/forest.npz --video "$video" --out "runs/m3138/base-$m.csv"
  fi
done
python -m scripts.m3138_fresh
python -m scripts.m3138_score
python -m scripts.m3138_view runs/m3138
