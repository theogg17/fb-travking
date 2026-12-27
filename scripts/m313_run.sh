#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cache=${1:?Provide a new cache directory}
mkdir -p "$cache" runs/m313
python -m scripts.m312_fetch
python -m scripts.m313_fetch
sha256sum -c docs/m312.sha256 docs/m313.sha256
while read -r hash path; do
  if [[ $path == *.mp4 ]]; then
    m=$(basename "$path" .mp4)
    python -m scripts.m313_native "$m" "$cache"
    python -m scripts.m313_native "$m" "$cache" scaled
  fi
done < docs/m312.sha256
while read -r hash path; do
  if [[ $path == *.mp4 ]]; then
    m=$(basename "$path" .mp4)
    python -m scripts.m313_native "$m" "$cache"
    if [[ ! -f runs/m313/baseline/M311_${m}.csv ]]; then
      python -m scripts.m313_baseline "$m" "$cache/baseline"
    fi
  fi
done < docs/m313.sha256
python -m scripts.m313_model "$cache"
python -m scripts.m313_model "$cache" scaled
python -m scripts.m313_eval "$cache"
python -m scripts.m313_predict "$cache"
python -m scripts.m313_control
python -m scripts.m313_compare
python -m scripts.m313_portable runs/m313/forest.npz --export "$cache"
python -m scripts.m313_view runs/m313
python -m scripts.m313_errors
