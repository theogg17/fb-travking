#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c docs/m314-review.sha256 docs/m314-frozen.sha256
if [[ ${1:-} == --videos ]]; then
  python -m scripts.m314_fetch
  sha256sum -c docs/m314-inputs.sha256 docs/m314-tv-inputs.sha256
  awk '/(mp4|tar)$/ {print $2}' docs/m314-inputs.sha256 docs/m314-tv-inputs.sha256 | xargs -P 2 -I@ python -m scripts.m314_run @
fi
python -m scripts.m314_score
python -m scripts.m314_audit
python -m scripts.m314_broadcast
python -m unittest discover -s tests
if [[ ${1:-} == --videos ]]; then python -m scripts.m314_view runs/m314/M314_Comparacion.mp4; fi
