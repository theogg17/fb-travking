#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ${1:-} == --videos ]]; then
  python -m scripts.m314_fetch
  python -m scripts.m315_fetch
  sha256sum -c docs/m314-inputs.sha256 docs/m314-tv-inputs.sha256
  for file in data/m314/*.mp4 data/broadcast/SNMOT-06[01].tar data/m315/*.mp4 data/m315/*.tar; do
    name=$(basename "$file")
    python -m scripts.m315_extract "$file"
    python -m scripts.m315_features "${name%.*}"
  done
  for m in 118576 118577 128057; do
    python -m scripts.m315_extract "data/m314/$m.mp4" 1500
    python -m scripts.m315_features "$m-90"
    for t in 750 2250; do
      dest="runs/m315/native-$m-$t.csv"
      python -m scripts.m315_native "data/m314/$m.mp4" "$t" "$dest.new"
      mv "$dest.new" "$dest"
    done
  done
  python -m scripts.m315_audit
  python -m scripts.m315_model
  python -m scripts.m315_freeze
  sha256sum -c docs/m315-frozen.sha256
  for file in data/m314/1*.mp4 data/m315/*.mp4 data/m315/*.tar; do
    python -m scripts.m315_previous "$file"
  done
  python -m scripts.m315_fetch --labels
  python -m scripts.m315_reference
elif [[ $# -gt 0 ]]; then
  exit 2
fi
sha256sum -c docs/m315-frozen.sha256 docs/m315-previous.sha256
python -m scripts.m315_score
python -m scripts.m315_score --test
python -m scripts.m315_export
if [[ ${1:-} == --videos ]]; then
  python -m scripts.m315_diagnose --extract
  python -m scripts.m315_view runs/m315/M315_Comparacion.mp4
else
  python -m scripts.m315_diagnose
fi
sha256sum -c docs/m315-results.sha256
python -m unittest discover -s tests
