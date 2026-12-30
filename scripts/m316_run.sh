#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/m316
case "${1:-}" in
  --videos)
    mkdir -p data/m314
    for m in 118576 118577 128057; do
      video="data/m314/$m.mp4"
      if [[ ! -e "$video" ]]; then
        curl --retry 3 -fsSL "https://huggingface.co/datasets/trackbench/soccertrack_v2/resolve/main/videos/$m.mp4" -o "$video.part"
        mv "$video.part" "$video"
      fi
    done
    sha256sum -c docs/m316-inputs.sha256
    for t in 750 2250 3750 4875; do
      for m in 118576 118577 128057; do
        if (( t >= 3750 )); then
          output="runs/m316/base-$m-$t.csv"
          tmp=$(mktemp -d)
          python -m scripts.m315_predict "data/m314/$m.mp4" "$tmp/base.csv" --start "$t"
          mv "$tmp/base.csv" "$output"
          rmdir "$tmp"
        fi
        python -m scripts.m316_extract "$m" "$t"
        python -m scripts.m316_track "$m" "$t"
      done
    done ;;
  --cached)
    sha256sum -c docs/m316-cache.sha256
    for t in 750 2250 3750 4875; do
      for m in 118576 118577 128057; do
        python -m scripts.m316_track "$m" "$t"
      done
    done ;;
  "") ;;
  *) exit 2 ;;
esac
tail -n +4 docs/m316-inputs.sha256 | sha256sum -c -
sha256sum -c docs/m316-predictions.sha256
python -m scripts.m316_score
sha256sum -c docs/m316-validation.sha256
python -m unittest discover -s tests
if [[ ${1:-} == --videos ]]; then
  python -m scripts.m316_review
  python -m scripts.m316_review --test
  python -m scripts.m316_view runs/m316/M316_Comparacion.mp4
fi
