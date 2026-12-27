#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
m=${1:?match}
case "$m" in 118578|128058|132831) ;; *) exit 2;; esac
sha256sum -c docs/m310.sha256
for stage in m35_baseline m35_extract m35_model m36_features m36_model m36_track m37_sky m37_people m37_net m37_track export37 m38_small m38_paths m38_track m39_appearance m39_review m39_export; do
  echo "$m $stage $SECONDS"
  if [[ $stage == export37 ]]; then
    python -c "from scripts.m37_track import export; export('$m','motion')"
  else
    python -m "scripts.$stage" "$m"
  fi
done
