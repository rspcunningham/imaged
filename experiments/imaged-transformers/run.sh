#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
TP=${IMAGED_PYTHON:-python}
PY=${ANALYSIS_PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} == --train ]]; then
  bash build.sh
  "$TP" bank.py >bank.log
  "$TP" patchgrad.py
  "$TP" check_physics.py
  IMAGED_PYTHON="$TP" bash train_both.sh
fi
if [[ ${1:-} != --plot ]]; then
  "$TP" -u infer.py | tee infer.log
fi
"$PY" scores.py
"$PY" figures.py
