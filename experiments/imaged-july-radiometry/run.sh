#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JULY="$PWD/../imaged-july-comparison"
export PYTHONPATH="$JULY:$JULY/vendor/src${PYTHONPATH:+:$PYTHONPATH}"
export TP="${IMAGED_PYTHON:-python}"
if [[ "${1:-}" == "--refit" ]]; then
  bash "$JULY/build.sh"
  python geometry.py
  python cal.py
  python paired.py
  python fieldcheck.py
  python rigid.py
  for k in 0 1 2 3; do "$TP" fit_gain.py paired "$k"; done
  "$TP" fit_gain.py geometry 0
  "$TP" fit_gain.py rigid 0
fi
if [[ "${1:-}" == "--refit" || "${1:-}" == "--reproject" ]]; then
  "$TP" project.py SN0 SN1 SN2 SN3 geometry0 paired0 paired1 paired2 paired3 rigid0
  python led.py
  python detail.py
  python measure.py
  python validation.py
fi
if [[ "${1:-}" == "--refit" || "${1:-}" == "--reproject" ]]; then python ceiling.py; fi
python summarize.py
python check_gains.py
python plots.py
python calibration_plot.py
