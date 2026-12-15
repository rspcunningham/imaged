#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TP="${IMAGED_PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/../imaged-july-factorial/vendor/src:$PWD/../imaged-synthetic:$PWD/../imaged-synthetic/experiment2"
case "${1:---figures}" in
--figures) python figures.py; python summarize.py; python verify.py; exit 0;;
--rerun|--retrain) ;;
*) echo 'Usage  bash reproduce.sh [--figures|--rerun|--retrain]'; exit 2;;
esac
export INVERSE_CACHE="${INVERSE_CACHE:-$(mktemp -d)}"
"$TP" investigate.py
"$TP" samples.py
if [ "$1" = --retrain ]; then
  bash ../imaged-synthetic/experiment2/build.sh
  "$TP" learn.py
  "$TP" refine.py dg
  "$TP" refine.py sa
  "$TP" extra.py 80 81 82 83 84 85 86 87
fi
"$TP" assess.py --final
python summarize.py
python verify.py
python figures.py
