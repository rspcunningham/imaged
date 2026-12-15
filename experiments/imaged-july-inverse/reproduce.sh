#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
TP=${IMAGED_PYTHON:-python}
PY=${ANALYSIS_PYTHON:-python}
case ${1:---check} in
    --refit|--check|--plot) ;;
    *) echo "Options are --refit, --check or --plot"; exit 1 ;;
esac
if [[ ${1:-} != --plot ]]; then
   "$TP" apply_net.py
   "$TP" floor_check.py
   if [[ ${1:-} == --refit ]]; then
       bash ../imaged-july-comparison/build.sh
       for m in network_gd original original_gd network_adam; do
          "$TP" -u compare_fit.py "$m" >"$m.log"
       done
   fi
   "$TP" simulate.py
   "$PY" held_scores.py
   "$PY" quantify.py
   "$PY" bounds.py
   "$PY" verify.py
fi
"$PY" figures.py
"$PY" profile_plots.py
