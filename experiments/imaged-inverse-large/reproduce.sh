#!/bin/bash
# Use a fresh extraction if rerunning. All scripts write results next to the source files.
set -eu
cd "$(dirname "$0")"
TP=${IMAGED_PYTHON:-python}
PY=${ANALYSIS_PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../imaged-inverse:$PWD/../imaged-july-factorial/vendor/src:$PWD/../imaged-synthetic:$PWD/../imaged-synthetic/experiment2"
case ${1:---replay} in
  --train)
    export INVERSE_CACHE="${INVERSE_CACHE:-$(mktemp -d)}"
    "$TP" ../imaged-inverse/samples.py
    "$TP" train_large.py
    "$TP" build.py
    "$TP" subset.py
    ;;
  --replay|--refine|--figures) ;;
  *) echo 'Use --replay, --figures, --refine, or --train' >&2; exit 1 ;;
esac
if [[ ${1:-} != --figures ]]; then
    "$TP" bench.py truth original smooth pilot pilotgd subset2 large2 pilot10 large10
    if [[ ${1:-} == --train || ${1:-} == --refine ]]; then
        bash ../imaged-synthetic/experiment2/build.sh
        "$TP" hybrid.py pilot10 large10
    else
        "$TP" bench.py pilot10gd large10gd
    fi
    "$TP" placement.py pilot subset2 large2 pilot10 large10
    "$TP" bench.py test
    "$TP" test_regions.py
fi
"$PY" rim_profiles.py
"$PY" field_check.py
"$PY" summarize.py
"$PY" plots.py
