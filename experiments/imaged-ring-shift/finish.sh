#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/vendor/src
p=${IMAGED_PYTHON:-python}
for pair in '-1 pos-100' '1 pos+100' '0 pos+000' '-0.5 pos-050' '0.5 pos+050'; do
    read -r h tag <<< "$pair"
    if [ "${WAIT_FOR_FITS:-0}" = 1 ]; then
        until [ -s "results/${tag}_known/1000.npz" ] && [ -s "results/${tag}_free/1000.npz" ]; do sleep 4; done
    fi
    "$p" audit.py --h "$h"
    "$p" intervention.py "$h"
done
