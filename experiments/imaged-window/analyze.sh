#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
seen=""
for k in base cnn pixel slide wide both; do
    while [ ! -s "$k/weights.pt" ] && [ "$k" != "cnn" ]; do sleep 6; done
    if [ ! -s "$k/frozen.json" ]; then
        echo "Evaluating $k"
        "${TP:-python}" -u infer.py "$k" > "$k-infer.log" 2>&1
    fi
    seen="$seen $k"
    python results.py $seen
done
