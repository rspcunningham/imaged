#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/vendor/src"
worker(){
    local queue="$1"
    local i
    for i in $queue; do
        if [ "${REPEAT:-no}" = yes ] || [ ! -f "fits/fold${i:0:1}/${i:1}/done" ]; then
            "$TP" -u solve.py "$i" >"logs/$i.log" 2>&1
        fi
    done
}
pids=()
for queue in '1GAS 1B 2GS 2A 3S 3GA' '1S 1GA 2AS 2G 3GAS 3B' '1GS 1A 2GAS 2B 3AS 3G' '1AS 1G 2S 2GA 3GS 3A'; do
    worker "$queue" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
