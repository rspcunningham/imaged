#!/bin/bash
set -eu
cd "$(dirname "$0")"
TP=${IMAGED_PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
"$TP" -u train.py iter 3072 4 2 >iter.log 2>&1 & a=$!
"$TP" -u train.py cold 3072 4 1 >cold.log 2>&1 & b=$!
wait "$a"
wait "$b"
