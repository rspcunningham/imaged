#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for block in 0 1 2 3
do
    echo "Starting 8192 block $block"
    "${TP:-python}" -u large.py "$block" 
done
