#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/vendor/src
p=${IMAGED_PYTHON:-python}
for h in -0.5 0.5; do
  "$p" fit.py --fit "$h" >logs/${h}_known.log 2>&1 &
  "$p" fit.py --fit "$h" --free >logs/${h}_free.log 2>&1 &
done
wait
