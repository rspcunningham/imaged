#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD/vendor/src
p=${IMAGED_PYTHON:-python}
mkdir -p tables logs results data
sh build.sh
"$p" fit.py --gen 0 -1 1 -0.5 0.5
for h in -1 1; do
  "$p" fit.py --fit "$h" >logs/${h}_known.log 2>&1 &
  "$p" fit.py --fit "$h" --free >logs/${h}_free.log 2>&1 &
done
wait
for h in 0; do
  "$p" fit.py --fit "$h" >logs/${h}_known.log 2>&1 &
  "$p" fit.py --fit "$h" --free >logs/${h}_free.log 2>&1 &
done
wait
