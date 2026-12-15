#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
"${TP:-python}" -u compare.py
python study.py
python figures.py
python controls.py
python learning.py
python viewer.py
if command -v node > /dev/null; then node test_viewer.js; fi
