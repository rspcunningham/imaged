#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"${TP:-python}" width.py
"${TP:-python}" -u independent.py
python results.py
python curve.py
python figures.py
python evolution.py
python viewer.py
node test_viewer.js
