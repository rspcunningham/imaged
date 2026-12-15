#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${TP:-python}" infer.py base long more both cnn
"${TP:-python}" trajectory.py
"${TP:-python}" width.py
"${TP:-python}" independent.py
python results.py
python curve.py
python figures.py
python evolution.py
python viewer.py
if command -v node >/dev/null; then node test_viewer.js; fi
