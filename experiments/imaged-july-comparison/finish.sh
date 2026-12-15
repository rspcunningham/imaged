#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
bash measure.sh --complete
python check.py --complete
python figures.py
python figures.py --step 200 --out cache/early --fold0
cp cache/early/factorial.png early.png
python spatial.py
python spectrum.py
