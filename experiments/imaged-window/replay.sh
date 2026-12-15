#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash build.sh
"${TP:-python}" -u checks.py
"${TP:-python}" -u infer.py base wide slide both pixel cnn
bash finish.sh
