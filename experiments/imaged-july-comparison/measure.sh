#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"${IMAGED_PYTHON:-python}" -u project.py "$@"
python -u assess.py "$@"
python paired.py "$@"
