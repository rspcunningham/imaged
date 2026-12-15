#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python results.py
"${TP:-python}" -u validation.py
"${TP:-python}" -u independent.py
python verification.py
python figures.py
python comparison.py
python neighborhoods.py
python tokens.py
"${TP:-python}" position_read.py
python position_plot.py
python overview_figure.py
python orientations.py
python dependence.py
python controls.py
python viewer.py
if command -v node >/dev/null; then node test_viewer.js; fi
