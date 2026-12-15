#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python register.py > tables/fit.log
python spectrum.py
python halo.py
python exchange.py
python compare.py
if [[ "${1:-}" == "--reproject" ]]; then
    cache="$(mktemp -d)"
    "${IMAGED_PYTHON:-python}" reproject.py "$cache"
    python score_swaps.py "$cache"
    echo "Reprojected images are in $cache"
fi
python summary.py
python charts.py
