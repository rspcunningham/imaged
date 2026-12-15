#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export MPLCONFIGDIR=/tmp/imaged-mpl XDG_CACHE_HOME=/tmp/imaged-cache
"$TP" -u evaluate.py >eval.log 2>&1
python analyze.py >measure.log 2>&1
python figures.py
python diagnostics.py
python viewer.py
if command -v node >/dev/null; then node test_viewer.js; fi
