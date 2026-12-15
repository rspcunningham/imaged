#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export MPLCONFIGDIR=/tmp/imaged-mpl
export XDG_CACHE_HOME=/tmp/imaged-cache
"$TP" -u checks.py >check.log
"$TP" -u evaluate.py >eval.log 2>&1
"$TP" -u spiral_probe.py >spiral.log 2>&1
python analyze.py >results.log
python figures_local.py
python diagnostics.py
python layouts.py
python viewer.py
if command -v node >/dev/null; then node test_viewer.js; fi
