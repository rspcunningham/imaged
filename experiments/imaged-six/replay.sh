#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
"$TP" -u tests.py --only-pairs >pairs.log 2>&1
python -u analysis.py --pairs >pairs-summary.log 2>&1
"$TP" -u tests.py --only-chart >chart.log 2>&1
python -u analysis.py >analysis.log 2>&1
python figures.py >figures.log 2>&1
python scene.py >>figures.log 2>&1
python overview.py >>figures.log 2>&1
python grid.py >>figures.log 2>&1
python pairplot.py >>figures.log 2>&1
python curves.py >>figures.log 2>&1
python viewer.py >viewer.log 2>&1
if command -v node >/dev/null;then node viewer-test.js;fi
