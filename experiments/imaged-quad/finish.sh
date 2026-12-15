#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
"$TP" -u evaluate.py --only-chart >chart.log 2>&1
python -u quadstats.py all >report.log 2>&1
python -u quadplots.py >figures.log 2>&1
