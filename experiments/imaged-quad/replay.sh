#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
"$TP" -u evaluate.py --only-pairs >pairs.log 2>&1
python -u quadstats.py primary >primary.log 2>&1
"$TP" -u transfer.py >transfer.log 2>&1
"$TP" -u intervene.py >intervene.log 2>&1
"$TP" -u sweep.py >sweep.log 2>&1
python -u quadstats.py directions >angles.log 2>&1
"$TP" -u evaluate.py --only-chart >chart.log 2>&1
python -u quadstats.py all >report.log 2>&1
python -u quadplots.py >figures.log 2>&1
"$TP" -u stages.py >stages.log 2>&1
python -u diagnostic.py
python -u response.py
