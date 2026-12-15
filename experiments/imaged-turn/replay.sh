#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
"$TP" -u evaluate.py --only-pairs >pairs.log 2>&1
python -u turn_stats.py --primary >primary.log 2>&1
if [[ -e sweep_running ]];then
  until [[ -f results/sweep.csv ]];do sleep 1;done
else
  "$TP" -u sweep.py >sweep.log 2>&1
fi
"$TP" -u transfer.py >transfer.log 2>&1
python -u turn_stats.py >fresh.log 2>&1
"$TP" -u evaluate.py --only-chart >chart.log 2>&1
python -u turn_stats.py --all >summary.log 2>&1
python signs_summary.py >signs.log 2>&1
python control.py >control.log 2>&1
python angle_plot.py >angles.log 2>&1
python plots_turn.py >plots.log 2>&1
python viewer.py >viewer.log 2>&1
if command -v node >/dev/null;then node viewer-test.js;fi
