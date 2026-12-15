#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export MPLCONFIGDIR=/tmp/imaged-mpl XDG_CACHE_HOME=/tmp/imaged-cache
until [[ -f last ]];do sleep 2;done
touch done
grep -q '^finished 0 ' bank.log
test -f results/fit/counts.csv
"$TP" -u challenge.py frozen point local alt >frozen.log 2>&1
"$TP" -u charts.py >charts.log 2>&1
python charts_plot.py >chart_plot.log 2>&1
"$TP" -u challenge.py tune point alt >tune.log 2>&1
"$TP" -u challenge.py trained point alt >trained.log 2>&1
python report.py >report.log 2>&1
