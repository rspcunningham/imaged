#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export MPLCONFIGDIR=/tmp/imaged-mpl XDG_CACHE_HOME=/tmp/imaged-cache
mkdir -p results
"$TP" -u verify.py > checks.log
"$TP" -u pairs.py > pairs.log
"$TP" -u challenge.py check > oracle.log
python validate_pairs.py >validate_pairs.log
python blind.py
"$TP" -u readout.py >readout.log
python paper.py
"$TP" -u challenge.py frozen point local alt >frozen.log
"$TP" -u charts.py >charts.log
python charts_plot.py >chart_plot.log
python plot_trade.py
"$TP" -u challenge.py trained point alt >trained.log
python report.py >report.log
"$TP" -u transfer.py >transfer.log
python post.py >post.log
python explorer.py
python export_data.py >export.log
if command -v node >/dev/null; then node check_explorer.js; fi
