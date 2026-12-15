#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export MPLCONFIGDIR=/tmp/imaged-mpl XDG_CACHE_HOME=/tmp/imaged-cache
"$TP" -u evaluate.py >eval.log 2>&1
python -u analyze.py >analysis.log 2>&1
python figures.py >figures.log 2>&1
python viewer.py >viewer.log 2>&1
if command -v node >/dev/null; then node check_viewer.js; fi
bash rotations.sh
python overlap.py >overlap.log
python query_probe.py >query.log
python query_fig.py
"$TP" deletion.py >deletion.log
python deletion_fig.py >>deletion.log
python architecture.py
"$TP" -u signs.py >signs.log
