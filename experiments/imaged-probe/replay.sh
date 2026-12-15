#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TP=${TP:-python}
source ../imaged-quad/env.sh
"$TP" -u fresh.py
"$TP" -u continuous.py
"$TP" -u controls.py
python summary.py
python figures.py
