#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
"$TP" -u rotated.py >rotations.log 2>&1
python rotation_scores.py >>rotations.log 2>&1
python rotation_fig.py >>rotations.log 2>&1
