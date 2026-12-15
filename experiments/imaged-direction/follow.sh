#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export MPLCONFIGDIR=/tmp/imaged-mpl XDG_CACHE_HOME=/tmp/imaged-cache
until [[ -s results/Training.png ]];do sleep 3;done
"$TP" -u transfer.py >transfer.log 2>&1
python post.py >post.log 2>&1
