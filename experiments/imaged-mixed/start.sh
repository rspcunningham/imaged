#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export MPLCONFIGDIR=/tmp/imaged-mpl XDG_CACHE_HOME=/tmp/imaged-cache
for flag in done active last go;do
 if [[ -e "$flag" ]];then echo 'Use a fresh copy to rerun training.' >&2;exit 1;fi
done
"$TP" -u train.py >smoke.log 2>&1
"$TP" -u preflight.py >preflight.log 2>&1
echo 2048 >go
"$TP" -u bank.py >bank.log 2>&1 &
pid=$!
until [[ -e last ]];do if ! kill -0 "$pid" 2>/dev/null;then exit 1;fi;sleep 2;done
touch done
wait "$pid"
grep -q '^finished 0 ' bank.log
bash replay.sh
