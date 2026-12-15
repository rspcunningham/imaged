#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
"$TP" smoke.py >smoke.log 2>&1
touch go
"$TP" -u bank.py >bank.log 2>&1 &
pid=$!
until grep -q '^exit ' bank.log;do if ! kill -0 "$pid" 2>/dev/null;then exit 1;fi;sleep 3;done
if ! grep -q '^exit 0 ' bank.log;then touch done;exit 1;fi
wait "$pid"
bash replay.sh
