#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
for flag in last active done go;do
 if [[ -e "$flag" ]];then echo "For a new fit, start with a fresh extracted copy." >&2;exit 1;fi
done
"$TP" train.py >smoke.log 2>&1
"$TP" preflight.py >preflight.log 2>&1
echo train >go
"$TP" -u generate_six.py >bank.log 2>&1 &
pid=$!
until test -e last;do if ! kill -0 "$pid" 2>/dev/null;then exit 1;fi;sleep 4;done
touch done
wait "$pid"
grep -q '^finished train 0 ' bank.log
"$TP" validation.py >validation.log 2>&1
bash replay.sh
