#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
for flag in active go done last; do
    if [[ -e "$flag" ]]; then
        echo "Found a run marker ($flag). Start training from a fresh copy of the replay package." >&2
        exit 1
    fi
done
bash build.sh
"$TP" -u checks.py >check.log 2>&1
echo '10000 4 20 4 fit' >go
"$TP" -u bank.py >bank.log 2>&1 &
pid=$!
while [[ ! -e last ]];do if ! kill -0 "$pid" 2>/dev/null; then exit 1; fi; sleep 2; done
touch done
wait "$pid"
grep -q '^finished 0 ' bank.log
test -s fit/counts.csv
bash replay.sh
