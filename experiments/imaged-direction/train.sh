#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export MPLCONFIGDIR=/tmp/imaged-mpl XDG_CACHE_HOME=/tmp/imaged-cache
for flag in go last done active; do
    if [[ -e "$flag" ]]; then
        echo "Found an existing run marker ($flag). Use a fresh replay copy." >&2
        exit 1
    fi
done
mkdir -p results
echo '10000 4 20 4 fit' >go
"$TP" -u bank.py >bank.log 2>&1 &
pid=$!
until [[ -f last ]];do
    if ! kill -0 "$pid" 2>/dev/null; then exit 1; fi
    sleep 2
done
touch done
wait "$pid"
grep -q '^finished 0 ' bank.log
test -s results/fit/counts.csv
"$TP" -u challenge.py tune point alt >tune.log
bash replay.sh
