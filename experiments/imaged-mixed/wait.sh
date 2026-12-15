#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
until [[ -f last ]];do sleep 3;done
grep -q '^finished 0 ' bank.log
test -s results/manifest.json
touch done
bash replay.sh
