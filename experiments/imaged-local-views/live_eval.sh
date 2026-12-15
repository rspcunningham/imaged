#!/bin/bash
set -eu
cd "$(dirname "$0")"
until [[ -e last ]];do sleep 2;done
touch done
sleep 2
test -s fit/counts.csv
bash replay.sh
