#!/bin/bash
set -eu
cd "$(dirname "$0")"
until [[ -s fit/counts.csv ]];do sleep 3;done
touch done
sleep 2
bash final.sh
