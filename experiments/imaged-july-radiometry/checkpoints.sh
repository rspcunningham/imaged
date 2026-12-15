#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for n in 0200 0500 1000; do
  for arm in geometry paired; do
    jobs=("geometry0")
    if [[ "$arm" == "paired" ]]; then jobs=("paired0" "paired1" "paired2" "paired3"); fi
    for key in "${jobs[@]}"; do
       until [[ -f fits/$arm/fold${key: -1}/$n.npz ]]; do sleep 6; done
    done
    "${TP:-python}" project.py "${jobs[@]}"
    python led.py
    echo "Finished $arm $n at $(date -u)"
  done
done
