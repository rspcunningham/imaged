#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/vendor/src"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p logs fits
pids=()
for jobs in "$@"; do
  read -ra cases <<< "$jobs"
  "$TP" -u solve.py "${cases[@]}" >"logs/${cases[0]}.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
