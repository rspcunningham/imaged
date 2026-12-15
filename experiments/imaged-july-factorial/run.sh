#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TP="${IMAGED_PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/vendor/src"
mode="${1:---plots}"
case "$mode" in
    --refit|--reproject|--plots) ;;
    *) echo 'Usage  bash run.sh [--refit|--reproject|--plots]' >&2; exit 2;;
esac
if [ ! -f fits/fold3/Old/1000.npz ]; then echo 'Extract the full ZIP for this operation.' >&2; exit 1; fi
mkdir -p tables logs
if [ "$mode" = --refit ]; then
    python calibrate.py
    bash build.sh
    "$TP" checks.py
    "$TP" derivative.py
    bash batch.sh "0GAS 0B" "0S 0GA" "0GS 0A" "0AS 0G"
    REPEAT=yes bash follow.sh
    "$TP" alignment.py --force
fi
if [ "$mode" != --plots ]; then
    "$TP" project.py --force
    python metrics.py --force
    "$TP" optics.py --force
    python diagnose.py --force
    python summarize.py
    python compare.py
    python position.py
    python straightness.py
    python verify.py
fi
python plots.py
python profiles.py
python explain.py
