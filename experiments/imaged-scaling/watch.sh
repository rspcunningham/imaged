#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
rows="base cnn"
for x in long:m2048_40000_at40000.pt more:m8192_10000_at10000.pt both:m8192_40000_at40000.pt; do
 k=${x%%:*}
 path=${x#*:}
 while [ ! -s "$path" ]; do sleep 10; done
 sleep 2
 "${TP:-python}" -u infer.py "$k"
 rows="$rows $k"
 python results.py $rows
done
