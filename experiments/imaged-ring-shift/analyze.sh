#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=${PYTHON:-python}
pool=${POOL:-cache}
for tag in pos-100 pos+100 pos+000 pos-050 pos+050; do
    if [ "${WAIT_FOR_FITS:-0}" = 1 ]; then
        until [ -s "results/${tag}_known/1000.npz" ] && [ -s "results/${tag}_free/1000.npz" ]; do sleep 4; done
    fi
    "$p" readouts.py --tag "$tag" --directory "$pool/$tag"
    "$p" -c "from repairs import run;run('$pool/$tag/hybrids.csv',False,['$tag'])"
done
"$p" - "$pool" <<'PY'
from pathlib import Path
import sys,csv
pool=Path(sys.argv[1])
for filename in sorted((pool/'pos+000').glob('*.csv')):
    output=[]
    for tag in ['pos-100','pos-050','pos+000','pos+050','pos+100']:
        with (pool/tag/filename.name).open() as f:
            output.extend(csv.DictReader(f))
    with (Path('tables')/filename.name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
PY
