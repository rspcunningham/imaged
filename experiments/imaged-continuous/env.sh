export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -z "${TP:-}" ]] && [[ -x /tmp/iil/.venv/bin/python ]]; then TP=/tmp/iil/.venv/bin/python; fi
TP=${TP:-python}
