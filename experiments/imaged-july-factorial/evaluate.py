"""Score saved model snapshots with a fixed common scale and disjoint masks."""
from pathlib import Path
import argparse, csv, json, time
import numpy as np

from score import mask_codes, calibrate, amplitude
HERE=Path(__file__).resolve().parent
TEMPLATE=json.loads((HERE/'mtf_template.json').read_text())
CODES=mask_codes()
VALID=CODES>=0
PHASES=[(CODES==j, (CODES!=j)&VALID) for j in range(4)]
assert all(s.sum()==7744 and q.sum()==23232 for s,q in PHASES)

def view_score(p,y):
    target=amplitude(y)
    mse=[]; null=[]; params={}
    for j,(s,q) in enumerate(PHASES):
        g,b=calibrate(p[s],y[s],True)
        params[f'g{j}']=g
        params[f'b{j}']=b
        residual=amplitude(p[q]*g+b)-target[q]
        mse.append(float(np.mean(residual**2)))
        params[f'loss{j}']=mse[-1]
        const=max(target[s].mean(),.1)
        null.append(np.mean((const-target[q])**2))
    err=float(np.mean(mse))
    base=float(np.mean(null))
    return dict(mse=err,flat=base,relative=err/base,**params)

