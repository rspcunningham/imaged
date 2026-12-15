from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
SIX=HERE/'support' if (HERE/'support').exists() else HERE.parent/'imaged-six'
sys.path.insert(0,str(SIX))
import design
from design import sha,layouts,enrich,DIR,BASE
import numpy as np, hashlib,time,os,csv,json
OUT=HERE/'results'; OUT.mkdir(exist_ok=True)
INITIAL=SIX/'results/F.pt'
assert sha(INITIAL)=='ae09b48a305da8d613609c968ed39b0f4313f8cf96585136131f3e2af2303ffb'
STEPS=2048
def write(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
ALL='FOPLRTUV'
TAGS=dict(zip(ALL,['Initial F','Scenes only','Fixed','Fixed + Δ','Rotated','Rotated + Δ','Disk pairs','Disk pairs + Δ']))
