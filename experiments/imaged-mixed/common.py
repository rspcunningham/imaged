from pathlib import Path
import sys, os, csv, json, hashlib, time
import numpy as np
BASE=Path(__file__).resolve().parent
DIR=BASE/'parent' if (BASE/'parent').is_dir() else BASE.parent/'imaged-direction'
RES=BASE/'results'
RES.mkdir(exist_ok=True)
sys.path.insert(0,str(DIR))
ARMS=('point0','point4','alt0','alt4')
STEPS=2048
SEED=758032
def store_csv(key,rows):
    with (RES/(key+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def batches():
    gen=np.random.default_rng(SEED)
    return np.stack([gen.permutation(STEPS) for _ in range(4)]),gen.integers(0,127,(4,STEPS,2))
