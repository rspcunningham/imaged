from pathlib import Path
import sys,hashlib,csv
import numpy as np
D=Path(__file__).resolve().parent
P=D.parent
S=P/'imaged-inverse-large'
sys.path.insert(0,str(S))
from diversity import generate,FAMILIES
with open(S/'manifest.csv') as f:m=list(csv.DictReader(f))
assert len(m)==len(set(row['sha256'] for row in m))==2048
assert all(int(r['index'])==j and r['family']==FAMILIES[j%8] for j,r in enumerate(m))
for i in range(8):
    a,p=generate(i)
    assert hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()==m[i]['sha256']
print('The eight examples shown match the manifest.')
for file in [S/'large_long_10000.pt',P/'imaged-inverse-demo/large_long_10000.pt']:
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='02c6c6b4af0d0904d9bdebc303b01b19e1d21d420456f2d1b02d4996d33db460'
rng=np.random.default_rng(1846)
idx=np.zeros(len(m),dtype=np.int64)
for i in range(100000):
    idx[rng.integers(len(m))]+=1
    rng.integers(117,size=2)
assert np.array_equal(idx,np.loadtxt(S/'large_long_counts.csv',dtype=int))
for i,family in enumerate(FAMILIES):print(family,idx[i::8].sum())
print('Checks passed')
