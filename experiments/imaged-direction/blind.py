"""Exact per-batch lower bound for any direction-blind model on the specialized training schedule."""
from pairs import *
import csv
def limits():
    bucket=[]
    for i in range(4096):
        z=pair(i,18)[2][:,24:-24,24:-24].astype('d')
        bucket.append(np.mean(((z[0]-z[1])*.5)**2))
    out=[]
    n=0
    for step in [1,16,48]+list(range(128,2049,128)):
        out.append(dict(step=step,lower_bound=float(np.sqrt(np.mean(bucket[2*n:2*step])))))
        n=step
    with (O/'blind_limit.csv').open('w') as f:
        w=csv.DictWriter(f,['step','lower_bound']);w.writeheader();w.writerows(out)
if __name__=='__main__':limits()
