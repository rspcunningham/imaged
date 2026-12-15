"""Six-way training design. Inputs to the generator never include the test chart."""
from pathlib import Path
import numpy as np, os, sys, csv, hashlib, time, json
ROOT=Path(__file__).resolve().parent
RES=ROOT/'results';RES.mkdir(exist_ok=True)
# The replay finds a local copy of the direction experiment when supplied.
BASE=ROOT.parent
DIR=ROOT/'parent' if (ROOT/'parent').is_dir() else BASE/'imaged-direction'
sys.path.insert(0,str(DIR))
ARMS='ABCDEF'
N=1024
REPS=24
B=4
STEPS=N*REPS//B
SIDE=18
SEED=481903
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def table(name,rows):
    with (RES/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def illumination(k,az,r):
    # Keep a central measurement in all conditions and retain the same angular draws in B and C.
    new=k.copy()
    new[1:]=r[:,None]*np.stack([np.cos(az),np.sin(az)],axis=-1)
    return new
def layouts(k,seed):
    g=np.random.default_rng(seed+97012)
    az=g.uniform(-np.pi,np.pi,96)
    rad=np.linalg.norm(k,axis=1)[1:]
    return np.stack([k,illumination(k,az,rad),illumination(k,az,rad.max()*np.sqrt(g.random(96)))])
def enrich(a,p,i):
    """Local randomly oriented fine shapes on the same original image and phase."""
    g=np.random.default_rng(796301+i)
    u=g.uniform
    a=a.copy()
    fill=np.zeros_like(a,dtype=bool)
    # A mixture of free fine lines, interrupted groups of 2 or 4-8 stripes, dots,
    # curved wires and crossing segments. No chart geometry or labelled triplets.
    for n in range(g.integers(85,131)):
        cx,cy=g.integers(6,570,2)
        theta=u(0,np.pi);c,s=np.float32(np.cos(theta)),np.float32(np.sin(theta))
        length=u(15,55);width=u(1.1,5.2)
        kind=g.choice(5,p=[.42,.17,.15,.13,.13])
        rad=78
        x0,y0=max(0,cx-rad),max(0,cy-rad)
        sl=np.s_[y0:cy+rad+1,x0:cx+rad+1]
        patch=a[sl]
        y,x=np.ogrid[y0-cy:y0-cy+patch.shape[0],x0-cx:x0-cx+patch.shape[1]]
        y=y.astype('f');x=x.astype('f')
        v=c*x+s*y;w=-s*x+c*y
        if kind==0:
            count=int(g.choice([2,4,5,6,7,8]))
            pitch=np.exp(u(np.log(8),np.log(24)))
            # Random duty cycle, length, slight curvature and displaced strokes
            n0=np.clip(np.rint(v/pitch+(count-1)/2),0,count-1)
            centre=(n0-(count-1)/2)*pitch
            if g.random()<.32:centre+=u(.5,3.)*np.sin(w*u(.03,.13)+u(-3,3))
            mask=(abs(v-centre)<pitch*u(.14,.33))&(abs(w)<length)
        elif kind==1:mask=(abs(v)<width)&(abs(w)<length)
        elif kind==2:
            mask=np.zeros_like(v,'?')
            for j in range(int(g.integers(3,13))):
                mask|=(v-u(-29,29))**2+(w-u(-29,29))**2<u(1.7,7.5)**2
        elif kind==3:mask=(abs(v-u(2,13)*np.sin(w*u(.03,.13)+u(-3,3)))<width)&(abs(w)<length)
        else:mask=((abs(v)<width)&(abs(w)<length))|((abs(w)<u(1.1,4.5))&(abs(v)<length*.69))
        val=np.float32(u(.38,.72) if (np.median(patch[::6,::6])<.2) ^ (g.random()<.16) else (1.e-6 if g.random()<.78 else u(.02,.26)))
        fill[sl][mask]=True
        patch[mask]=val
    return a,p,fill
def schedule():
    g=np.random.default_rng(481904)
    loc=g.integers(145-SIDE,size=(N,REPS,2))
    ids=np.stack([g.permutation(N) for _ in range(REPS)]).reshape(STEPS,B)
    return ids,loc
