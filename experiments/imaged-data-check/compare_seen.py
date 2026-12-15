"""Frozen in-sample versus out-of-sample diagnostics, using the original crop sampler."""
import sys,time,csv,hashlib,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
L=HERE.parent/'imaged-inverse-large'
D=HERE.parent/'imaged-direct'
sys.path[:0]=[str(D),str(HERE.parent/'imaged-inverse-demo')]
from direct import Transformer
from reconstruct import Inverse
from render import render,offset
from diversity import generate,FAMILIES
torch.set_num_threads(1)
steps=[2000,4000,6000,8000,10000]
bg=(offset+.01).sqrt()
def setup():
    global nets
    nets={}
    for step in steps:
        cnn=Inverse().to(memory_format=torch.channels_last)
        tr=Transformer()
        cnn.load_state_dict(torch.load(L/f'large_long_{step}.pt',weights_only=True,map_location='cpu'))
        tr.load_state_dict(torch.load(D/f'direct_{step}.pt',weights_only=True,map_location='cpu'))
        assert all(torch.equal(getattr(cnn,k),getattr(tr,k)) for k in ['mu','scale','center_bg'])
        nets[step]=cnn.eval(),tr.eval()

def errors(m,s,target,cnn=False):
    if cnn: # same training forward as imaged-inverse/learn.py, before any clipping
        base=(s[:,:1].square()-.01-m.center_bg).clamp_min(0).sqrt()
        out=F.interpolate(base,scale_factor=4,mode='nearest')+.12*m.net((s-m.mu)/m.scale)
    else:
        out=m(s)
    return (out[:,0,24:-24,24:-24]-target).square().mean((1,2)).numpy()

@torch.inference_mode()
def check(pair):
    results=[]
    i,j=pair
    draws=crops[i]
    assert i%8==j%8
    n0=sum(r[0]<=2000 for r in draws)
    for idx,split in [(i,'seen'),(j,'fresh')]:
        a,p=generate(idx)
        sha=hashlib.sha256(a.tobytes()+p.tobytes()).hexdigest()
        if idx==i: assert sha==hashes[i]
        else: assert sha not in hashes
        x=torch.from_numpy(a)
        s=((render(x,torch.exp(1j*torch.from_numpy(p)))+.01).sqrt()-bg).half()
        xs=torch.stack([s[:,y:y+28,x0:x0+28] for _,y,x0 in draws]).float()+bg
        xs=xs.contiguous(memory_format=torch.channels_last)
        ys=torch.stack([x[4*(y+6):4*(y+22),4*(x0+6):4*(x0+22)] for _,y,x0 in draws]).half().float()
        for step,(cnn,tr) in nets.items():
            n=len(draws) if step==10000 else n0
            if n==0:continue
            for name,m in [('cnn',cnn),('transformer',tr)]:
                e=np.concatenate([errors(m,xs[t:min(t+10,n)],ys[t:min(t+10,n)],name=='cnn') for t in range(0,n,10)])
                assert np.isfinite(e).all()
                for scope,size in [('early',n0),('all',len(draws))]:
                    if not size or size>n:continue
                    results.append(dict(pair=i,scene=idx,family=FAMILIES[i%8],split=split,method=name,step=step,
                                        scope=scope,n=size,sse=e[:size].astype(float).sum()))
    return results

if __name__=='__main__':
    t=time.perf_counter()
    hashes=[r['sha256'] for r in csv.DictReader((D/'manifest.csv').open())]
    rng=np.random.default_rng(1846)
    crops=[[] for _ in range(2048)]
    for step in range(1,10001):
        for _ in range(10):
            i=rng.integers(2048)
            y,x=rng.integers(117,size=2)
            crops[i].append((step,y,x))
    for file in (D/'direct_counts.csv',L/'large_long_counts.csv'):
        assert np.array_equal(list(map(len,crops)),np.loadtxt(file))
    print('Unique training crops',sum(len(set((y,x) for _,y,x in a)) for a in crops))
    choose=np.random.default_rng(86013)
    pairs=[(int(a*8+k), 880000+8*l+k) for k in range(8) for l,a in enumerate(choose.choice(256,24,replace=False))]
    choose.shuffle(pairs)
    print('Pairs',len(pairs),'training draws',sum(len(crops[i]) for i,_ in pairs))
    print('All first 2k',sum(sum(step<=2000 for step,_,_ in crops[i]) for i,_ in pairs))
    with (HERE/'scene_errors.csv').open('w') as stream,mp.get_context('fork').Pool(4,initializer=setup) as pool:
        for k,rows in enumerate(pool.imap(check,pairs)):
            if k==0:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            if k%16==15 or k<2:
                stream.flush()
                print('Scored',k+1,'pairs',round(time.perf_counter()-t,1))
