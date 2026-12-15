"""July replay changing only starting phase. Coefficients from disjoint BF windows."""
from pathlib import Path
import os,sys,json,argparse,time,csv
import torch,numpy as np
HOME=Path(__file__).resolve().parent
J=HOME.parent/'imaged-july-comparison'
sys.path[:0]=[str(J),str(J/'vendor'/'src')]
import model
from fit import metrics
def run(sign,k=0):
    suffix='' if k==0 else f'_fold{k}'
    tag='plus' if sign==1 else 'minus'
    base=HOME/'states'/(tag+suffix)
    base.mkdir(parents=True,exist_ok=True)
    a=json.loads((HOME/'tables'/f'phase{suffix}.json').read_text())
    m,opt,y,kx,ky=model.prepare(k,'SN')
    x=(np.arange(896)-447.5)/896
    t=sign*2*np.pi*(a['target'][0]*x[None,:]+a['target'][1]*x[:,None]+.5*a['quadratic']*(x[None,:]**2+x[:,None]**2))
    with torch.no_grad():m.object.phase.copy_(torch.from_numpy(t)[None].float())
    model.ROOT=HOME
    eng=model.Engine(m.forward_model,y[None,:97])
    start=time.monotonic()
    with (base/'trace.csv').open('w',buffering=1) as f:
        for n in range(201):
            opt.zero_grad(set_to_none=True)
            vals=model.fields(m,False)
            loss,grad=eng(vals)
            if n<200:torch.autograd.backward(vals,grad)
            z,p,g,b=map(model.array,vals)
            assert np.isfinite(loss)
            record=dict(tag=tag,step=n,objective=loss,**metrics(z[0],g))
            if n==0:wr=csv.DictWriter(f,fieldnames=list(record));wr.writeheader()
            wr.writerow(record)
            if n in [0,50,100,200]:
                np.savez(base/f'{n:04}.npz',object=z[0],pupil=p[0],gains=g,offsets=b,cutoff=model.array(m.pupil.pupil_cutoff_cyc_per_px),train_loss=loss)
            if n%25==0 or n==1:print(tag,n,loss,record['halo'],time.monotonic()-start,flush=True)
            if n<200:opt.step()
if __name__=='__main__':run(*map(int,sys.argv[1:]))
