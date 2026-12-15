"""Same CNN, patch sampling and loss as the original Amplitude Inverse. No chart scoring here."""
from pathlib import Path
import csv,os,sys,time
import torch, numpy as np
from learn import Inverse,seed,fetch
from samples import DATA,ntrain
D=Path(__file__).resolve().parent
def stats(signals,bg):
    # Accumulate residual means and second moments in double precision.
    vals=torch.zeros(97,dtype=torch.float64)
    sq=vals.clone()
    for sample in signals.split(4):
        f=sample.float()
        vals+=f.sum((0,2,3))
        sq+=f.square_().sum((0,2,3))
    n=signals.numel()//97
    return ((vals/n).float()[:,None,None]+bg)[None],((sq-vals.square()/n)/(n-1)).clamp_min(1e-10).sqrt().float()[None,:,None,None]
def train_one(name,steps,signals,targets,bg,av,sd):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    t=time.perf_counter()
    net=Inverse().to(memory_format=torch.channels_last)
    net.mu.copy_(av);net.scale.copy_(sd)
    bs=10;size=28;pad=6
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0001)
    anneal=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=.00012)
    print('training',name,'scenes',len(signals),'steps',steps,flush=True)
    histogram=np.zeros(len(signals),np.int64)
    seen=np.zeros_like(histogram)
    with (D/f'{name}.csv').open('w',buffering=1) as stream:
        log=csv.writer(stream)
        log.writerow(['step','loss_rmse','elapsed','scenes_seen'])
        bucket=[]
        for step in range(1,steps+1):
            xx=[];yy=[]
            for j in range(bs):
                i=rng.integers(len(signals))
                y,x=rng.integers(144-size+1,size=2)
                histogram[i]+=1
                xx.append(signals[i,:,y:y+size,x:x+size])
                yy.append(targets[i,4*(y+pad):4*(y+size-pad),4*(x+pad):4*(x+size-pad)])
            batch=(torch.stack(xx).float()+bg).contiguous(memory_format=torch.channels_last)
            target=torch.stack(yy).float()
            pred=net(batch)[:,0,4*pad:-4*pad,4*pad:-4*pad]
            obj=(pred-target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.15)
            optimizer.step();anneal.step()
            bucket.append(obj.item())
            if step%100==0:
                score=np.mean(bucket)**.5
                assert np.isfinite(score)
                row=[step,score,time.perf_counter()-t,int((histogram>0).sum())]
                log.writerow(row)
                if step%500==0 or step==100:print(name,*row,flush=True)
                bucket=[]
            if step%2000==0 or step==steps:
                fn=D/f'{name}_{step}.pt'
                torch.save(net.state_dict(),fn.with_suffix('.tmp'))
                fn.with_suffix('.tmp').replace(fn)
                np.savetxt(D/f'{name}_counts.csv',histogram,delimiter=',',fmt='%d')
def run(signals,targets,bg):
    torch.set_num_threads(int(os.environ.get('FIT_THREADS','2')))
    av,sd=stats(signals,bg)
    print('stats ready',float(av.mean()),float(sd.mean()),flush=True)
    for name,steps in [('large_short',2000),('large_long',10000)]:
        train_one(name,steps,signals,targets,bg,av,sd)
if __name__=='__main__':
    torch.set_num_threads(int(os.environ.get('CONTROL_THREADS','1')))
    if not (DATA/'079.npz').exists():
        raise RuntimeError('Generate pilot scenes using samples.py before running the extended pilot.')
    samples=[fetch(i) for i in range(ntrain)]
    sig=torch.stack([s for s,a in samples]);x=torch.stack([a for s,a in samples])
    del samples
    av=sig.mean((0,2,3),keepdim=True)
    sd=sig.std((0,2,3),keepdim=True).clamp_min(1.e-5)
    train_one('pilot_long',10000,sig,x,torch.tensor(0.),av,sd)
