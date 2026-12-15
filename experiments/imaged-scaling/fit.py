"""Original sampler, AdamW schedule and loss with a new, standalone transformer."""
from pathlib import Path
import csv,os,sys,time
import torch, numpy as np
from direct import Transformer as Inverse
seed=1846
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
from direct import Transformer
BASE=D.parent/'imaged-direct'
def schedule(n):
    rng=np.random.default_rng(seed)
    z=np.empty((40000,10,3),np.int32)
    for r in z.reshape(-1,3):
        r[0]=rng.integers(n)
        r[1:]=rng.integers(117,size=2)
    if n==2048:
        assert np.array_equal(np.bincount(z[:10000,:,0].ravel()),np.loadtxt(BASE/'direct_counts.csv'))
    return z

class Train:
    def __init__(self,n,steps,mu,scale,draws):
        self.n=n
        self.name=f'm{n}_{steps}'
        self.steps=steps
        torch.manual_seed(seed)
        self.net=Transformer()
        self.net.mu.copy_(mu)
        self.net.scale.copy_(scale)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0018,weight_decay=.0001)
        self.lr=torch.optim.lr_scheduler.CosineAnnealingLR(self.opt,T_max=steps,eta_min=.00012)
        self.t=0;self.elapsed=0;self.bucket=[]
        self.histogram=np.zeros(n,np.int32)
        self.draws=draws
        self.logpath=D/(self.name+'.csv')
        self.resume=D/(self.name+'_state.pt')
        if self.resume.exists():
            a=torch.load(self.resume,weights_only=True)
            self.net.load_state_dict(a['model'])
            self.opt.load_state_dict(a['opt']);self.lr.load_state_dict(a['lr'])
            self.t=a['step'];self.elapsed=a['elapsed']
            self.histogram=np.bincount(draws[:self.t,:,0].ravel(),minlength=n)
            assert torch.equal(self.net.mu,mu) and torch.equal(self.net.scale,scale)
            self.logpath.write_text(''.join(self.logpath.read_text().splitlines(True)[:self.t//100+1]))
        else:
            self.logpath.write_text('step,loss_rmse,elapsed,scenes_seen\n')
        self.start=time.monotonic()-self.elapsed
        self.logfile=self.logpath.open('a',buffering=1)
        self.log=csv.writer(self.logfile)
        print('training',self.name,'from step',self.t,flush=True)
    def step(self,x,y):
        self.opt.zero_grad(set_to_none=True)
        pred=self.net(x)[:,0,24:-24,24:-24]
        loss=(pred-y).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),.15)
        self.opt.step();self.lr.step()
        self.t+=1
        self.bucket.append(loss.item())
        if self.t%100==0:
            self.histogram+=np.bincount(self.draws[self.t-100:self.t,:,0].ravel(),minlength=self.n)
            score=np.mean(self.bucket)**.5
            assert np.isfinite(score)
            self.bucket=[]
            time_spent=time.monotonic()-self.start
            row=[self.t,score,time_spent,int((self.histogram>0).sum())]
            self.log.writerow(row)
            if self.t%1000==0 or self.t==100:print(self.name,*row,flush=True)
            if self.t%1000==0:
                a=dict(step=self.t,model=self.net.state_dict(),opt=self.opt.state_dict(),lr=self.lr.state_dict(),elapsed=time_spent)
                tmp=self.resume.with_suffix('.tmp')
                torch.save(a,tmp);tmp.replace(self.resume)
                if self.t%5000==0:
                    fn=D/f'{self.name}_at{self.t}.pt'
                    torch.save(self.net.state_dict(),tmp);tmp.replace(fn)
                    np.savetxt(D/f'{self.name}_counts.csv',self.histogram,fmt='%d')
def small_run(signals,targets,bg):
    torch.set_num_threads(3)
    mu,scale=stats(signals,bg)
    old=torch.load(BASE/'direct_10000.pt',map_location='cpu',weights_only=True)
    assert torch.equal(mu,old['mu']) and torch.equal(scale,old['scale'])
    draws=schedule(2048)
    tr=Train(2048,40000,mu,scale,draws)
    for batch in draws[tr.t:]:
        xx=[];yy=[]
        for i,y,x in batch.tolist():
            xx.append(signals[i,:,y:y+28,x:x+28])
            yy.append(targets[i,4*y+24:4*y+88,4*x+24:4*x+88])
        views=(torch.stack(xx).float()+bg).contiguous(memory_format=torch.channels_last)
        tr.step(views,torch.stack(yy).float())
