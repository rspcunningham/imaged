"""Same size supervised readout before and after pooling. CPU, fixed budgets."""
from extract import OUT,check
import torch,os,math,time,csv,gzip,json,itertools
import torch.nn as nn
import numpy as np
import multiprocessing as mp
import torch.nn.functional as F
STEPS=2048
SEEDS=(101,202,303)
ARMS=('standard','white','square','second','cross')
def moments(t):
    # A fixed subset of positions in training images estimates centred moments.
    x=t[:,::3,::3,:].reshape(-1,t.shape[-1]).double()
    mean=x.mean(0)
    x=x-mean
    sd=x.square().mean(0).sqrt().clamp_min(1e-8)
    x/=sd
    val,U=torch.linalg.eigh(x.T@x/len(x))
    # A small floor avoids blowing up numerical noise.
    white=(U*val.clamp_min(1e-6).rsqrt())@U.T
    return mean.float(),sd.float(),white.float(),val.cpu().numpy()
def raw(data,key,first=None):
    z=data['pool'].flatten(0,1)
    if key=='square':
        m,s=first[:2]
        return ((z-m)/s).square()
    return data[key].flatten(0,1)
def prep(data,arm,params):
    def code(key,white):
        z=raw(data,key,params['pool'])
        m,s,w,_=params[key]
        scaled=(z-m)/s
        return scaled@w if white else scaled
    u=code('pool',arm!='standard')
    v=code(arm,True) if arm in ('second','cross','square') else torch.zeros_like(u)
    return torch.cat((u,v),dim=-1)
class Readout(nn.Module):
    # Four unpadded layers see exactly the same 9x9 raw grid footprint as Q.
    def __init__(self):
        super().__init__()
        self.lift=nn.Linear(128,32)
        self.layers=nn.ModuleList([nn.Conv2d(32,32,3) for _ in range(4)])
        self.out=nn.Conv2d(32,16,1)
    def forward(self,x,base):
        v=self.lift(x).permute(0,3,1,2)
        for layer in self.layers:
            v=F.silu(layer(v))+.6*v[:,:,1:-1,1:-1]
        return F.pixel_shuffle(self.out(v),4).squeeze(1)*.2+base[:,None,None]
def stats(p,y,h):
    def avg(x):return x.mean((-1,-2))
    v=(p[:,0]-p[:,1])*.5
    u=(y[:,0]-y[:,1])*.5
    e=avg((p-y)**2)
    swap=avg((p-y.flip(1))**2)
    return dict(energy=avg(u*u),projection=avg(v*u),error=avg((v-u)**2),output=avg(v*v),
        mse=e.mean(1),correct=.5+.5*(swap-e).sign().mean(1),positive=.5+.5*avg(u*v).sign(),
        aligned=avg((p-(y-h))*h).mean(1),fine_energy=avg(h*h).mean(1))
def evaluate(data,test,out,name,seed,example=False):
    p=out.view_as(data['target']).clamp(0,1).double()
    t=data['target'].double()
    h=data['fine'].double()
    m=stats(p,t,h)
    with gzip.open(OUT/f'{name}_{seed}.csv.gz','wt') as f:
        w=csv.writer(f)
        w.writerow(['arm','init','id','angle','disk',*m.keys()])
        for (idx,angle,disk),v in zip(test,zip(*[x.tolist() for x in m.values()])):
            w.writerow([name,seed,idx,angle,int(disk),*[f'{n:.9g}' for n in v]])
    if example:
        ix=[i for i,(id,deg,disk) in enumerate(test) if id in [100000,510000] and not disk and deg in [0,45]]
        examples={'pred':p[ix].float().numpy()}
        if name=='frozen':
            examples.update(truth=t[ix].float().numpy(),index=np.asarray([test[i] for i in ix]))
        np.savez_compressed(OUT/f'{name}_examples.npz',**examples)
    results={}
    for a in [0,45,40,50,22.5]:
        idx=[i for i,(s,deg,disk) in enumerate(test) if s>=510000 and deg==a and not disk]
        g={k:v[idx].mean().item() for k,v in m.items()}
        results[a]=[round(q*100,2) for q in (g['correct'],g['projection']/g['energy'],1-g['error']/g['energy'])]
    print('RESULT',name,seed,results,flush=True)

def fitting(arm):
    torch.set_num_threads(1)
    t0=time.monotonic()
    z=prep(tr,arm,params)
    ztest=prep(te,arm,params)
    t=tr['target'].flatten(0,1)
    base=tr['base'].flatten()
    testbase=te['base'].flatten()
    assert torch.isfinite(z).all()
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Readout().to(memory_format=torch.channels_last)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001,foreach=True)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=.0001)
        with (OUT/f'{arm}_{seed}_train.csv').open('w') as f:
            wr=csv.writer(f)
            wr.writerow(['step','mse','diff_mse','params'])
            np_arms=sum(p.numel() for p in model.parameters())
            xy=torch.arange(2)[None,:]
            for step in range(STEPS):
                idx=(order[seed][step,:,None]*2+xy).flatten()
                p=model(z[idx],base[idx])
                e=p-t[idx]
                # Both individual errors and the paired error, as in Q. An
                # example passes through the decoder without access to its twin.
                mse=e.square().mean()
                diff=(e[::2]-e[1::2]).square().mean()
                obj=mse+diff
                opt.zero_grad(set_to_none=True)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),.3)
                opt.step()
                sch.step()
                if step==0 or (step+1)%128==0:
                    assert torch.isfinite(obj)
                    wr.writerow([step+1,mse.item(),diff.item(),np_arms])
                    f.flush()
                if step==0 or (step+1)%512==0:
                    print('step',arm,seed,step+1,round(diff.item(),6),round(time.monotonic()-t0,1),flush=True)
        model.eval()
        with torch.no_grad():
            p=torch.cat([model(a,b) for a,b in zip(ztest.split(32),testbase.split(32))])
            evaluate(te,test,p,arm,seed,seed==SEEDS[0])
        if seed==SEEDS[0]:torch.save(model.state_dict(),OUT/f'{arm}.pt')
    print('finished',arm,round(time.monotonic()-t0,1),flush=True)

def experiment(train_data,test_data,train_samples,test_samples):
    global tr,te,train,test,params,order
    tr,te,train,test=train_data,test_data,train_samples,test_samples
    assert not set(x[0] for x in train)&set(x[0] for x in test)
    evaluate(te,test,te['pred'],'frozen',0,True)
    params={}
    for key in ['pool','second','cross','square']:
        params[key]=moments(raw(tr,key,params.get('pool')))
        print('covariance',key,params[key][-1][[0,-1]],flush=True)
    np.savez_compressed(OUT/'train_transform.npz',**{k+'_'+str(i):np.asarray(q) for k,v in params.items() for i,q in enumerate(v[:3])})
    order={seed:torch.tensor(np.concatenate([np.random.default_rng(seed+5000*epoch).permutation(len(train)) for epoch in range(4)]).reshape(STEPS,8)) for seed in SEEDS}
    ctx=mp.get_context('fork')
    jobs=[ctx.Process(target=fitting,args=(arm,)) for arm in ARMS]
    for j in jobs:j.start()
    for j in jobs:j.join()
    assert all(j.exitcode==0 for j in jobs)
    check()
