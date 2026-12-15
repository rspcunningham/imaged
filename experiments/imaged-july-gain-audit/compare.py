"""Diagnostic feasible reallocations of the same gain product, with backgrounds reoptimized."""
from pathlib import Path
import numpy as np, pandas as pd,sys
from scipy.optimize import brentq
D=Path(__file__).resolve().parent
def bg(x,v,g):
    base=.01+x*g
    def slope(b):
        return 1-(v/np.sqrt(base+b)).mean()
    b=0 if slope(0)>=0 else brentq(slope,0,1+np.max(v)**2,xtol=1e-14)
    return b,((np.sqrt(base+b)-v)**2).mean()
def gm(g):
    return np.exp(np.log(g).mean())
def checks(f,k,dat):
    with np.load(dat/f'{k}_paired_1000.npz') as d:
        x=d['u'][:18].astype(float)
        v=np.sqrt(np.maximum(d['y'][:18].astype(float)+.01,0))
        assert list(f.led)==[m[4:-4] for m in d['names'][:18]]
    saved=f.gain_saved.values
    opt=f.gain_opt.values
    target=gm(saved)
    r=target/gm(opt)
    small=np.argmin(saved)
    j=f.led.iloc[small]
    assert sum(saved<0.01)==1
    for i in range(-2,len(opt)):
        if i==-2:
            g=saved.copy()
            tag='saved'
        elif i==-1:
            g=opt*r
            tag='uniform'
        else:
            g=opt.copy()
            g[i]*=r**len(opt)
            tag=f.led.iloc[i]
        assert abs(gm(g)/target-1)<1e-10
        b,l=np.array([bg(xx,vv,gg) for xx,vv,gg in zip(x,v,g)]).T
        assert min(l-f.loss_opt)>-1e-12
        base=f.loss_opt.sum()
        yield dict(fold=k,original_led=j,allocation=tag,target=target,unconstrained_mean=gm(opt),
            restored_gain=opt[small],original_gain=saved[small],trial_gain=g[small],
            trial_min=g.min(),trial_mean_loss=l.mean(),excess_vs_free_ring_pct=(l.sum()/base-1)*100,
            change_vs_saved_ring_pct=(l.sum()/f.loss_saved.sum()-1)*100,change_vs_saved_view_pct=(l[small]/f.loss_saved.iloc[small]-1)*100)
s=pd.read_csv(D/'gain_profile.csv').query('arm=="paired" and training and step==1000')
df=pd.DataFrame([row for k,f in s.groupby('fold') for row in checks(f,k,Path(sys.argv[1]))])
df.to_csv(D/'allocations.csv',index=False)
for k,q in df.groupby('fold'):
    print(q[q.allocation.isin(['saved','uniform',q.original_led.iloc[0],q.loc[q.trial_mean_loss.idxmin(),'allocation']])].to_string(index=False))
