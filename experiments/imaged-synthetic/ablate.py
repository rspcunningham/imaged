"""Reproduce the physical edge ablation on known zero-rim edges only."""
from target import *
import argparse
A,P,M=build()
DOSE=[0,.1,.5,1.]
x0,y0,x1,y1=WHITE_PATCH
def masks():
    yy,xx=np.mgrid[:G,:G]
    y,x=np.mgrid[:N,:N]*R+1.5
    weight=np.zeros_like(xx,dtype=float)
    query=np.zeros((N,N),bool)
    def ramp(t,lo,hi,fade):
        return np.cos(np.pi*.5*np.clip(np.maximum(lo-t,t-hi)/fade,0,1))**2
    for b in M['squares']:
        if b['kind']!='plain':continue
        for s in (-1,1):
            dx,dy=xx-b['cx'],yy-b['cy']
            px,py=x-b['cx'],y-b['cy']
            for u,v in [(dx,dy),(dy,dx)]:
                w=ramp(s*u-36,0,13,4)*ramp(v,-22,22,10)
                weight=np.maximum(weight,w)
            for u,v in [(px,py),(py,px)]:
                query|=(s*u>=16)&(s*u<76)&(abs(v)<34)
    return weight,query
WEIGHT,QUERY=masks()
def edited(z,d):
    if d==0:return z
    w=np.sqrt(np.mean(abs(z[y0:y1,x0:x1])**2))
    a=abs(z)
    b=a-d*WEIGHT*np.maximum(0,a-w)
    return (z*(b/np.maximum(a,1e-25))).astype(np.complex64)
def forward(args):
    import torch
    from run import project,optics,make_model
    m=make_model(torch.ones(1,97,N,N))
    fw=optics(m.window,0,129)
    with torch.no_grad():
        for arm in args.arms:
            for step in args.steps:
                path=HERE/'fits'/arm/f'{step:04d}.npz'
                if not path.exists():continue
                d=dict(np.load(path))
                for dose in DOSE:
                    out=args.cache/f'{arm}_{step}_{dose}.npy'
                    if out.exists():continue
                    z=edited(d['object'],dose)
                    raw=project(fw,torch.from_numpy(z)[None],torch.from_numpy(d['pupil'])[None])[0].numpy()
                    np.save(out,raw)
def score(args):
    from score import calibrate,amplitude
    from scipy.ndimage import maximum_filter
    import pandas as pd
    data=np.load(HERE/'measurement.npz')
    observed=data['observed'].astype(float)
    meta=json.loads((HERE/'split.json').read_text())
    names=meta['fit']+meta['withhold']
    support=~maximum_filter(QUERY,size=25,mode='constant',cval=True)
    support[::2,:]=False
    support[:,::2]=False
    assert not (support&QUERY).any()
    rows=[]
    for arm in args.arms:
        for step in args.steps:
            if not (args.cache/f'{arm}_{step}_1.0.npy').exists():continue
            d=dict(np.load(HERE/'fits'/arm/f'{step:04}.npz'))
            for dose in DOSE:
                pred=np.load(args.cache/f'{arm}_{step}_{dose}.npy',mmap_mode='r')
                for i,n in enumerate(names):
                    p=pred[i].astype(float).clip(min=0.)
                    y=observed[i]
                    if i<97:gain,off=d['gains'][i],d['offsets'][i]
                    else:gain,off=calibrate(p[support],y[support],True)
                    err=(amplitude(gain*p+off)-amplitude(y))**2
                    true=(amplitude(data['gains'][i]*p[QUERY]+data['offsets'][i])-amplitude(y[QUERY]))**2
                    rows.append(dict(arm=arm,step=step,dose=dose,part='fit' if i<97 else 'test',name=n,ring=int(n[4:6]),
                                 gain=gain,offset=off,query_size=QUERY.sum(),support_size=support.sum(),local=err[QUERY].mean(),
                                 global_fitted=err.mean(),local_true=true.mean()))
    df=pd.DataFrame(rows)
    s=df.groupby(['arm','step','part','dose'])[['local','global_fitted','local_true']].mean()
    change=s.groupby(level=[0,1,2]).transform(lambda x:100*(x/x.iloc[0]-1))
    for arm,step in set(zip(df.arm,df.step)):
        r=s.loc[(arm,step,'fit',0.),'global_fitted']
        ref=np.load(HERE/'fits'/arm/f'{step:04d}.npz')['train']
        assert abs(r/ref-1)<2e-5,(arm,step,r,ref)
    df.to_csv(HERE/'tables'/'edit_per_led.csv',index=False)
    s.join(change.add_suffix('_pct')).to_csv(HERE/'tables'/'edits.csv')
    print(change.xs(('test',1.),level=('part','dose')).round(3))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=HERE/'ablations')
    p.add_argument('--score',action='store_true')
    p.add_argument('--arms',nargs='+',default=['A','B','F'])
    p.add_argument('--steps',nargs='+',type=int,default=[200,1000])
    args=p.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    (score if args.score else forward)(args)
