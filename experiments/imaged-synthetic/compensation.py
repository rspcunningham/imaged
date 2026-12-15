"""Test the contribution of a false bright rim to predictions, with true gains."""
import argparse,csv
from ablate import *
def forward(cache):
    import torch
    from run import make_model,optics,project,load_data
    data=load_data(HERE/'measurement.npz')
    z0=torch.from_numpy(A)*torch.exp(1j*torch.from_numpy(P))
    m=make_model(torch.ones(1,97,N,N))
    fw=optics(m.window)
    pupil=data['pupil'][None]
    with torch.no_grad():
        for n in (200,1000):
            z=np.load(HERE/'fits'/'A'/f'{n:04}.npz')['object']
            delta=z-edited(z,1.)
            addon=z0+torch.from_numpy(delta)
            assert addon.abs().max()<1.
            y=project(fw,addon[None],pupil)[0].numpy()
            np.save(cache/f'added_{n}.npy',y)
def score(cache):
    from score import amplitude,calibrate
    from scipy.ndimage import maximum_filter
    import pandas as pd
    data=np.load(HERE/'measurement.npz')
    y=data['observed'][97:].astype(float)
    b=data['offsets'][97:,None,None].astype(float)
    records=[]
    support=~maximum_filter(QUERY,size=25,mode='constant',cval=True)
    support[::2,:]=False
    support[:,::2]=False
    for step in [200,1000]:
        for arm in ['A','B','F']:
            d=dict(np.load(HERE/'fits'/arm/f'{step:04}.npz'))
            z=d['object']
            white=(abs(z[y0:y1,x0:x1])**2).mean()
            pupil_norm=(abs(d['pupil'])**2).sum()/(abs(data['pupil'])**2).sum()
            scale=WHITE**2/white/pupil_norm
            phases=[('true',1),('white_and_pupil',scale),('fit_on_support',None)]
            raw=[np.load(cache/f'{arm}_{step}_{dose}.npy')[97:].astype(float).clip(min=0.) for dose in [1.,0]]
            for name,s in phases:
                if s is None:
                    g,off=np.array([calibrate(x[support],a[support],True) for x,a in zip(raw[1],y,strict=True)]).T
                    g,off=g[:,None,None],off[:,None,None]
                else:g,off=s,b
                stripped,whole=[amplitude(x[:,QUERY]*g.reshape(-1,1)+off.reshape(-1,1))-amplitude(y[:,QUERY])
                                  if isinstance(g,np.ndarray) else amplitude(x[:,QUERY]*g+off.reshape(-1,1))-amplitude(y[:,QUERY])
                                  for x in raw]
                change=whole-stripped
                cosine=np.vdot(stripped,change)/(np.linalg.norm(stripped)*np.linalg.norm(change))
                mse=lambda v:np.mean(v**2)
                rec=dict(arm=arm,step=step,calibration=name,global_scale=scale,with_rim=mse(whole),removed=mse(stripped),
                       factor=mse(stripped)/mse(whole),cosine=cosine,norm_ratio=np.linalg.norm(change)/np.linalg.norm(stripped),
                       worse_count=(np.mean(whole**2,axis=1)<np.mean(stripped**2,axis=1)).sum())
                if arm=='A' and name=='true':
                    added=np.load(cache/f'added_{step}.npy').astype(float)
                    rec['added_to_truth']=mse(amplitude(added[:,QUERY]+b.reshape(-1,1))-amplitude(y[:,QUERY]))
                records.append(rec)
    df=pd.DataFrame(records)
    df.to_csv(HERE/'tables'/'compensation.csv',index=False)
    print(df.round(8).to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--cache',type=Path,default=HERE/'ablations')
    a.add_argument('--score',action='store_true')
    cfg=a.parse_args()
    (score if cfg.score else forward)(cfg.cache)
