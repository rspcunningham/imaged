"""Does the new intensity texture track which individual angles were used in training?

Frequency axes are unoriented for a real image. Centering, units and masks match
the July white-patch experiment. No tuning of frequency by apparent maxima.
"""
from pathlib import Path
import json,numpy as np,pandas as pd
R=Path(__file__).resolve().parent
J=R.parent/'imaged-july-comparison'
PATCHES={'white':np.s_[648:832,416:596],'left':np.s_[648:832,134:314]}
N=896
def get_image(k,arm,step):
    with np.load(J/'results'/f'fold{k}'/arm/f'{step:04}.npz') as p:z=p['object'].astype(complex)
    im=abs(z)**2
    return im/im[PATCHES['white']].mean()
def project(v,kx,ky):
    # Same deplaning, taper and per-mode power norm as in the previous study.
    h,w=v.shape
    x=np.arange(w)-(w-1)/2;y=np.arange(h)-(h-1)/2
    v=v-v.mean()
    v-=x*((v.mean(0)@x)/(x@x))
    v-=y[:,None]*((v.mean(1)@y)/(y@y))
    win=np.hanning(h)[:,None]*np.hanning(w)[None,:]
    u=np.exp(-2j*np.pi/N*np.outer(kx,x))
    b=np.exp(-2j*np.pi/N*np.outer(ky,y))
    return abs(((b@(win*v))*u).sum(-1))**2/(win**2).sum()
def run():
    rows=[]
    for k in range(4):
        folder=J/'inputs'/f'fold{k}'
        m=json.loads((folder/'meta.json').read_text())
        names=m['fit']+m['withhold'];coords=np.load(folder/'kxy.npy').astype(float)*224
        for arm in ['SN','DS']:
            early=get_image(k,arm,200);late=get_image(k,arm,1000)
            for ring,n in [(4,24),(5,36),(6,48)]:
                names_r=[f'imG-{ring:02}-{i:02}.npy' for i in range(n)]
                xy=coords[:,[names.index(s) for s in names_r]]
                assert np.max(abs(xy[:,:n//2]+xy[:,n//2:]))<.01
                use=np.array([int(s in m['fit']) for s in names_r])
                x,y=xy[:,:n//2]
                count=use[:n//2]+use[n//2:]
                assert len(set(count))==2
                for patch,sl in PATCHES.items():
                    for label,z in [('change',late-early),('early',early),('late',late)]:
                        p=project(z[sl],x,y)
                        # Evaluate controls equidistant between adjacent LED directions.
                        c,s=np.cos(np.pi/n),np.sin(np.pi/n)
                        halfway=(project(z[sl],x*c-y*s,x*s+y*c)+project(z[sl],x*c+y*s,-x*s+y*c))/2
                        for i in range(n//2):
                            rows.append(dict(arm=arm,fold=k,ring=ring,axis=i,axis2=i+n//2,patch=patch,stage=label,
                                 kx=x[i],ky=y[i],n_used=count[i],power=p[i],relative=p[i]/p.mean(),midpoint=halfway[i]))
    a=pd.DataFrame(rows)
    a.to_csv(R/'tables'/'angular.csv',index=False)
    items=[]
    for keys,g in a.groupby(['stage','arm','patch','ring']):
        stage,arm,patch,ring=keys
        p=g.pivot(index='axis',columns='fold',values='relative').to_numpy()
        raw=g.pivot(index='axis',columns='fold',values='power').to_numpy()
        mid=g.pivot(index='axis',columns='fold',values='midpoint').to_numpy()
        use=g.pivot(index='axis',columns='fold',values='n_used').to_numpy()
        high=use==2
        def ratio(p,h):
            return p[h].mean()/p[~h].mean()
        def means(x,s):return (x*s).sum(1)/s.sum(1)
        entries=dict(stage=stage,arm=arm,patch=patch,ring=ring,
                     low_used=use.min(),high_used=use.max(),n_axes=len(use),
                     power_ratio=ratio(p,high),raw_ratio=ratio(raw,high),
                     more_with_both=int((means(p,high)>means(p,~high)).sum()),
                     on_axis_vs_mid_both=raw[high].mean()/mid[high].mean(),
                     on_axis_vs_mid_low=raw[~high].mean()/mid[~high].mean())
        for offset in (1,2,3):
            entries['relabel_'+str(offset)]=ratio(p,np.roll(high,offset,axis=0))
        items.append(entries)
    summary=pd.DataFrame(items)
    summary.to_csv(R/'tables'/'angular_summary.csv',index=False)
    print(summary[summary.stage=='change'].round(3).to_string(index=False))
if __name__=='__main__':run()
