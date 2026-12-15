"""Assess white-normalized edge responses and paired, calibrated unseen captures."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.fft import fft2,ifft2
from evaluate import diagnostics,view_score
from score import amplitude,calibrate
from local import score_local
ROOT=Path(__file__).resolve().parent
TAB=ROOT/'tables'
W=np.s_[648:832,416:596]
EDGES=[(484,544,225),(605,669,593),(243,290,588)]
QUERIES=[np.s_[y//4-5:y//4+10,x0//4-3:(x1+3)//4+3] for x0,x1,y in EDGES]
mask=np.zeros((224,224),int)
for q in QUERIES:mask[q]+=1
assert mask.max()==1
SUPPORT=~maximum_filter(mask.astype(bool),size=25,mode='constant',cval=True)
SUPPORT[::2,:]=False
SUPPORT[:,::2]=False
assert not np.any(SUPPORT & mask.astype(bool))
def edge_score(p,y):
    g,b=calibrate(p[SUPPORT],y[SUPPORT],True)
    hits=[float(np.mean((amplitude(g*p[q]+b)-amplitude(y[q]))**2)) for q in QUERIES]
    return dict(edge_gain=g,edge_bg=b,edge=np.mean(hits),**{'edge'+str(i):v for i,v in enumerate(hits)})

def read_views(cache,k,arm,step,metadata):
    folder=cache/f'fold{k}'/arm
    path=folder/f'{step:04}.npy'
    out=folder/f'{step:04}.csv'
    if out.exists() and out.stat().st_mtime>path.stat().st_mtime:
        return pd.read_csv(out)
    pred=np.load(path,mmap_mode='r')
    obs=np.load(ROOT/'inputs'/f'fold{k}'/'observed.npy',mmap_mode='r')
    ratio=metadata['train_scale']/metadata['center_scale']
    rows=[]
    for i,name in enumerate(metadata['withhold']):
        ring=int(name[4:6])
        assert ring in (1,2,4,5,6)
        p=pred[i].astype(float).clip(min=0)
        y=obs[97+i].astype(float)*ratio
        local=score_local(p,y)
        rows.append(dict(fold=k,arm=arm,step=step,filename=name,ring=ring,**view_score(p,y),
                         **edge_score(p,y),**local))
    frame=pd.DataFrame(rows)
    assert np.isfinite(frame.select_dtypes('number')).all().all()
    frame.to_csv(out,index=False)
    print('Scored',k,arm,step,'held',frame.mse.mean()*1e3,flush=True)
    return frame

def profile(z):
    im=np.abs(z.astype(complex))**2
    return np.stack([im[y-25:y+36,x0:x1].mean(1) for x0,x1,y in EDGES])/im[W].mean()

def object_scores(f,k,arm,step,m):
    rings=np.array([int(n[4:6]) for n in m['fit']])
    z=f['object']
    g=f['gains']
    assert np.array_equal(np.bincount(rings),[1,6,9,0,18,27,36])
    stats=diagnostics(f)
    curve=profile(z)
    hi=curve[:,25:39].max(1)-1
    lo=1-curve[:,37:50].min(1)
    attr=dict(fold=k,arm=arm,step=step)
    row=dict(**attr,halo=hi.mean(),trough=lo.mean(),peak=(hi.mean()+1)*stats['white_mean'],
             **{'rim'+str(i):v for i,v in enumerate(hi)},**stats)
    for r in np.unique(rings):
        row[f'gain{r}']=g[rings==r].mean()
        row[f'bg{r}']=f['offsets'][rings==r].mean()
    row['ratio6']=row['gain6']/g[rings<=2].mean()
    row['a_zero']=(abs(z)==0).mean()
    row['a_one']=(abs(z)>=1-1e-7).mean()
    # The same soft-passband control used previously, applied only in analysis.
    sp=fft2(z.astype(complex))
    a=np.fft.fftfreq(896)*896
    radius=np.hypot(a[:,None],a[None,:])
    for name,cut in [('full',83),('inner',44)]:
        low=ifft2(sp*np.cos(.5*np.pi*np.clip((radius-cut)/5,0,1))**2)
        row['filtered_'+name]=profile(low)[:,25:39].max(1).mean()-1
    profiles=[dict(**attr,edge=i,delta=j-25,intensity=value) for i,q in enumerate(curve) for j,value in enumerate(q)]
    return row,profiles

def assess(cache,complete):
    rows=[];views=[];profiles=[]
    for check in json.loads((TAB/'projection_check.json').read_text()):
        k,arm,step=(check[t] for t in ('fold','arm','step'))
        m=json.loads((ROOT/'inputs'/f'fold{k}'/'meta.json').read_text())
        scores=read_views(cache,k,arm,step,m)
        views.append(scores)
        with np.load(ROOT/'results'/f'fold{k}'/arm/f'{step:04}.npz') as f:
            row,p=object_scores(f,k,arm,step,m)
        outer=scores.loc[scores.ring>=4]
        assert len(outer)==27
        row.update(held=scores.mse.mean(),edge=scores.edge.mean(),g9_outer=outer.g9.mean(),
            g8_outer=outer.g8.mean(),held_outer=outer.mse.mean(),white_outer=outer.white.mean())
        profiles.extend(p)
        rows.append(row)
    if complete:assert len(rows)==33
    df=pd.DataFrame(rows).sort_values(['fold','step','arm'])
    allviews=pd.concat(views,ignore_index=True)
    assert not allviews.duplicated(['arm','filename','step']).any()
    df.to_csv(TAB/'summary.csv',index=False)
    allviews.to_csv(TAB/'views.csv',index=False)
    pd.DataFrame(profiles).to_csv(TAB/'profiles.csv',index=False)
    print(df.loc[df.fold==0,['step','arm','halo','trough','ratio6','white_cv','g9_median','objective','held','edge','g9_outer']].round(7).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,default=ROOT/'cache')
    ap.add_argument('--complete',action='store_true')
    args=ap.parse_args()
    assess(args.cache,args.complete)
