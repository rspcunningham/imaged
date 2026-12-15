"""Summarize the original four trajectories and the controlled branches."""
import sys,json,io,argparse
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
from scipy.fft import fft2,ifft2
from probe import array,EDGES,WHITE
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'imaged-stopping'
sys.path.insert(0,str(OLD))
from evaluate import diagnostics,view_score
from local import score_local
from PIL import Image

def profiles(x):
    img=abs(x.astype(np.complex128))**2
    curves=np.array([img[y-12:y+35,x0:x1].mean(1) for x0,x1,y in EDGES])
    white=img[WHITE].mean()
    hi=curves[:,12:26].max(1)
    undershoot=1-curves[:,24:37].min(1)/white
    return curves/white,hi,white,undershoot

def evaluate(info,names,k,tag,step):
    x=info['object']
    p,hi,w,below=profiles(x)
    stats=diagnostics(info)
    rings=np.array([int(n[4:6]) for n in names])
    g=info['gains']
    atr=dict(fold=k,branch=tag,step=step)
    d=dict(**atr,overshoot=hi.mean()/w-1,undershoot=below.mean(),raw_peak=hi.mean(),white=w,
           white_cv=stats['white_cv'],g9=stats['g9_median'],g8=stats['g8_median'],objective=stats['objective'],na=stats['pupil_na'])
    rec=[]
    for j in range(3):
        d[f'overshoot{j}']=hi[j]/w-1
        for i,y in enumerate(p[j]):rec.append(dict(**atr,edge=j,delta=i-12,intensity=y))
    for ring in [0,1,2,4,5,6]:
        mask=rings==ring
        d[f'gain{ring}']=float(g[mask].mean())
        d[f'bg{ring}']=float(info['offsets'][mask].mean())
        d[f'ratio{ring}']=float(g[mask].mean()/g[rings<=2].mean())
    d['outer_gain']=g[rings>=4].mean()
    d['inner_gain']=g[rings<=2].mean()
    if step in [200,500,1000]:
        # Secondary frequency diagnostic. Apply a smooth taper to the complex field,
        # retaining everything within the nominal synthetic aperture before tapering.
        sp=fft2(x.astype(complex))
        kx=np.fft.fftfreq(896)*896
        r=np.hypot(kx[:,None],kx[None,:])
        for key,cut in [('full',83.),('inner',44.)]:
            filt=np.cos(.5*np.pi*np.clip((r-cut)/5.,0.,1.))**2
            sx=ifft2(sp*filt)
            _,pk,ref,_=profiles(sx)
            d[f'filtered_{key}']=pk.mean()/ref-1
    return d,rec

def original(z,cache):
    rows=[];curves=[]
    for k in range(4):
        m=json.loads(z.read(f'fold{k}/meta.json'))
        steps=[s for s in m['steps'] if s in [0,25,50,100,150] or s>=200 and s<=500 or s>500 and s%100==0]
        for s in steps:
            fn=f'step{s:04}/fit.npz'
            with (np.load(cache/f'fold{k}'/fn) if cache else array(z,k,fn)) as x:
                d,p=evaluate(dict(x),m['fit'],k,'original',s)
            rows.append(d);curves.extend(p)
    df=pd.DataFrame(rows)
    df.to_csv('tables/original.csv',index=False)
    pd.DataFrame(curves).to_csv('tables/original_profiles.csv',index=False)
    group=df.groupby('step').mean(numeric_only=True)
    group.to_csv('tables/average.csv')
    print(group.loc[[200,500,1000],['overshoot','undershoot','raw_peak','white','ratio4','ratio5','ratio6','filtered_full','filtered_inner']].round(4).to_string())
    print(df.query('step in [200,500,1000]')[['fold','step','overshoot','raw_peak','white','ratio4','ratio5','ratio6']].round(4).to_string(index=False))

def branches(z,results,fold):
    rows=[];curves=[];scores=[]
    m=json.loads(z.read(f'fold{fold}/meta.json'))
    y=array(z,fold,'observed.npy')[97:].astype(float)*(m['train_scale']/m['center_scale'])
    prefix=results/f'fold{fold}'
    source=pd.read_csv(OLD/'tables/scores.csv').query("fold==@fold and group!='train'")
    regions=pd.read_csv(OLD/'tables/region_scores.csv').query('fold==@fold')
    for file in sorted(prefix.glob('*/fit.npz')):
        tag,step=file.parent.name.split('_')
        step=int(step)
        if step<200:continue
        with np.load(file) as p:
            d,prof=evaluate(dict(p),m['fit'],fold,tag,step)
        curves.extend(prof)
        if step in [200,400,500]:
            pred=file.parent/'pred.npy'
            for n,obs,raw in zip(m['withhold'],y,np.load(pred),strict=True):
                sc=view_score(raw.astype(float).clip(min=0.),obs)
                local=score_local(raw.astype(float).clip(min=0.),obs)
                scores.append(dict(fold=fold,branch=tag,step=step,filename=n,ring=int(n[4:6]),mse=sc['mse'],g9_loss=local['g9'],g8_loss=local['g8']))
        rows.append(d)
    orig=pd.read_csv('tables/original.csv').query('fold==@fold and 200<=step<=500')
    for r in source.query('step in [200,400,500]').itertuples():
        b=regions[(regions.step==r.step)&(regions.filename==r.filename)].iloc[0]
        scores.append(dict(fold=fold,branch='original',step=r.step,filename=r.filename,ring=r.ring,mse=r.mse,g9_loss=b.g9,g8_loss=b.g8))
    df=pd.concat([orig,pd.DataFrame(rows)],ignore_index=True)
    sc=pd.DataFrame(scores)
    sc.to_csv(f'tables/fold{fold}_scores.csv',index=False)
    pd.DataFrame(curves).to_csv(f'tables/fold{fold}_profiles.csv',index=False)
    idx=['branch','step']
    ag=sc.groupby(idx).mse.mean().to_frame('held')
    out=sc[sc.ring>=4].groupby(idx)[['mse','g9_loss','g8_loss']].mean().rename(columns={'mse':'outer'})
    summary=df.join(ag.join(out),on=idx)
    summary.to_csv(f'tables/fold{fold}.csv',index=False)
    print(summary[summary.step.isin([200,400,500])][['branch','step','overshoot','undershoot','white_cv','g9','ratio6','held','outer','g9_loss','g8_loss','objective']].round(8).to_string(index=False))
    for n in [200,400,500]:
        for tag in ['locked','release']:
            path=prefix/f'{tag}_{n:04}'/'fit.npz'
            if path.exists():
                with np.load(path) as p: 
                    np.savez_compressed(f'snapshots/{tag}_{n}.npz',**p)
    for name in ['object','pupil','gains','offsets']:
        for n,tag,tag2 in [(200,'replay','locked'),(400,'locked','release')]:
            with np.load(prefix/f'{tag}_{n:04}'/'fit.npz') as p,np.load(prefix/f'{tag2}_{n:04}'/'fit.npz') as q:
                np.testing.assert_array_equal(p[name],q[name])
    print('Identical branch points verified.')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--source',type=Path,default=Path('../imaged-stopping-models.zip'))
    a.add_argument('--results',type=Path)
    a.add_argument('--cache',type=Path)
    a.add_argument('--fold',type=int,default=0)
    args=a.parse_args()
    Path('tables').mkdir(exist_ok=True);Path('snapshots').mkdir(exist_ok=True)
    with ZipFile(args.source) as z:
        if args.results:branches(z,args.results,args.fold)
        else:original(z,args.cache)
