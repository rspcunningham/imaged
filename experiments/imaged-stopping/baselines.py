"""Training-only camera calibration and a matched two-neighbor spatial baseline."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
from evaluate import view_score, VALID, amplitude
HERE=Path(__file__).resolve().parent

def fold_setup(path):
    meta=json.loads((path/'meta.json').read_text())
    names=meta['fit']+meta['withhold']
    ratio=meta['train_scale']/meta['center_scale']
    obs=np.load(path/'observed.npy').astype(float)*ratio
    config=[]
    for j,name in enumerate(meta['withhold'],97):
        ring=int(name[4:6]);idx=int(name[7:9])
        n=sum(f[4:6]==name[4:6] for f in names)
        neighbor_names=[f'imG-{ring:02d}-{(idx+delta)%n:02d}.npy' for delta in [-1,1]]
        near=np.array([meta['fit'].index(f) for f in neighbor_names])
        same=np.array([i for i,f in enumerate(meta['fit']) if f[4:6]==name[4:6]])
        assert len(same)*4==n*3 and len(set(near))==2 and max(near)<97
        spatial=obs[near].mean(axis=0).clip(min=0)
        null=view_score(spatial,obs[j])
        config.append((j,same,near,amplitude(obs[j][VALID]),dict(fold=meta['fold'],filename=name,
           ring=ring,neighbor_1=neighbor_names[0],neighbor_2=neighbor_names[1],
           calibrated_interpolation=null['mse'],flat=null['flat'])))
    return ratio,config

def checkpoint(folder,ratio,cfg):
    with np.load(folder/'fit.npz') as f:
        params=np.column_stack([f['gains'],f['offsets']]).astype(float)*ratio
    raw=np.load(folder/'raw.npy',mmap_mode='r')
    rows=[]
    for j,same,near,y,base in cfg:
        p=raw[j][VALID].astype(float).clip(min=0)
        def error(coeff):
            return ((amplitude(p*coeff[0]+coeff[1])-y)**2).mean()
        rows.append(dict(**base,step=int(folder.name[4:]),
            angular=error(params[near].mean(axis=0)),median=error(np.median(params[same],axis=0))))
    pd.DataFrame(rows).to_csv(folder/'extra.csv',index=False)

def gather(root,out,folds):
    a=pd.concat([pd.read_csv(p) for k in folds for p in sorted((root/f'fold{k}').glob('step*/extra.csv'))],ignore_index=True)
    assert len(a)==len(folds)*53*32
    v=pd.read_csv(out/'scores.csv').query("group!='train'")
    f=a.merge(v[['fold','filename','step','mse','flat']],on=['fold','filename','step'],suffixes=('','_main'),validate='one_to_one')
    assert len(f)==len(a) and np.allclose(f.flat,f.flat_main)
    f=f.drop(columns='flat_main')
    f.to_csv(out/'controls.csv',index=False)
    keys=['mse','angular','median','calibrated_interpolation','flat']
    g=f.groupby('step')[keys].mean()
    g.to_csv(out/'controls_curve.csv')
    f.groupby(['ring','step'])[keys].mean().to_csv(out/'controls_rings.csv')
    print((g.loc[[0,200,500,1000]]*1000).round(5).to_string())
    print('min steps',g.idxmin().to_dict())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--out',type=Path,default=HERE/'tables')
    parser.add_argument('--folds',nargs='+',type=int,default=range(4))
    args=parser.parse_args()
    configs={}
    while True:
        for p in sorted(args.results.glob('fold*/step*/ready')):
            if not (p.parent/'extra.csv').exists():
                fold=p.parent.parent
                if fold not in configs:configs[fold]=fold_setup(fold)
                checkpoint(p.parent,*configs[fold])
        if not args.watch:break
        if len(list(args.results.glob('fold*/step*/extra.csv')))==212:break
        time.sleep(3)
    if not args.watch:gather(args.results,args.out,args.folds)
