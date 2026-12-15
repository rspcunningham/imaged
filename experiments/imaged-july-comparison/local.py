"""Separate global predictive behavior from behavior inside known target regions."""
from pathlib import Path
import argparse, time, json
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from score import calibrate, amplitude

HERE=Path(__file__).resolve().parent
def box(d):
    return np.s_[d['y0']-248:d['y1']-248,d['x0']-400:d['x1']-400]

t=json.loads((HERE/'mtf_template.json').read_text())
boxes={'white':box(t['normalization_rois']['white'])}
for b in t['bar_rois']:
    if b['group'] in [8,9]:
        boxes[f"g{b['group']}e{b['element']}{b['orientation']}"]=box(b['rect'])
assert len(boxes)==19
window=np.zeros((224,224),bool)
for area in boxes.values():
    assert window[area].size>0
    window[area]=True
support=~maximum_filter(window,size=25,mode='constant',cval=True)
assert support.sum()>10000 and not np.any(support&window)
def score_local(p,y):
    g,b=calibrate(p[support],y[support],True)
    residual=(amplitude(g*p+b)-amplitude(y))**2
    vals={tag:residual[q].mean() for tag,q in boxes.items()}
    for group in ['g8','g9']:
        vals[group]=np.mean([v for t,v in vals.items() if t.startswith(group)])
    return dict(gain=g,offset=b,**vals)

def setup(fold):
    m=json.loads((fold/'meta.json').read_text())
    y=np.load(fold/'observed.npy').astype(float)*(m['train_scale']/m['center_scale'])
    data=[]
    for j,name in enumerate(m['withhold'],97):
        ring=int(name[4:6]);idx=int(name[7:9])
        n=sum(f[4:6]==name[4:6] for f in m['fit']+m['withhold'])
        ix=[m['fit'].index(f'imG-{ring:02d}-{(idx+d)%n:02d}.npy') for d in [-1,1]]
        simple=score_local(y[ix].mean(axis=0).clip(min=0.),y[j])
        info=dict(fold=m['fold'],filename=name,ring=ring,neighbors_white=simple['white'],
                  neighbors_g8=simple['g8'],neighbors_g9=simple['g9'])
        data.append((j,y[j],info))
    return data

def do(folder,config):
    raw=np.load(folder/'raw.npy',mmap_mode='r')
    rows=[]
    for j,y,info in config:
        local=score_local(raw[j].astype(float).clip(min=0),y)
        rows.append(dict(**info,step=int(folder.name[4:]),**local))
    tmp=folder/'local.tmp'
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(folder/'local.csv')

def gather(root,out,folds):
    a=pd.concat([pd.read_csv(p) for k in folds for p in sorted((root/f'fold{k}').glob('step*/local.csv'))],ignore_index=True)
    assert len(a)==len(folds)*53*32
    assert not a.duplicated(['step','filename']).any()
    assert np.isfinite(a.select_dtypes('number').to_numpy()).all()
    a.to_csv(out/'region_scores.csv',index=False)
    keys=['white','g8','g9','neighbors_white','neighbors_g8','neighbors_g9']
    f=a.groupby('step')[keys].mean()
    f.to_csv(out/'regions.csv')
    a.groupby(['step','fold'])[keys].mean().to_csv(out/'regions_folds.csv')
    print('Calibration pixels',support.sum())
    print((f.loc[[0,100,200,300,500,1000]]*1000).round(5).to_string())
    print('minima',f.idxmin().to_dict())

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
            if not (p.parent/'local.csv').exists():
                fold=p.parent.parent
                if fold not in configs:configs[fold]=setup(fold)
                do(p.parent,configs[fold])
        if not args.watch or len(list(args.results.glob('fold*/step*/local.csv')))==212:break
        time.sleep(3)
    if not args.watch:gather(args.results,args.out,args.folds)
