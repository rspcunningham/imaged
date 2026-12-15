"""Re-use the July calibration, test partitions, and local analysis."""
from pathlib import Path
import sys,json,argparse
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
J=R.parent/'imaged-july-comparison'
sys.path.insert(0,str(J))
from evaluate import view_score,diagnostics
from assess import edge_score,profile
from local import score_local
def score(dest,k=0):
    suffix='' if k==0 else f'_fold{k}'
    m=json.loads((J/'inputs'/f'fold{k}'/'meta.json').read_text())
    y=np.load(J/'inputs'/f'fold{k}'/'observed.npy')[97:].astype(float)*m['train_scale']/m['center_scale']
    allviews=[];summary=[]
    for n in ([200] if k else [0,200]):
        for name,folder in [('standard',J/'results'/f'fold{k}'/'SN'),('plus',R/'states'/('plus'+suffix)),('minus',R/'states'/'minus')][:2 if k else 3]:
            preds=np.load(dest/f'{name}_{n}{suffix}.npy')
            with np.load(folder/f'{n:04}.npz') as f:
                cu=profile(f['object'])
                halo=cu[:,25:39].max(1)-1
                trough=1-cu[:,37:50].min(1)
                stats=diagnostics(f)
                g=f['gains']
            rec=[]
            for i,fn in enumerate(m['withhold']):
                p=preds[i].astype(float).clip(min=0)
                rec.append(dict(arm=name,step=n,filename=fn,ring=int(fn[4:6]),**view_score(p,y[i]),
                                **score_local(p,y[i]),**edge_score(p,y[i])))
            v=pd.DataFrame(rec)
            allviews.extend(rec)
            summary.append(dict(arm=name,step=n,halo=halo.mean(),trough=trough.mean(),objective=stats['objective'],
                mse=v.mse.mean(),bf=v[v.ring<=2].mse.mean(),df=v[v.ring>=4].mse.mean(),edges=v.edge.mean(),
                outer_g9=v[v.ring>=4].g9.mean(),bar=stats['g9_median'],white_cv=stats['white_cv'],
                gain6=g[-36:].mean()/g[:16].mean(),na=stats['pupil_na'],**{'edge'+str(i):a for i,a in enumerate(halo)}))
    s=pd.DataFrame(summary)
    a=pd.DataFrame(allviews)
    ref=pd.read_csv(J/'tables'/'views.csv').query('fold==@k and arm=="SN" and step==200').set_index('filename')
    b=a[(a.arm=='standard')&(a.step==200)].set_index('filename')
    for col in ['mse','edge','g9']:
        assert np.allclose(b[col].sort_index(),ref[col].sort_index(),rtol=1e-5,atol=1e-10)
    s.to_csv(R/'tables'/f'replay{suffix}.csv',index=False)
    a.to_csv(R/'tables'/f'replay_views{suffix}.csv',index=False)
    print(s.round(7).to_string(index=False))
    for col in ['mse','edge','g9']:
        p=a[a.step==200].pivot(index=['filename','ring'],columns='arm',values=col).reset_index()
        for subset in [p[p.ring<=2],p[p.ring>=4],p]:
            print(col,len(subset),'improved',sum(subset.plus<subset.standard),'pooled %',100*(subset.plus.sum()/subset.standard.sum()-1),'median %',100*(subset.plus/subset.standard-1).median())
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cache',type=Path,default=R/'cache')
    ap.add_argument('--fold',type=int,default=0)
    args=ap.parse_args()
    score(args.cache,args.fold)
