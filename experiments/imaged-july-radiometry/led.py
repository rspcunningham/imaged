"""Per-view and local prediction scores with the same disjoint calibration and scoring pixels as before."""
from geometry import *
from assess import read_views
import pandas as pd
V=J/'tables'/'views.csv'
T=D/'tables'
def score():
    old=pd.read_csv(V).query('arm=="SN"').copy()
    assert len(old)==384
    frame=[old]
    for arm,folds in [('paired',range(4)),('geometry',[0]),('rigid',[0])]:
        for k in folds:
            m=json.loads((J/'inputs'/f'fold{k}'/'meta.json').read_text())
            for n in (200,500,1000):
                cache=D/'cache'
                if not (cache/f'fold{k}'/arm/f'{n:04d}.json').exists():continue
                v=read_views(cache,k,arm,n,m)
                assert len(v)==32
                frame.append(v)
    a=pd.concat(frame,ignore_index=True)
    assert not a.duplicated(['arm','step','filename']).any()
    a.to_csv(T/'led.csv',index=False)
    records=[]
    for (arm,n),g in a[a.arm!='SN'].groupby(['arm','step']):
        matched=g.merge(old,on=['fold','filename','ring','step'],suffixes=['','_old'])
        for key,df in [('all',matched),('bf',matched[matched.ring<3]),('df',matched[matched.ring>3])]+[(f'ring{r}',matched[matched.ring==r]) for r in [1,2,4,5,6]]:
            for metric in ['mse','edge','g9','g8','white']:
                x=df[metric].values
                y=df[metric+'_old'].values
                records.append(dict(arm=arm,step=n,subset=key,metric=metric,n=len(x),folds=df.fold.nunique(),baseline=y.mean(),constrained=x.mean(),
                    change=(x.mean()/y.mean()-1)*100,median=np.median(x/y-1)*100,better=sum(x<y),
                    lower_folds=sum(f[metric].mean()<f[metric+'_old'].mean() for k,f in df.groupby('fold')),
                    omit_min=100*((x.sum()-x)/(y.sum()-y)-1).min(),omit_max=100*((x.sum()-x)/(y.sum()-y)-1).max()))
    b=pd.DataFrame(records)
    b.to_csv(T/'led_summary.csv',index=False)
    if len(b):
        print(b.query('(subset=="df" and metric in ["g9","mse","white"]) or (subset=="all" and metric in ["edge","mse"])')[['arm','step','subset','metric','n','change','median','better','lower_folds']].round(3).to_string(index=False))
if __name__=='__main__':score()
