"""Aggregate all training appearances by illumination and measure paired differences."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
df=pd.read_csv(HERE/'paired.csv').set_index('filename').sort_index()
fits=pd.read_csv(HERE/'fixed_scale_appearances.csv')
assert len(df)==128 and set(df.ring)=={1,2,4,5,6}
assert len(fits)==512 and not fits.duplicated(['fold','filename']).any()
train=fits[fits.role=='fit'].groupby('filename')
held=fits[fits.role=='withhold'].set_index('filename').sort_index()
assert (train.size()==3).all() and (held.fold==df.held_out_fold).all()
panels=[]
for label in ['original','scale_only','matched']:
    part=df[['ring','led','held_out_fold']].copy()
    part['held_out_fold']=part.held_out_fold.astype(int)
    part['method']=label
    part['train']=df.training_mse if label=='original' else train[label].mean()
    part['held']=df.held_out_mse if label=='original' else held[label]
    part['delta']=part.held-part.train
    part['pct']=100*part.delta/part.train
    panels.append(part.reset_index())
values=pd.concat(panels,ignore_index=True)
assert np.isfinite(values[['train','held','delta','pct']]).all().all()
values.to_csv(HERE/'per_led.csv',index=False)
rows=[]
for method,d in values.groupby('method',sort=False):
    subsets=[('all',d),('inner',d[d.ring<=2]),('outer',d[d.ring>=4])]
    subsets+=[('ring_'+str(k),g) for k,g in d.groupby('ring')]
    subsets+=[('fold_'+str(k),g) for k,g in d.groupby('held_out_fold')]
    for label,g in subsets:
        g=g.sort_values('delta',ascending=False)
        def pooled(s):
            return 100*(s.held.sum()/s.train.sum()-1)
        row=dict(method=method,subset=label,n=len(g),worse=(g.delta>0).sum(),within_5=(g.pct.abs()<=5).sum(),
                 within_10=(g.pct.abs()<=10).sum(),pooled_pct=pooled(g),median_pct=g.pct.median(),
                 q25=g.pct.quantile(.25),q75=g.pct.quantile(.75),median_abs_pct=g.pct.abs().median(),
                 largest=g.iloc[0].filename,net_delta=g.delta.sum(),positive_delta=g.delta.clip(lower=0).sum())
        for k in [1,3,5]:
            row[f'top{k}_net_share']=g.head(k).delta.sum()/g.delta.sum()
            row[f'top{k}_positive_share']=g.head(k).delta.clip(lower=0).sum()/g.delta.clip(lower=0).sum()
            row[f'gap_excluding_top{k}']=pooled(g.iloc[k:])
        rows.append(row)
out=pd.DataFrame(rows)
out.to_csv(HERE/'summary.csv',index=False)
print(out[out.subset.isin(['all','inner','outer'])][['method','subset','n','worse','within_10','pooled_pct','median_pct','top3_net_share','gap_excluding_top3']].round(3).to_string(index=False))
for method in ['original','scale_only','matched']:
 sub=values[values.method==method]
 print(method,sub.pct.min(),sub.pct.max())
