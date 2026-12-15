"""Sensitivity to the partition of validation versus scoring LEDs. No new fits."""
from pathlib import Path
import numpy as np
import pandas as pd
import argparse

HERE=Path(__file__).resolve().parent
def compute(out,n=2048):
    v=pd.read_csv(out/'scores.csv').query("group!='train'")
    trials=[]
    for fold,g in v.groupby('fold'):
        rng=np.random.default_rng(12062026+int(fold))
        vals=g.pivot(index='filename',columns='step',values='mse').sort_index()
        assert vals.shape==(32,53)
        steps=vals.columns.to_numpy()
        r=np.array([int(f[4:6]) for f in vals.index])
        choose=np.zeros((n,32),dtype=bool)
        for ring,count in [(1,1),(2,1),(4,3),(5,5),(6,6)]:
            ii=np.where(r==ring)[0]
            chosen=ii[rng.random((n,len(ii))).argsort(axis=1)[:,:count]]
            choose[np.arange(n)[:,None],chosen]=True
        assert np.all(choose.sum(axis=1)==16)
        a=choose.astype(float)@vals.to_numpy()/16
        b=(~choose).astype(float)@vals.to_numpy()/16
        ia=a.argmin(axis=1);ib=b.argmin(axis=1)
        cost=(a[np.arange(n),ib]+b[np.arange(n),ia])/2
        trials.append(pd.DataFrame(dict(fold=fold,trial=np.arange(n),pick_A=steps[ia],pick_B=steps[ib],
             scored=cost,fixed200=vals[200].mean(),fixed1000=vals[1000].mean())))
    trials=pd.concat(trials,ignore_index=True)
    trials.to_csv(out/'partitions.csv',index=False)
    pooled=trials.groupby('trial')[['scored','fixed200','fixed1000']].mean()
    rows=[]
    for name in ['fixed200','fixed1000']:
        gap=100*(pooled.scored/pooled[name]-1)
        rows.append(dict(reference=name,trials=len(pooled),mean_gap_pct=gap.mean(),median_gap_pct=gap.median(),
                p05=gap.quantile(.05),p95=gap.quantile(.95),fraction_improved=(gap<0).mean()))
    summaries=pd.DataFrame(rows)
    summaries.to_csv(out/'partition_summary.csv',index=False)
    print(summaries.round(4).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'tables')
    compute(parser.parse_args().out)
