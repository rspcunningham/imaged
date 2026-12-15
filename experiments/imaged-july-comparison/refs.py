"""Extract archived scores as an independent consistency check. Already included."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
A=R.parent/'imaged-edge-source'/'tables'
B=R.parent/'imaged-stopping'/'tables'
T=R/'tables'
a=pd.read_csv(A/'original.csv').rename(columns={'overshoot':'halo','undershoot':'trough','raw_peak':'peak','objective':'loss'})
a['tag']='SN'
a[['fold','tag','step','loss','halo','trough','ratio6','white','peak','na']].to_csv(T/'baseline_trace.csv',index=False)
def extract(path):
    x=pd.read_csv(path)
    return x.loc[x.step.isin([200,500,1000])]
keys=['fold','step','filename']
scores=extract(B/'scores.csv')
ref=scores.loc[scores.group!='train',keys+['mse']]
local=extract(B/'region_scores.csv')
edges=extract(A/'probe.csv').rename(columns={'mean':'edge'})
edge=edges.loc[(edges.removed==0)&(edges.part=='test'),keys+['edge']]
out=ref.merge(local[keys+['g9','g8','white']],on=keys,validate='1:1').merge(edge,on=keys,validate='1:1')
assert len(out)==384
out.to_csv(T/'reference_scores.csv',index=False)
