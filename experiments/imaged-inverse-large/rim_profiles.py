"""Measure paired changes from the same edge with and without its true 18% shoulder."""
import numpy as np,csv
from pathlib import Path
from measure import Y,X,PY,PX,u,WHITE
D=Path(__file__).resolve().parent
from target import build
t,_,_=build()
all_profiles=[]
summary=[]
for key in ('truth','pilot','subset2','large2','pilot10','large10'):
    a=t if key=='truth' else np.load(D/(key+'.npy'))
    b=t.clip(max=WHITE) if key=='truth' else np.load(D/(key+'_unrimmed.npy'))
    plain=(a[Y,X].astype(float)/WHITE)**2
    s=(a[PY,PX].astype(float)/WHITE)**2
    r=(b[PY,PX].astype(float)/WHITE)**2
    change=(s-r).mean((0,2))
    if key=='truth':ref=change
    region=np.where((u>=0)&(u<14))[0]
    peak=lambda z:int(u[region[np.argmax(z[region])]])
    sl=s.mean((0,2));rl=r.mean((0,2));pl=plain.mean((0,2))
    summary.append(dict(method=key,peak_plain=peak(pl),peak_appearing=peak(sl),peak_without=peak(rl),
       at_7_with=sl[u==7][0],at_7_without=rl[u==7][0],at_7_change=change[u==7][0],
       differential_rmse=np.sqrt(np.mean((change[region]-ref[region])**2)),
       normalized_area=change[region].sum()/ref[region].sum()))
    for j,d in enumerate(u):
        all_profiles.append(dict(method=key,position=d,plain=pl[j],with_rim=sl[j],without_rim=rl[j],differential=change[j]))
for name,rows in [('paired_rims',all_profiles),('paired_summary',summary)]:
    with (D/(name+'.csv')).open('w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
