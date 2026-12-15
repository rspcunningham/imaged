from settings import *
from results import load_case
import pandas as pd
rows=[]
for k in ['long','both']:
    for t in range(5000,40001,5000):
        key=k if t==40000 else f'{k}_{t}'
        if (D/key/'frozen.json').exists():
            for domain in ['syn','july']:
                m=load_case(key,domain)
                rows.append(dict(run=k,updates=t,**m))
d=pd.DataFrame(rows)
d.to_csv(D/'history.csv',index=False)
print(d[['run','updates','chart','rms_shift','shift_vs_contrast','shift1','shift2','shift4','score_mean','halo_mean']].round(5).to_string(index=False))
