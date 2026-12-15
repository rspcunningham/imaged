from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
rows=pd.concat([pd.read_csv(D/f'hold_{i}.csv') for i in range(80,88)])
assert len(rows)==48 and np.isfinite(rows.rmse).all()
assert (rows.fast_mse/rows.train_mse-1).abs().max()<1.e-3
rows.to_csv(D/'generalization.csv',index=False)
records=[]
for metric in ['rmse','train_mse']:
    z=rows.pivot(index=['id','step'],columns='start',values=metric).reset_index()
    for n,q in z.groupby('step'):
        records.append(dict(step=n,metric=metric,smooth=q.smooth.mean(),cnn=q.cnn.mean(),ratio_of_means=q.cnn.mean()/q.smooth.mean(),lower=(q.cnn<q.smooth).sum(),total=len(q)))
h=pd.DataFrame(records)
h.to_csv(D/'generalization_means.csv',index=False)
print(h.to_string(index=False))
