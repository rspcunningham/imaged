"""Locate amplitude error. The outer strip is one CNN receptive radius wide."""
import csv
from plots import field,D,np
ref=field('truth').astype(float)
y,x=np.indices(ref.shape)
inside=np.minimum.reduce([y,x,575-y,575-x])>=24
out=[]
for name in ['pilot','subset2','large2','pilot10','large10','original','smooth','pilotgd','pilot10gd','large10gd']:
    if not (D/(name+'.npy')).exists() and name not in ['original','smooth','pilotgd']:continue
    sq=(field(name)-ref)**2
    out.append(dict(method=name,overall=sq.mean()**.5,interior_rmse=sq[inside].mean()**.5,
         border_rmse=sq[~inside].mean()**.5,border_area_fraction=(~inside).mean(),border_fraction_of_squared_error=sq[~inside].sum()/sq.sum()))
with (D/'field_by_region.csv').open('w') as outstream:
    w=csv.DictWriter(outstream,fieldnames=out[0].keys())
    w.writeheader()
    w.writerows(out)
