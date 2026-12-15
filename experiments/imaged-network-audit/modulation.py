from pathlib import Path
import numpy as np, pandas as pd,sys
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-whole'
sys.path[:0]=[str(D.parent/'imaged-july-factorial'),str(J)]
from metrics import bar_metrics,LAYOUTS
from plot import crop,white
out=[]
for name,step in [('network',0)]+[(name,n) for n in [200,500,1000] for name in ['original','network_gd']]:
    a=np.load(J/'network.npy') if not step else np.load(J/name/f'{step:04d}.npz')['object']
    im=abs(a.astype(complex))**2
    im/=crop(im,white).mean()
    for registration,layout in LAYOUTS.items():
        for b in layout.itertuples():
            if b.axis not in ['X','Y']:continue
            f=b._replace(x=b.x+4*(400-396),y=b.y+4*(248-76))
            row=bar_metrics(im,f)
            row.pop('cycles')
            row['method']=name
            row['updates']=step
            row['placement']=registration
            row['mean_intensity']=(row['bar0']+row['bar2']+2*row['bar1']+2*row['gap0']+2*row['gap1'])/8
            row['element']=b.name.split()[0]
            out.append(row)
t=pd.DataFrame(out)
t.to_csv(D/'modulation.csv',index=False)
print(t[t.element=='9.3'].groupby(['placement','updates','method'])[['magnitude','cosine','corr','gaps','phase_error']].agg(dict(magnitude='mean',cosine='mean',corr='mean',gaps='sum',phase_error='mean')).round(3))
print(t[(t.element=='9.3')&(t.updates.isin([0,1000]))][['placement','method','orientation','magnitude','cosine','gap0','bar1','gap1','phase_error']].round(3).to_string(index=False))
print(t[t.updates.isin([0,1000])&(t.placement=='bf')].groupby(['element','method']).magnitude.mean().unstack().round(2))
