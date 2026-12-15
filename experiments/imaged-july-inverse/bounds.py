"""Count amplitudes at the physical model ceiling and check error by registration."""
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
rows=[]
for name in ['network','network_gd','original','original_gd','network_adam']:
    for n in ([0] if name=='network' else [200,500,1000]):
        if name!='network' and not (D/name/f'{n:04d}.npz').exists():continue
        v=np.load(D/'network.npy') if name=='network' else abs(np.load(D/name/f'{n:04d}.npz')['object'].astype(complex))
        white=(v[648:832,416:596]**2).mean()
        crops={'all':v,'8.1':v[460:622,452:697],'9.3':v[251:309,588:698]}
        for area,q in crops.items():
            rows.append(dict(method=name,step=n,area=area,mean_white=white,
              max_amplitude=q.max(),fraction_at_limit=(q>=1-1e-6).mean(),
              fraction_dark=(q<=1e-6).mean(),intensity_99=np.percentile(q*q/white,99)))
r=pd.DataFrame(rows)
r.to_csv(D/'limits.csv',index=False)
print(r[(r.area=='9.3')].round(4).to_string(index=False))
