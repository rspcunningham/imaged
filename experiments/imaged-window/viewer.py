"""Offline chart viewer. Include real rasters for every translated crop, never synthesized display movements."""
from settings import *
from figures import get,rect,crop
import base64,json
import numpy as np
import pandas as pd
def pack(a):
    # 16-bit linear intensity with 1/8192 spacing. Black-floor and clip display-only extremes.
    q=np.rint(np.clip(a,0,65535/8192)*8192).astype('<u2')
    return dict(w=q.shape[-1],h=q.shape[-2],b=base64.b64encode(q.tobytes()).decode())
all_data={}
for s in ['syn','july']:
    all_data[s]={}
    for k in ['ref']+MODELS+['cnn']:
        a=get(k,s)
        if s=='july':a=crop(a,rect)
        meta=dict(full=pack(a))
        if k!='ref':
            amp=np.load(D/k/f'{s}_crops.npy',mmap_mode='r')
            small=amp[:64].astype(float)**2
            if s=='syn':
                small=np.concatenate([small[:,0],small[:,1]],axis=2)/.55**2
            else:small/=float((D/k/'white.txt').read_text())
            tab=pd.read_csv(D/k/f'{s}_shifts.csv').iloc[:64]
            col='bf_modulation' if s=='july' else 'finest_intensity_rmse'
            assert np.isfinite(small).all()
            meta.update(grid=pack(small),value=tab[col].tolist(),change=tab.change_intensity.tolist())
        all_data[s][k]=meta
doc=(D/'viewer.in.html').read_text().replace('__DATA__',json.dumps(all_data,separators=(',',':')))
(P/'Attention-viewer.html').write_text(doc)
