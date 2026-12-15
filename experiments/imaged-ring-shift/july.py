"""Identical field cuts on the saved original July fits. No real-data refitting."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.fft import fft2,ifft2
ROOT=Path(__file__).resolve().parent
J=ROOT.parent/'imaged-july-comparison'
def score(z):
    v=abs(z)**2
    v/=v[648:832,416:596].mean()
    edges=[(484,544,225),(605,669,593),(243,290,588)]
    traces=np.stack([v[y:y+25,x0:x1].mean(1) for x0,x1,y in edges])
    return {'rim':traces[:,:14].max(1).mean()-1,'trough':1-traces[:,12:25].min(1).mean(),
          'white_cv':v[648:832,416:596].std(),**{f'edge{j}':q[:14].max()-1 for j,q in enumerate(traces)}}
def main():
    rows=[]
    k=np.fft.fftfreq(896)*896
    rad=np.hypot(k[None,:],k[:,None])
    rb=np.rint(rad)
    for fold in range(4):
        folder=J/'results'/f'fold{fold}'/'SN'
        data=np.load(J/'inputs'/f'fold{fold}'/'kxy.npy')[:,:97]*224
        for step in [200,1000]:
            a=np.load(folder/f'{step:04}.npz')
            z=a['object'].astype(complex)
            lim=float(a['cutoff'].item())*896+np.linalg.norm(data,axis=0).max()
            F=fft2(z)
            for key,filtered in [('original',z),('zero83',ifft2(F*(rb<83))),('zero90',ifft2(F*(rb<90))),
                                  ('zero113',ifft2(F*(rb<113))),('outside_limit',ifft2(F*(rad<=lim)))]:
                rows.append(dict(fold=fold,step=step,limit=lim,edit=key,**score(filtered)))
    out=pd.DataFrame(rows);out.to_csv(ROOT/'tables'/'july.csv',index=False)
    print(out.groupby(['edit','step'])[['rim','trough','white_cv']].mean().round(5).to_string())
if __name__=='__main__':main()
