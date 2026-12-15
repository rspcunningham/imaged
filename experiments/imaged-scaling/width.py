"""Linear algebra diagnostic, without retraining any model. All values describe the normalized input to the embedding."""
from settings import *
import sys,csv
import numpy as np, torch
torch.set_num_threads(1)
def parameters(w,h):return 20*w*w+479*w+2*49*h+64
def inspect(k,case):
    weights=torch.load(file(k),weights_only=True,map_location='cpu')
    mu=weights['mu'].numpy();scale=weights['scale'].numpy()
    w=weights['embed.weight'].double().numpy()
    assert w.shape==(64,388)
    _,s,v=np.linalg.svd(w,full_matrices=False)
    assert s.min()>s.max()*1.e-6
    # Count each nonoverlapping patch once. Discard padding and center on the dataset mean.
    y=np.load(DEMO/'views.npy' if case=='synthetic' else J/'observations.npy')
    x=((np.sqrt(np.maximum(y,0)+.01)-mu[0])/scale[0]).transpose(1,2,0)
    h,b=x.shape[:2]
    patches=x.reshape(h//2,2,b//2,2,97).transpose(0,2,1,3,4).reshape(-1,388).astype(float)
    patches-=patches.mean(axis=0)
    cov=patches.T@patches
    e=np.linalg.eigvalsh(cov)[::-1]
    cdf=e.cumsum()/e.sum()
    return dict(model=k,chart=case,patch_count=len(patches),width=388,output=64,rank=int((s>s.max()*1e-6).sum()),
                pca_64_variance=cdf[63],pca_95_dims=int(np.searchsorted(cdf,.95)+1),pca_99_dims=int(np.searchsorted(cdf,.99)+1),
                row_space_energy=np.trace(v@cov@v.T)/np.trace(cov))
if __name__=='__main__':
    keys=sys.argv[1:] or MODELS
    print('Parameters with a learned square projection 388 and 4 heads:',parameters(388,4))
    print('Parameters with identity input 388 and 4 heads:',parameters(388,4)-388*389)
    rows=[]
    for k in keys:
        for case in ['synthetic','july']:
            val=inspect(k,case)
            print(val);rows.append(val)
    with (D/'width.csv').open('w') as stream:
        wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
