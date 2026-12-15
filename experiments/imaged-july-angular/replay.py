"""Optional replay of the split 0 saved models, with no refitting of the fields."""
import json,sys
from pathlib import Path
import numpy as np,torch
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-comparison'
R=D.parent/'imaged-july-radiometry'
S=D.parent/'imaged-reference-test'
sys.path[:0]=[str(J),str(J/'vendor/src')]
from model import FPMForwardModel, raw_pred
from imaged.core.forward import SpectralWindow
torch.set_num_threads(1)
@torch.no_grad()
def project():
    base=J/'inputs/fold0'
    m=json.loads((base/'meta.json').read_text());f=m['fit']
    assert not any(k[4:6]=='03' for k in f)
    ix=[f.index('imG-04-%02d.npy'%k) for k in [3,15]]
    kx,ky=map(torch.from_numpy,np.load(base/'kxy.npy'))
    operator=FPMForwardModel(SpectralWindow(896,224,46),kx[ix]/4,ky[ix]/4)
    result=dict(y=np.load(base/'observed.npy')[ix],dn_per_unit=m['train_scale']*.024/64)
    order=f+m['withhold']
    bf=[order.index('imG-%02d-%02d.npy'%(j,i)) for j,n in [(1,8),(2,12)] for i in range(n)]
    fw=FPMForwardModel(SpectralWindow(896,224,46),kx[bf]/4,ky[bf]/4)
    arcs=dict(d=np.stack([kx[bf].numpy(),ky[bf].numpy()])*224,observed=np.load(base/'observed.npy')[bf])
    for arm,path in [('geometry',R/'fits/geometry/fold0/1000.npz'),('original',J/'results/fold0/SN/1000.npz'),
                     ('original200',J/'results/fold0/SN/0200.npz'),('phase200',S/'states/plus/0200.npz')]:
        if not path.exists() and arm=='phase200':continue
        with np.load(path) as a:
            z,p=[torch.from_numpy(a[q])[None] for q in ('object','pupil')]
            g,b=[a[q].astype(float) for q in ('gains','offsets')]
            ref=np.exp(np.log(g[:16]).mean())
            pred=raw_pred(operator,z,p)[0].numpy()
            arcs[arm]=raw_pred(fw,z,p)[0].numpy()
            result[arm+'_gain']=g[ix]/ref
            result[arm+'_offset']=b[ix]
            result[arm+'_unit']=pred*ref
    np.savez_compressed(Path(sys.argv[1])/'arcs.npz',**arcs)
    np.savez_compressed(D/'tables/replay.npz' ,**result)
if __name__=='__main__':project()
