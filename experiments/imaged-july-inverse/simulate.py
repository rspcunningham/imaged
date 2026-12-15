"""Predict the 32 reserved camera views. No image fitting here."""
from pathlib import Path
import sys
import torch,numpy as np
D=Path(__file__).resolve().parent
J=D.parent/'imaged-july-comparison'
sys.path[:0]=[str(J),str(J/'vendor/src')]
from model import raw_pred
from imaged.core.forward import FPMForwardModel,SpectralWindow
torch.set_num_threads(1)
@torch.no_grad()
def run(steps):
    kx,ky=map(torch.from_numpy,np.load(J/'inputs/fold0/kxy.npy'))
    held=FPMForwardModel(SpectralWindow(896,224,46),kx[97:]/4,ky[97:]/4)
    (D/'held').mkdir(exist_ok=True)
    for step in steps:
        for arm in ['network_gd','original','original_gd','network_adam']:
            if step==0 and arm!='network_gd':continue
            f=D/arm/f'{step:04d}.npz'
            s=np.load(f)
            z,p=[torch.from_numpy(s[k])[None] for k in ['object','pupil']]
            v=raw_pred(held,z,p)[0].numpy()
            assert v.shape==(32,224,224) and np.isfinite(v).all()
            name=arm if step else 'network'
            np.save(D/'held'/f'{name}_{step}.npy',v)
            print(name,step,'projected')
if __name__=='__main__':run([int(a) for a in sys.argv[1:]] or [0,200,500,1000])
